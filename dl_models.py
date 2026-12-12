"""Phase 6: deep learning on sliding windows (PyTorch): LSTM, GRU, CNN-LSTM, Transformer.

Same data, target (y_dir_1d), features (train-only pruning), chronological split and embargo as
ml_experiments.py, so results are directly comparable.

Leak-free design
* Each sample = the last `seq_len` trading days of ONE stock (never mixes stocks, never crosses into
  the future); its label is the next day's direction after the window's last day.
* A window belongs to the segment of its LAST day. Inputs may reach back into earlier segments (that is
  past information, available at prediction time); labels never cross a boundary (5-day embargo).
* Scaler fit on train rows only. Early stopping and sequence-length choice use VALIDATION only.
  The test segment is scored once per model after those choices are frozen.

Differences vs ml_experiments (stated honestly): DL models are trained on the train segment only
(validation is needed for early stopping), while the ML models were refit on train+val before testing.

Usage:  python dl_models.py --data data/processed/stocks.csv [--quick]
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from features import feature_names
from ml_experiments import (HORIZON, SEED, TARGET, date_block_bootstrap_auc, load_dataset, metrics)
from preprocessing import TrainOnlyScaler, chronological_split, prune_correlated

logger = logging.getLogger("tradevision.dl")
DEVICE = "cpu"


# ───────────────────────── models ─────────────────────────
class RecurrentNet(nn.Module):
    def __init__(self, n_feat, kind="lstm", hidden=64, layers=2, dropout=0.3):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = rnn(n_feat, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


class CNNLSTM(nn.Module):
    """Conv1d extracts local patterns over time; LSTM models the dependencies between them."""
    def __init__(self, n_feat, channels=64, hidden=64, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(n_feat, channels, kernel_size=3, padding=1), nn.ReLU(),
                                  nn.Dropout(dropout))
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(z)
        return self.head(out[:, -1]).squeeze(-1)


class TransformerNet(nn.Module):
    """Small Transformer encoder with learned positional embeddings and mean pooling."""
    def __init__(self, n_feat, seq_len, d_model=64, heads=4, layers=2, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x):
        z = self.enc(self.proj(x) + self.pos)
        return self.head(z.mean(dim=1)).squeeze(-1)


def build_model(name, n_feat, seq_len):
    if name == "LSTM":
        return RecurrentNet(n_feat, "lstm")
    if name == "GRU":
        return RecurrentNet(n_feat, "gru")
    if name == "CNN-LSTM":
        return CNNLSTM(n_feat)
    if name == "Transformer":
        return TransformerNet(n_feat, seq_len)
    raise ValueError(name)


MODEL_NAMES = ["LSTM", "GRU", "CNN-LSTM", "Transformer"]


# ───────────────────────── sliding windows ─────────────────────────
class WindowData:
    """Rows sorted by (Stock, timestamp). A window ends at row i and spans the previous seq_len-1 rows
    of the SAME stock."""
    def __init__(self, df: pd.DataFrame, X_scaled: np.ndarray):
        self.df = df.reset_index(drop=True)
        self.X = X_scaled.astype(np.float32)
        self.y = df[TARGET].values.astype(np.float32)
        self.pos_in_stock = df.groupby("Stock").cumcount().values

    def end_indices(self, seq_len: int, mask: np.ndarray) -> np.ndarray:
        ok = self.pos_in_stock >= seq_len - 1
        return np.where(mask & ok)[0]

    def batch(self, ends: np.ndarray, seq_len: int):
        idx = ends[:, None] + np.arange(-seq_len + 1, 1)[None, :]
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[ends])


def predict_proba(model, data: WindowData, ends, seq_len, bs=1024):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(ends), bs):
            xb, _ = data.batch(ends[i:i + bs], seq_len)
            out.append(torch.sigmoid(model(xb)).numpy())
    return np.concatenate(out)


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def train_one(name, data, tr_end, va_end, seq_len, n_feat, max_epochs=30, patience=5, lr=1e-3,
              wd=1e-3, bs=256, seed=SEED, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(name, n_feat, seq_len).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    best = {"loss": math.inf, "state": None, "epoch": 0}
    history = []
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_end))         # shuffling WINDOWS is fine; each window is intact
        tot = 0.0
        for i in range(0, len(perm), bs):
            xb, yb = data.batch(tr_end[perm[i:i + bs]], seq_len)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            pv = predict_proba(model, data, va_end, seq_len)
        yv = data.y[va_end]
        vloss = float(-np.mean(yv * np.log(np.clip(pv, 1e-6, 1)) + (1 - yv) * np.log(np.clip(1 - pv, 1e-6, 1))))
        history.append({"epoch": ep, "train_loss": tot / len(tr_end), "val_loss": vloss, "val_auc": auc(yv, pv)})
        if log:
            log(f"{name} L={seq_len} ep{ep:02d} train={tot / len(tr_end):.4f} val={vloss:.4f} auc={history[-1]['val_auc']:.4f}")
        if vloss < best["loss"] - 1e-4:
            best = {"loss": vloss, "state": {k: v.clone() for k, v in model.state_dict().items()}, "epoch": ep}
        elif ep - best["epoch"] >= patience:          # early stopping
            break
    model.load_state_dict(best["state"])
    return model, best["epoch"], history


def run(data_path: str, out_dir="models", quick=False, seq_lens=(20, 40), only=None):
    t0 = time.time()
    torch.set_num_threads(2)
    df = load_dataset(data_path).sort_values(["Stock", "timestamp"]).reset_index(drop=True)
    tr_m, va_m, te_m, info = chronological_split(df, horizon=HORIZON)
    feats = prune_correlated(df.loc[tr_m, feature_names()], 0.95)
    scaler = TrainOnlyScaler().fit(df.loc[tr_m, feats])
    data = WindowData(df, scaler.transform(df[feats]).values)
    n_feat = len(feats)
    logger.info("features=%d  rows train/val/test=%d/%d/%d", n_feat, tr_m.sum(), va_m.sum(), te_m.sum())
    if quick:
        seq_lens = (20,)
    results, preds = {}, {}
    for name in MODEL_NAMES:
        if only and name not in only:
            continue
        cands = {}
        for L in seq_lens:
            ts = time.time()
            tr_end, va_end = data.end_indices(L, tr_m), data.end_indices(L, va_m)
            model, ep, hist = train_one(name, data, tr_end, va_end, L, n_feat,
                                        max_epochs=3 if quick else 30, log=logger.debug)
            va_auc = max(h["val_auc"] for h in hist if h["epoch"] == ep)
            cands[L] = (va_auc, model, ep, hist, time.time() - ts)
            logger.info("%-12s L=%d best_epoch=%d val_auc=%.4f (%.0fs)", name, L, ep, va_auc, time.time() - ts)
        L = max(cands, key=lambda k: cands[k][0])           # sequence length chosen on VALIDATION
        va_auc, model, ep, hist, secs = cands[L]
        te_end = data.end_indices(L, te_m)
        va_end = data.end_indices(L, va_m)
        p_te, p_va = predict_proba(model, data, te_end, L), predict_proba(model, data, va_end, L)
        y_te, y_va = data.y[te_end].astype(int), data.y[va_end].astype(int)
        results[name] = {
            "seq_len": L, "best_epoch": ep, "epochs_run": len(hist), "params": int(sum(p.numel() for p in model.parameters())),
            "val": metrics(y_va, p_va), "test": metrics(y_te, p_te),
            "test_roc_auc_ci95_date_bootstrap": date_block_bootstrap_auc(df["timestamp"].values[te_end], y_te, p_te),
            "val_auc_by_seq_len": {int(k): float(v[0]) for k, v in cands.items()},
            "history": hist,
        }
        preds[name] = pd.DataFrame({"Stock": df["Stock"].values[te_end], "timestamp": df["timestamp"].values[te_end],
                                    "proba": p_te, "y": y_te})
        os.makedirs(out_dir, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "name": name, "seq_len": L, "features": feats,
                    "scaler": scaler, "n_feat": n_feat}, os.path.join(out_dir, f"dl_{name.lower().replace('-', '_')}.pt"))
        logger.info("%-12s TEST auc=%.4f acc=%.4f", name, results[name]["test"]["roc_auc"], results[name]["test"]["accuracy"])

    best = max(results, key=lambda n: results[n]["val"]["roc_auc"])
    out = {"selected_on_validation": best, "target": TARGET, "split": {k: str(v) for k, v in vars(info).items()},
           "models": results, "quick_mode": quick, "total_seconds": round(time.time() - t0, 1)}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dl_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    pd.concat({k: v for k, v in preds.items()}, names=["model"]).reset_index(level=0).to_csv(
        os.path.join(out_dir, "dl_test_predictions.csv"), index=False)
    return out


def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)   # our own file (contains the scaler object)
    model = build_model(ckpt["name"], ckpt["n_feat"], ckpt["seq_len"])
    model.load_state_dict(ckpt["state_dict"]); model.eval()
    return model, ckpt


def export_predictions(data_path: str, model_path: str, out_csv: str) -> pd.DataFrame:
    """Re-score the saved model on the validation and test segments (inference only, deterministic).
    Used by backtest.py: thresholds are chosen on 'val', then applied once to 'test'."""
    model, ck = load_checkpoint(model_path)
    df = load_dataset(data_path).sort_values(["Stock", "timestamp"]).reset_index(drop=True)
    tr_m, va_m, te_m, _ = chronological_split(df, horizon=HORIZON)
    data = WindowData(df, ck["scaler"].transform(df[ck["features"]]).values)
    parts = []
    for seg, m in (("val", va_m), ("test", te_m)):
        ends = data.end_indices(ck["seq_len"], m)
        parts.append(pd.DataFrame({"Stock": df["Stock"].values[ends], "timestamp": df["timestamp"].values[ends],
                                   "segment": seg, "proba": predict_proba(model, data, ends, ck["seq_len"])}))
    out = pd.concat(parts, ignore_index=True)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def predict_latest_sequences(df_raw: pd.DataFrame, model, ck) -> pd.DataFrame:
    """Inference: probability for the day after each stock's latest bar from its last seq_len days."""
    from preprocessing import prepare_panel
    from features import build_features_v2
    full = build_features_v2(prepare_panel(df_raw)).sort_values(["Stock", "timestamp"]).reset_index(drop=True)
    L = ck["seq_len"]
    rows, seqs = [], []
    for stock, g in full.groupby("Stock"):
        if len(g) < L:
            continue
        w = g.tail(L)
        if w[ck["features"]].isna().any().any():
            continue
        seqs.append(ck["scaler"].transform(w[ck["features"]]).values.astype(np.float32))
        rows.append(g.iloc[-1])
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(np.stack(seqs)))).numpy()
    out = pd.DataFrame(rows).reset_index(drop=True)
    out["prob_up"] = p
    return out


def print_table(out):
    print(f"\nSelected on validation: {out['selected_on_validation']}\n")
    print(f"{'Model':<13}{'L':>4}{'params':>9}{'valAUC':>8}{'testAUC':>9}{'AUC 95% CI':>16}{'testAcc':>9}{'balAcc':>8}{'logloss':>9}")
    for n, r in out["models"].items():
        ci = r["test_roc_auc_ci95_date_bootstrap"]
        print(f"{n:<13}{r['seq_len']:>4}{r['params']:>9}{r['val']['roc_auc']:>8.4f}{r['test']['roc_auc']:>9.4f}"
              f"  [{ci[0]:.3f},{ci[1]:.3f}]{r['test']['accuracy']:>9.4f}{r['test']['balanced_accuracy']:>8.4f}{r['test']['log_loss']:>9.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/stocks.csv")
    ap.add_argument("--out", default="models")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--export", metavar="MODEL_PT", help="re-score a saved model on val/test and write oos_predictions.csv")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    if a.export:
        o = export_predictions(a.data, a.export, os.path.join(a.out, "oos_predictions.csv"))
        print(o.groupby("segment")["proba"].describe())
    else:
        print_table(run(a.data, a.out, a.quick, only=a.only))

"""Pick the production model: highest VALIDATION ROC-AUC across ALL models (classical ML and deep learning).

Selection never looks at test results. Writes models/production_model.json.
Usage: python production.py
"""
import json
import os

MODELS = "models"


def select(models_dir: str = MODELS) -> dict:
    cands = []
    p = os.path.join(models_dir, "experiment_results.json")
    if os.path.exists(p):
        r = json.load(open(p))
        for n, m in r["models"].items():
            cands.append(("ml", n, m["val"]["roc_auc"], m["test"]["roc_auc"], m["test_roc_auc_ci95_date_bootstrap"]))
    p = os.path.join(models_dir, "dl_results.json")
    if os.path.exists(p):
        r = json.load(open(p))
        for n, m in r["models"].items():
            cands.append(("dl", n, m["val"]["roc_auc"], m["test"]["roc_auc"], m["test_roc_auc_ci95_date_bootstrap"]))
    if not cands:
        raise RuntimeError("Run ml_experiments.py (and dl_models.py) first.")
    fam, name, val_auc, test_auc, ci = max(cands, key=lambda c: c[2])
    # The sklearn bundle on disk is the Phase 5 SELECTED classical model; only use it if it is the winner.
    path = os.path.join(models_dir, f"dl_{name.lower().replace('-', '_')}.pt") if fam == "dl" else \
        os.path.join(models_dir, "best_model_v2.joblib")
    ml_sel = json.load(open(os.path.join(models_dir, "experiment_results.json")))["selected_on_validation"] \
        if os.path.exists(os.path.join(models_dir, "experiment_results.json")) else None
    if fam == "ml" and name != ml_sel:
        # best classical on validation is the one saved by ml_experiments, so this should not happen
        fam, name, val_auc, test_auc, ci = next(c for c in sorted(cands, key=lambda c: -c[2]) if c[1] == ml_sel)
    out = {"family": fam, "name": name, "path": path, "val_roc_auc": val_auc, "test_roc_auc": test_auc,
           "test_roc_auc_ci95": ci, "selected_on": "validation ROC-AUC across all models",
           "n_models_compared": len(cands)}
    json.dump(out, open(os.path.join(models_dir, "production_model.json"), "w"), indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(select(), indent=2))

"""Run the whole TradeVision pipeline in order. Each stage is skippable.

    python run_pipeline.py                 # everything (about 45-60 min on a laptop CPU)
    python run_pipeline.py --skip collect ml     # reuse downloaded data and the ML results
Stages: collect, ml, dl, production, export, backtest, relative, sentiment (optional, needs internet + FinBERT)
"""
import argparse
import subprocess
import sys

DATA = "data/processed/stocks.csv"
STAGES = {
    "collect": [sys.executable, "data_collection.py"],
    "ml": [sys.executable, "ml_experiments.py", "--data", DATA],
    "dl": [sys.executable, "dl_models.py", "--data", DATA],
    "production": [sys.executable, "production.py"],
    "export": None,       # needs production model path, filled below
    "backtest": [sys.executable, "backtest.py", "--data", DATA],
    "relative": [sys.executable, "relative_model.py"],
    "sentiment": [sys.executable, "sentiment.py"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", nargs="*", default=["sentiment"], choices=list(STAGES))
    ap.add_argument("--only", nargs="*", choices=list(STAGES))
    a = ap.parse_args()
    for name in STAGES:
        if (a.only and name not in a.only) or (not a.only and name in a.skip):
            continue
        cmd = STAGES[name]
        if name == "export":
            import json
            meta = json.load(open("models/production_model.json"))
            if meta["family"] != "dl":
                print("[export] production model is classical ML; using oos_predictions.py")
                cmd = [sys.executable, "oos_predictions.py", "--data", DATA]
            else:
                cmd = [sys.executable, "dl_models.py", "--data", DATA, "--export", meta["path"]]
        print(f"\n=== {name}: {' '.join(cmd)}")
        if subprocess.call(cmd) != 0:
            sys.exit(f"Stage '{name}' failed; fix it and re-run with --only {name}")
    print("\nDone. Start the apps:  streamlit run app.py   |   uvicorn api:app --reload")


if __name__ == "__main__":
    main()

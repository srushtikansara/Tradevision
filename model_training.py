import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import f1_score
from feature_engineering import engineer_features, FEATURES

def split_data(df):
    df = df.sort_values(["Stock", "timestamp"])

    train_list, test_list = [], []

    for _, g in df.groupby("Stock"):
        split = int(len(g) * 0.8)
        train_list.append(g.iloc[:split])
        test_list.append(g.iloc[split:])

    train_df = pd.concat(train_list)
    test_df = pd.concat(test_list)

    X_train = train_df[FEATURES].fillna(0)
    y_train = train_df["target"]

    X_test = test_df[FEATURES].fillna(0)
    y_test = test_df["target"]

    return X_train, X_test, y_train, y_test


def train_models(df):
    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            subsample=1.0,
            eval_metric="logloss"
        )
    }

    best_model = None
    best_score = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        score = f1_score(y_test, preds)
        print(name, "F1:", score)

        if score > best_score:
            best_model = model
            best_score = score

    os.makedirs("models", exist_ok=True)

    joblib.dump({
        "model": best_model,
        "features": FEATURES
    }, "models/best_model.joblib")

    print("\nBEST MODEL F1:", best_score)


if __name__ == "__main__":
    from tradevision_dataloading import load_stock_data

    df = load_stock_data("combined_stocks.csv")
    df = engineer_features(df)

    train_models(df)
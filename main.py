import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_full_pipeline(data_path: str):

    from tradevision_dataloading import load_stock_data
    from feature_engineering import engineer_features
    from model_training import train_models
    from prediction import predict_best_stock

    logger.info("Loading data...")
    df_raw = load_stock_data(data_path)

    logger.info("Engineering features...")
    df_feat = engineer_features(df_raw)

    logger.info("Training models...")
    train_models(df_feat)

    logger.info("Predicting best stock...")
    best = predict_best_stock(df_raw)

    logger.info(f"BEST STOCK: {best}")

    return best


def run_predict_only(data_path: str):

    from tradevision_dataloading import load_stock_data
    from prediction import predict_all_stocks, predict_best_stock

    df_raw = load_stock_data(data_path)

    print("\nTOP STOCKS:")
    print(predict_all_stocks(df_raw)[["Stock", "prob_up", "signal", "confidence_pct"]].head(10))

    return predict_best_stock(df_raw)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="combined_stocks.csv")
    parser.add_argument("--predict-only", action="store_true")

    args = parser.parse_args()

    if args.predict_only:
        run_predict_only(args.data)
    else:
        run_full_pipeline(args.data)
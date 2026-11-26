import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from modules.config import INTERIM_DATA_DIR, MODELS_DIR, TARGET
from modules.transformers import load_raw_df


def predict(model, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apartment rent inference on raw test data."
    )
    (
        parser.add_argument(
            "--test_path",
            type=Path,
            default=INTERIM_DATA_DIR / "test.csv",
            help="Путь к сырой тестовой выборке (.csv)",
        ),
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=MODELS_DIR / "best_model.joblib",
        help="Путь к сохранённой модели (.joblib)",
    )
    args = parser.parse_args()

    test_path: Path = args.test_path
    model = joblib.load(args.model_path)

    df_test = load_raw_df(test_path)
    X_test = df_test.drop(columns=[TARGET], errors="ignore")
    y_pred = predict(model, X_test)

    stem = test_path.stem
    out_dir = test_path.parent
    predicts_path = out_dir / f"{stem}_predicts.csv"
    metrics_path = out_dir / f"{stem}_metrics.txt"

    df_out = df_test.copy()
    df_out["predict"] = np.round(y_pred, 2)
    df_out.to_csv(predicts_path, index=False, encoding="cp1251", sep="\t")

    if TARGET in df_test.columns and df_test[TARGET].notna().all():
        y_true = df_test[TARGET].to_numpy(dtype=float)
        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)

        metrics_line = f"R2={r2:.4f}|MAE={mae:.2f}|RMSE={rmse:.2f}"
        metrics_path.write_text(metrics_line + "\n", encoding="utf-8")
        print(metrics_line)
    else:
        print(f"Целевая переменная '{TARGET}' отсутствует; метрики не рассчитаны.")

    print(f"Предсказания сохранены: {predicts_path}")


if __name__ == "__main__":
    main()

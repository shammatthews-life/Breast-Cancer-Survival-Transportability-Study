from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv

from src.data import load_cohort
from src.gpu import gpu_status


HORIZON_DAYS = 5 * 365.25


def fit_gpu_xgb(
    X_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
) -> np.ndarray:
    label = time_train.copy()
    label[~event_train] *= -1.0
    model = xgb.XGBRegressor(
        objective="survival:cox",
        eval_metric="cox-nloglik",
        tree_method="hist",
        device="cuda",
        n_estimators=150,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.01,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(X_train, label)
    return model.predict(X_test)


def main() -> None:
    status = gpu_status()
    if not status.available:
        raise RuntimeError("GPU benchmark requires CUDA")

    expression, clinical = load_cohort(
        "data/processed/metabric_expression.csv",
        "data/processed/metabric_clinical.csv",
    )
    X = expression.to_numpy(dtype=float)
    event = clinical["event"].to_numpy(dtype=bool)
    time = clinical["time"].to_numpy(dtype=float)
    horizon_time = np.clip(time, 0, HORIZON_DAYS)
    horizon_event = event & (time <= HORIZON_DAYS)
    y = Surv.from_arrays(event=horizon_event, time=horizon_time)

    rows = []
    for repeat_index in range(5):
        repeat_seed = 42 + repeat_index
        outer = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=repeat_seed,
        )
        for fold, (train_index, test_index) in enumerate(
            outer.split(X, event),
            start=1,
        ):
            imputer = SimpleImputer(strategy="median")
            train_imputed = imputer.fit_transform(X[train_index])
            test_imputed = imputer.transform(X[test_index])
            variances = np.nanvar(train_imputed, axis=0)
            top = np.argsort(variances)[-2000:]
            train_variance = train_imputed[:, top]
            test_variance = test_imputed[:, top]
            scaler = StandardScaler()
            train_scaled = scaler.fit_transform(train_variance)
            test_scaled = scaler.transform(test_variance)

            risk = fit_gpu_xgb(
                train_scaled,
                time[train_index],
                event[train_index],
                test_scaled,
                seed=repeat_seed,
            )
            c_index = float(concordance_index_ipcw(
                y[train_index],
                y[test_index],
                risk,
                tau=HORIZON_DAYS,
            )[0])
            rows.append({
                "repeat": repeat_index + 1,
                "fold": fold,
                "uno_c_index": c_index,
            })
            print(
                f"GPU repeat {repeat_index + 1}/5 fold {fold}/5 "
                f"Uno C={c_index:.4f}",
                flush=True,
            )

    frame = pd.DataFrame(rows)
    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "m2_1_gpu_xgb_folds.csv", index=False)
    pd.DataFrame([{
        "mean_uno_c": frame["uno_c_index"].mean(),
        "std_uno_c": frame["uno_c_index"].std(ddof=1),
        "median_uno_c": frame["uno_c_index"].median(),
        "gpu_status": status.message,
        "outer_repeats": 5,
        "outer_folds_completed": len(frame),
        "model": "XGBoost GPU survival:cox benchmark",
        "verification_passed": len(frame) == 25,
    }]).to_csv(output / "m2_1_gpu_verified.csv", index=False)
    print(json.dumps({
        "mean_uno_c": float(frame["uno_c_index"].mean()),
        "std_uno_c": float(frame["uno_c_index"].std(ddof=1)),
        "median_uno_c": float(frame["uno_c_index"].median()),
        "gpu": status.message,
    }, indent=2))


if __name__ == "__main__":
    main()

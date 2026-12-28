from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml

from src.data import load_cohort
from src.evaluate import bootstrap_uno_c, event_counts, uno_c_index
from src.harmonize import harmonize
from src.models import elastic_net, survival_y
from src.nested_cv import nested_cv


def main() -> None:
    config = yaml.safe_load(Path("config/config.yaml").read_text())
    horizon = float(config["evaluation_horizon_years"]) * 365.25
    train_config = config["cohorts"]["metabric"]

    train_expression, train_clinical = load_cohort(
        train_config["expression"], train_config["clinical"]
    )
    y_train = survival_y(train_clinical, horizon=horizon)

    nested_summary = nested_cv(
        train_expression,
        train_clinical,
        y_train,
        horizon=horizon,
        l1_ratios=[float(value) for value in config["l1_ratios"]],
        seed=int(config["seed"]),
        outer_folds=int(config["outer_folds"]),
        inner_folds=int(config["inner_folds"]),
        repeats=int(config["outer_repeats"]),
        top_features=int(config["top_variance_genes"]),
        use_gpu=True,
    )
    nested_output = Path("results/tables")
    nested_output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "repeat": result.repeat,
            "outer_fold": result.outer_fold,
            "uno_c_index": result.c_index,
            "selected_l1_ratio": result.l1_ratio,
            "selected_alpha": result.selected_alpha,
        }
        for result in nested_summary.folds
    ]).to_csv(nested_output / "internal_nested_cv.csv", index=False)
    pd.DataFrame([{
        "mean_uno_c": nested_summary.mean_c_index,
        "std_uno_c": nested_summary.std_c_index,
        "median_uno_c": nested_summary.median_c_index,
        "gpu_status": nested_summary.gpu_status,
        "outer_folds": int(config["outer_folds"]) * int(config["outer_repeats"]),
        "top_features": int(config["top_variance_genes"]),
    }]).to_csv(nested_output / "nested_cv_summary.csv", index=False)

    rows = []
    train_n, train_events = event_counts(train_clinical, horizon)
    rows.append({
        "cohort": "metabric",
        "role": "training",
        "patients": train_n,
        "events_at_horizon": train_events,
    })

    model = elastic_net(
        l1_ratio=0.5,
        alpha_min_ratio=float(config["alpha_min_ratio"]),
    )

    for harmonization in ("raw", "gene_zscore", "within_cohort_gene_zscore", "rank"):
        first_external = True
        for cohort_name, cohort in config["cohorts"].items():
            if cohort_name == "metabric":
                continue
            if not Path(cohort["expression"]).exists() or not Path(cohort["clinical"]).exists():
                continue
            target_expression, target_clinical = load_cohort(
                cohort["expression"], cohort["clinical"]
            )
            train_h, target_h = harmonize(
                train_expression, target_expression, method=harmonization
            )
            y_target = survival_y(target_clinical, horizon=horizon)

            model.fit(train_h.to_numpy(), y_train)
            risk = model.predict(target_h.to_numpy())
            c_index = uno_c_index(y_train, y_target, risk, tau=horizon)
            ci = bootstrap_uno_c(
                y_train,
                y_target,
                risk,
                tau=horizon,
                samples=int(config["bootstrap_samples"]),
                seed=int(config["seed"]),
            )
            target_n, target_events = event_counts(target_clinical, horizon)
            rows.append({
                "cohort": cohort_name,
                "role": cohort["role"],
                "harmonization": harmonization,
                "patients": target_n,
                "events_at_horizon": target_events,
                "uno_c_index": c_index,
                "bootstrap_mean": ci["mean"],
                "bootstrap_lower": ci["lower"],
                "bootstrap_upper": ci["upper"],
            })
            first_external = False

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "external_results.csv", index=False)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

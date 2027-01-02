from pathlib import Path
import json
import subprocess


TAG = "analysis-lock-v1"


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> None:
    lock_path = Path("analysis_lock_v1.json")
    if not lock_path.is_file():
        raise RuntimeError("analysis_lock_v1.json is missing")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    tag_commit = git("rev-parse", f"{TAG}^{{commit}}")
    if lock["tag_commit"] != tag_commit:
        raise RuntimeError("Lock tag commit does not match analysis_lock_v1.json")
    if lock["current_head"] != lock["tag_commit"]:
        raise RuntimeError("Lock record current_head is not the tag commit")
    if lock["primary_horizon_years"] != 5:
        raise RuntimeError("Lock primary horizon is not 5 years")
    if lock["primary_metric"] != "Uno's concordance index":
        raise RuntimeError("Lock primary metric is not Uno's C")
    if lock["primary_training_cohort"] != "metabric":
        raise RuntimeError("Lock training cohort is not METABRIC")
    if set(lock["external_cohorts"]) != {"tcga", "scanb"}:
        raise RuntimeError("Lock external cohorts are not TCGA and SCAN-B")
    if not lock["external_tuning_prohibited"]:
        raise RuntimeError("External tuning prohibition is not locked")
    if not lock["verification"]["tag_commit_matches_head"]:
        raise RuntimeError("Lock tag/head verification is false")

    print("M3.1 verification passed")
    print(json.dumps({
        "tag": TAG,
        "tag_commit": tag_commit,
        "primary_horizon_years": lock["primary_horizon_years"],
        "primary_metric": lock["primary_metric"],
        "training_cohort": lock["primary_training_cohort"],
        "external_cohorts": lock["external_cohorts"],
        "cohort_count": len(lock["cohort_data"]),
        "source_file_hashes": len(lock["source_hashes"]),
    }, indent=2))


if __name__ == "__main__":
    main()

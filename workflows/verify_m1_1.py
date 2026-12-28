from pathlib import Path
import hashlib
import json
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


EXPECTED = {
    "brca_metabric": 2509,
    "brca_tcga_pan_can_atlas_2018": 1084,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify() -> pd.DataFrame:
    root = Path("data/raw/api")
    rows = []

    for study_id, expected_count in EXPECTED.items():
        study_dir = root / study_id
        if not study_dir.exists():
            raise ValueError(f"Missing M1.1 study directory: {study_dir}")

        required = (
            "study.json",
            "molecular_profiles.json",
            "patients.json",
            "samples.json",
            "clinical_attributes.json",
        )
        for name in required:
            path = study_dir / name
            if not path.is_file():
                raise ValueError(f"Missing M1.1 file: {path}")
            json.loads(path.read_text(encoding="utf-8"))

        study = json.loads((study_dir / "study.json").read_text(encoding="utf-8"))
        patients = json.loads((study_dir / "patients.json").read_text(encoding="utf-8"))
        samples = json.loads((study_dir / "samples.json").read_text(encoding="utf-8"))
        profiles = json.loads((study_dir / "molecular_profiles.json").read_text(encoding="utf-8"))
        clinical_attributes = json.loads(
            (study_dir / "clinical_attributes.json").read_text(encoding="utf-8")
        )

        if study["allSampleCount"] != expected_count:
            raise ValueError(
                f"{study_id}: expected {expected_count} samples, "
                f"found metadata count {study['allSampleCount']}"
            )
        if len(patients) != expected_count:
            raise ValueError(
                f"{study_id}: expected {expected_count} patients, found {len(patients)}"
            )
        if len(samples) != expected_count:
            raise ValueError(
                f"{study_id}: expected {expected_count} samples, found {len(samples)}"
            )
        if not profiles:
            raise ValueError(f"{study_id}: molecular profiles are empty")
        if not clinical_attributes:
            raise ValueError(f"{study_id}: clinical attributes are empty")

        for path in sorted(study_dir.glob("*.json")):
            rows.append({
                "study_id": study_id,
                "file": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
                "json_valid": True,
            })

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    verified = pd.DataFrame(rows)
    verified.to_csv(output / "m1_1_verified_files.csv", index=False)
    return verified


def main() -> None:
    verified = verify()
    print("M1.1 verification passed")
    print(verified[["study_id", "file", "size_bytes"]].to_string(index=False))


if __name__ == "__main__":
    main()

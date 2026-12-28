from pathlib import Path
import shutil
import tarfile
import hashlib
import json
import time

import requests
import pandas as pd


URLS = {
    "metabric": "https://download.cbioportal.org/brca_metabric.tar.gz",
    "tcga": "https://download.cbioportal.org/brca_tcga_pan_can_atlas_2018.tar.gz",
}

API_BASE = "https://api.cbioportal.org/api"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def api_get(
    path: str,
    timeout: int = 120,
    retries: int = 3,
) -> tuple[dict | list | None, str | None]:
    url = f"{API_BASE}/{path}"
    last_error = None
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return response.json(), None
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    return None, last_error


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def inventory_directory(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rows.append({
                "relative_path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    return rows


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"Already downloaded: {destination}")
        return
    print(f"Downloading {url}")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with destination.open("wb") as output:
            shutil.copyfileobj(response.raw, output)


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        print(f"Already extracted: {destination}")
        return
    print(f"Extracting {archive}")
    with tarfile.open(archive, "r:gz") as tar:
        root = destination.resolve()
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"Unsafe archive member: {member.name}")
        tar.extractall(destination)


def main() -> None:
    raw = Path("data/raw")
    api_root = raw / "api"
    acquisition_rows = []

    for cohort, url in URLS.items():
        study_id = (
            "brca_metabric"
            if cohort == "metabric"
            else "brca_tcga_pan_can_atlas_2018"
        )
        archive = raw / f"{cohort}.tar.gz"
        archive_status = "not_downloaded"
        try:
            download(url, archive)
            if tarfile.is_tarfile(archive):
                extract(archive, raw / cohort)
                archive_status = "downloaded_and_extracted"
        except Exception as error:
            print(f"Direct archive download unavailable for {cohort}: {error}")

        study_payload, study_error = api_get(f"studies/{study_id}")
        profiles_payload, profiles_error = api_get(
            f"studies/{study_id}/molecular-profiles"
        )
        patients_payload, patients_error = api_get(
            f"studies/{study_id}/patients",
        )
        samples_payload, samples_error = api_get(
            f"studies/{study_id}/samples",
        )
        clinical_payload, clinical_error = api_get(
            f"studies/{study_id}/clinical-attributes",
        )

        if study_payload is None:
            raise RuntimeError(
                f"Official cBioPortal API failed for {study_id}: {study_error}"
            )

        study_dir = api_root / study_id
        study_dir.mkdir(parents=True, exist_ok=True)
        write_json(study_dir / "study.json", study_payload)
        if profiles_payload is not None:
            write_json(study_dir / "molecular_profiles.json", profiles_payload)
        if patients_payload is not None:
            write_json(study_dir / "patients.json", patients_payload)
        if samples_payload is not None:
            write_json(study_dir / "samples.json", samples_payload)
        if clinical_payload is not None:
            write_json(study_dir / "clinical_attributes.json", clinical_payload)

        acquisition_rows.append({
            "cohort": cohort,
            "study_id": study_id,
            "archive_status": archive_status,
            "archive_path": str(archive) if archive.exists() else "",
            "archive_sha256": sha256(archive) if archive.exists() else "",
            "study_api_status": "available" if study_payload is not None else "failed",
            "profiles_api_status": "available" if profiles_payload is not None else "failed",
            "patients_api_status": "available" if patients_payload is not None else "failed",
            "samples_api_status": "available" if samples_payload is not None else "failed",
            "clinical_attributes_api_status": "available" if clinical_payload is not None else "failed",
            "study_error": study_error or "",
            "profiles_error": profiles_error or "",
            "patients_error": patients_error or "",
            "samples_error": samples_error or "",
            "clinical_error": clinical_error or "",
            "api_directory": str(study_dir),
            "public_sample_count": study_payload.get("allSampleCount"),
        })

    acquired = pd.DataFrame(acquisition_rows)
    tables = Path("results/tables")
    tables.mkdir(parents=True, exist_ok=True)
    acquired.to_csv(tables / "m1_1_acquisition.csv", index=False)

    inventory = inventory_directory(raw)
    pd.DataFrame(inventory).to_csv(tables / "m1_1_file_inventory.csv", index=False)

    print(acquired.to_string(index=False))
    print(f"Inventory: {len(inventory)} files under {raw}")
    print("Official cBioPortal REST API data was saved when direct archives were unavailable.")
    print("SCAN-B/GSE96058 is not downloaded automatically.")
    print("Place SCAN-B expression and clinical CSV files in data/processed/ before running the pipeline.")


if __name__ == "__main__":
    main()

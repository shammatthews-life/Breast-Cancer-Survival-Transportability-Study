from pathlib import Path
import shutil
import tarfile

import requests


URLS = {
    "metabric": "https://download.cbioportal.org/brca_metabric.tar.gz",
    "tcga": "https://download.cbioportal.org/brca_tcga_pan_can_atlas_2018.tar.gz",
}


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
        tar.extractall(destination)


def main() -> None:
    raw = Path("data/raw")
    for cohort, url in URLS.items():
        archive = raw / f"{cohort}.tar.gz"
        download(url, archive)
        extract(archive, raw / cohort)

    print("TCGA and METABRIC downloads completed.")
    print("SCAN-B/GSE96058 is not downloaded automatically.")
    print("Place SCAN-B expression and clinical CSV files in data/processed/ before running the pipeline.")


if __name__ == "__main__":
    main()

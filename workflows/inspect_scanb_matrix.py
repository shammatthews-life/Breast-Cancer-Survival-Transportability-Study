from pathlib import Path
import csv


def parse_matrix(path: Path) -> None:
    with path.open("r", encoding="utf-8") as stream:
        lines = stream.readlines()

    for line in lines:
        if not line.startswith("!Sample_characteristics_ch1"):
            continue
        fields = next(csv.reader([line], delimiter="\t"), [])
        values = fields[1:]
        if not values:
            continue
        first = values[0].strip().strip('"')
        key = first.split(":", 1)[0].strip() if ":" in first else first
        print(f"{key}: {first}")


def main() -> None:
    for path in sorted(Path("data/raw/scanb").glob("*series_matrix.txt")):
        print(f"\n{path.name}")
        parse_matrix(path)


if __name__ == "__main__":
    main()

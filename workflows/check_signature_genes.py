from pathlib import Path

import pandas as pd


PAM50_GENES = {
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR",
    "ERBB2", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7", "KIF2C",
    "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MIA", "MYBL2",
    "MYC", "NAT1", "ORC6", "PGR", "PHGDH", "PTTG1", "RRM2",
    "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
}

PROLIFERATION_GENES = {
    "MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2", "PCNA",
}


def main() -> None:
    expression = pd.read_csv(
        "data/processed/metabric_expression.csv",
        index_col=0,
        nrows=1,
    )
    available = set(expression.columns)
    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for signature, genes in (
        ("PAM50", PAM50_GENES),
        ("proliferation", PROLIFERATION_GENES),
    ):
        present = sorted(genes.intersection(available))
        missing = sorted(genes.difference(available))
        rows.append({
            "signature": signature,
            "expected_gene_count": len(genes),
            "available_gene_count": len(present),
            "missing_gene_count": len(missing),
            "missing_genes": ",".join(missing),
        })
    pd.DataFrame(rows).to_csv(
        output / "published_signature_gene_coverage.csv",
        index=False,
    )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

"""Step 01: Load the raw FEVS public files and prepare respondent-level data.

Inputs (place in data/raw/, downloaded from https://www.opm.gov/fevs/public-data-file/):
  - 2024_OPM_FEVS_PRDF_rv20261007.csv   (2024 public release file)
  - 2023_OPM_FEVS_PRDF_Redacted.csv     (2023 public release file, redacted)

What this script does:
  - Keeps only the columns the analysis uses: DLEAVING, agency, POSTWT, the
    composite items, the standalone items Q71/Q37/Q41/Q91, and the
    overall-attitude items (retained only for the Check F mediation analysis
    in 06_robustness.py; they are never predictors in the main models).
  - Drops everything else, including Q16_1-Q16_6, Q39 and Q47, which are
    excluded from the analysis entirely.
  - Recodes the survey items to numbers ("X" = Do Not Know and blanks
    become missing). No FEVS item used here is reverse-worded, so no item
    is reverse-scored (verified against the codebook in the study).
  - Defines the two outcomes from DLEAVING:
      agency_transfer_departure = 1 if C or D, 0 if A (B and missing excluded)
      departure_only            = 1 if D, 0 if A or C
    Both are left missing at this stage wherever DLEAVING is B or missing;
    the analysis samples are built in 02_build_composites.py.

Outputs:
  - data/processed/respondents_2024.csv
  - data/processed/respondents_2023.csv
"""
import os

import numpy as np
import pandas as pd

from fevs_utils import COMPOSITES, ATTITUDE_ITEMS

RAW_FILES = {
    2024: "data/raw/2024_OPM_FEVS_PRDF_rv20261007.csv",
    2023: "data/raw/2023_OPM_FEVS_PRDF_Redacted.csv",
}

ITEMS = sorted({q for items in COMPOSITES.values() for q in items}
               | {"Q71", "Q37", "Q41", "Q91"} | set(ATTITUDE_ITEMS))


def prepare(path):
    df = pd.read_csv(path, dtype=str, low_memory=False)
    keep = ["DLEAVING", "agency", "POSTWT"] + ITEMS
    df = df[keep].copy()
    df.columns = [c.lower() if c in ("DLEAVING", "POSTWT") else c for c in df.columns]
    df = df.rename(columns={"DLEAVING": "dleaving", "POSTWT": "postwt"})
    for q in ITEMS:
        df[q] = pd.to_numeric(df[q], errors="coerce")
    df["postwt"] = pd.to_numeric(df["postwt"], errors="coerce")
    code = df["dleaving"]
    df["agency_transfer_departure"] = np.where(
        code.isin(["C", "D"]), 1.0, np.where(code == "A", 0.0, np.nan))
    df["departure_only"] = np.where(
        code == "D", 1.0, np.where(code.isin(["A", "C"]), 0.0, np.nan))
    return df


def main():
    os.makedirs("data/processed", exist_ok=True)
    for year, path in RAW_FILES.items():
        df = prepare(path)
        out = f"data/processed/respondents_{year}.csv"
        df.to_csv(out, index=False)
        counts = df["dleaving"].value_counts(dropna=False).to_dict()
        print(f"{year}: {len(df):,} respondents -> {out}; DLEAVING counts: {counts}")


if __name__ == "__main__":
    main()

"""Step 02: Build the OPM composites, the analysis samples, and the VIF filter.

Inputs:
  - data/processed/respondents_2024.csv, respondents_2023.csv (from step 01)

What this script does, separately for 2024 and 2023:
  - Scores the 20 OPM composites as the mean of answered items; a composite
    is missing when fewer than half of its items (rounded up) were answered.
  - Builds the predictor set: the 20 composites plus Pay Satisfaction (Q71),
    Q37, Q41, and the Q91 telework dummies (reference category = 3, "does
    not telework; required to be on site").
  - Analysis sample: DLEAVING in {A, C, D} and complete on all composites
    and standalone items. 2024: n = 485,203. 2023: n = 449,476.
  - Reports composite reliabilities (Cronbach's alpha; Pearson r for the
    two-item composites) on the 2024 analysis sample.
  - Runs the iterative VIF filter (remove the highest term until every term
    is below 5; the telework block is judged on GVIF^(1/(2*df)) against
    sqrt(5)). In both years this removes Resilience, Innovation and
    Communication, leaving 21 terms.

Outputs:
  - data/processed/analysis_2024_full.csv / analysis_2023_full.csv
    (all 24 terms, before the VIF filter; used by the robustness checks)
  - data/processed/analysis_2024.csv / analysis_2023.csv (final 21 terms)
  - results/sample_flow.csv, results/composite_reliability.csv,
    results/vif_filter_log.csv
"""
import os

import numpy as np
import pandas as pd

from fevs_utils import (COMPOSITES, STANDALONE_ITEMS, TELEWORK_DUMMIES,
                        cronbach_alpha, score_composites, vif_filter)

PAY = "Pay Satisfaction (Q71, from Global Satisfaction Index)"
Q37 = "My organization is successful at accomplishing its mission (Q37)"
Q41 = "The approval process in my organization allows timely delivery of my work (Q41)"


def build_frame(df):
    """Return (frame, flow_rows): predictors + outcomes, before completeness."""
    scores = score_composites(df)
    frame = pd.DataFrame(index=df.index)
    for name, s in scores.items():
        frame[name] = s
    frame[PAY] = df["Q71"]
    frame[Q37] = df["Q37"]
    frame[Q41] = df["Q41"]
    q91 = df["Q91"]
    for label, value in zip(TELEWORK_DUMMIES, [1, 2, 4]):
        frame[label] = (q91 == value).astype(float).where(q91.isin([1, 2, 3, 4]))
    frame["dleaving"] = df["dleaving"]
    frame["agency"] = df["agency"]
    frame["postwt"] = df["postwt"]
    frame["agency_transfer_departure"] = df["agency_transfer_departure"]
    frame["departure_only"] = df["departure_only"]
    flow = [("Respondents in the public file", len(df)),
            ("Missing DLEAVING (excluded)", int(df["dleaving"].isna().sum())),
            ("DLEAVING = B, planning to leave for other reasons (excluded)",
             int((df["dleaving"] == "B").sum()))]
    return frame, flow


def main():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    flow_rows, rel_rows, vif_rows = [], [], []
    comp_cols = list(COMPOSITES)
    term_cols_full = comp_cols + [PAY, Q37, Q41] + TELEWORK_DUMMIES
    for year in (2024, 2023):
        df = pd.read_csv(f"data/processed/respondents_{year}.csv")
        frame, flow = build_frame(df)
        base = frame["agency_transfer_departure"].notna()
        flow.append(("Missing at least one composite (excluded)",
                     int((base & frame[comp_cols].isna().any(axis=1)).sum())))
        step = base & frame[comp_cols].notna().all(axis=1)
        flow.append(("Missing a standalone item or Q91 (excluded)",
                     int((step & frame[[PAY, Q37, Q41] + TELEWORK_DUMMIES]
                          .isna().any(axis=1)).sum())))
        sample = frame[step & frame[[PAY, Q37, Q41] + TELEWORK_DUMMIES]
                       .notna().all(axis=1)].copy()
        flow.append(("Final analysis sample", len(sample)))
        flow_rows += [{"year": year, "step": s, "n": n} for s, n in flow]
        print(f"{year}: analysis sample n = {len(sample):,} "
              f"(outcome 1 = {int(sample['agency_transfer_departure'].sum()):,})")

        if year == 2024:
            for name, items in COMPOSITES.items():
                sub = df.loc[sample.index, items]
                if len(items) == 2:
                    r = sub.iloc[:, 0].corr(sub.iloc[:, 1])
                    rel_rows.append({"composite": name, "items": len(items),
                                     "reliability": round(float(r), 3),
                                     "type": "Pearson r (2 items)"})
                else:
                    rel_rows.append({"composite": name, "items": len(items),
                                     "reliability": round(cronbach_alpha(sub), 3),
                                     "type": "Cronbach alpha"})

        blocks = [[c] for c in comp_cols + [PAY, Q37, Q41]] + [TELEWORK_DUMMIES]
        block_names = comp_cols + [PAY, Q37, Q41] + [
            "Telework schedule (Q91, block of 3 dummies; reference = 3, does not telework)"]
        kept, log, _, _ = vif_filter(sample[term_cols_full], blocks, block_names)
        vif_rows += [{"year": year, "step": s, "removed": r, "value": v}
                     for s, r, v in log]
        removed = [r for _, r, _ in log]
        print(f"{year}: VIF filter removed {removed}; {len(kept)} terms remain")

        id_cols = ["dleaving", "agency", "postwt",
                   "agency_transfer_departure", "departure_only"]
        sample[id_cols + term_cols_full].to_csv(
            f"data/processed/analysis_{year}_full.csv", index=False)
        kept_cols = [c for c in term_cols_full
                     if c in kept or c in TELEWORK_DUMMIES]
        sample[id_cols + kept_cols].to_csv(
            f"data/processed/analysis_{year}.csv", index=False)

    pd.DataFrame(flow_rows).to_csv("results/sample_flow.csv", index=False)
    pd.DataFrame(rel_rows).to_csv("results/composite_reliability.csv", index=False)
    pd.DataFrame(vif_rows).to_csv("results/vif_filter_log.csv", index=False)
    print("Saved sample flow, reliabilities, VIF log, and analysis files.")


if __name__ == "__main__":
    main()

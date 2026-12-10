"""Step 07: Full replication on the 2023 FEVS public file.

Repeats the analysis on the 2023 sample (n = 449,476; same 21 terms, built
by steps 01-02 with the identical pipeline; the 2023 VIF filter removes the
same three composites). Three models:

  1. Agency Transfer + Departure (C or D vs A): exact dominance.
  2. Departure Only (D vs A or C): logistic regression with cluster-robust
     confidence intervals, exact dominance, and the POSTWT-weighted
     dominance check.
  3. Leave versus Move (D vs C, among those considering leaving): logistic
     regression and exact dominance.

2023 DLEAVING counts: Stay (A) = 338,374; Move (C) = 91,033;
Leave (D) = 20,069. Codes come from the dleaving column of the analysis
file, which step 02 carried through row by row from the sample build;
no merge on RandomID is used anywhere (RandomID is not unique in the
2023 public file).

Inputs:  data/processed/analysis_2023.csv (from step 02)
Outputs: results/dominance_agency_2023.csv, results/departure_model_2023.csv,
         results/dominance_departure_2023.csv,
         results/headtohead_model_2023.csv, results/headtohead_dominance_2023.csv,
         results/replication_summary_2023.csv
"""
import os

import numpy as np
import pandas as pd

from fevs_utils import (all_subset_r2, dominance_from_r2, fit_logit,
                        predictor_blocks, ranks_desc)

META = ["dleaving", "agency", "postwt", "agency_transfer_departure", "departure_only"]
PAY = "Pay Satisfaction (Q71, from Global Satisfaction Index)"


def dominance_table(X, y, term_names, blocks):
    corr = np.corrcoef(np.column_stack([y, X]), rowvar=False)
    r2 = all_subset_r2(corr, blocks)
    gen, _ = dominance_from_r2(r2, len(blocks))
    full = float(r2[-1])
    table = pd.DataFrame({"predictor": term_names, "weight": gen,
                          "percent_of_r2": gen / full * 100,
                          "rank": ranks_desc(gen),
                          "k0_contribution": [float(r2[1 << j])
                                              for j in range(len(blocks))]})
    return table.sort_values("rank"), full


def pay_row(table):
    r = table.loc[table["predictor"] == PAY].iloc[0]
    return float(r["percent_of_r2"]), int(r["rank"])


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("data/processed/analysis_2023.csv")
    terms = [c for c in df.columns if c not in META]
    term_names, blocks, _ = predictor_blocks(terms)
    X = df[terms].astype(float).values
    counts = df["dleaving"].value_counts().to_dict()
    print(f"2023 counts: A = {counts.get('A', 0):,}, C = {counts.get('C', 0):,}, "
          f"D = {counts.get('D', 0):,}; n = {len(df):,}")
    summary = [{"quantity": "n", "value": len(df)}]

    # 1. Agency Transfer + Departure dominance
    tab, full = dominance_table(X, df["agency_transfer_departure"].values,
                                term_names, blocks)
    tab.to_csv("results/dominance_agency_2023.csv", index=False)
    pct, rank = pay_row(tab)
    summary += [{"quantity": "Agency Transfer + Departure LPM R-squared", "value": round(full, 5)},
                {"quantity": "Agency Transfer + Departure Pay Satisfaction percent of R-squared", "value": round(pct, 2)},
                {"quantity": "Agency Transfer + Departure Pay Satisfaction rank", "value": rank}]
    print(f"2023 Agency Transfer + Departure: R-squared = {full:.5f}; Pay {pct:.2f} percent, rank {rank}")

    # 2. Departure Only: logit + dominance + weighted dominance
    y = df["departure_only"].astype(float).values
    rows, fit, _ = fit_logit(X, y, terms, groups=df["agency"].values, ci_from="cluster")
    pd.DataFrame(rows).to_csv("results/departure_model_2023.csv", index=False)
    tab, full = dominance_table(X, y, term_names, blocks)
    tab.to_csv("results/dominance_departure_2023.csv", index=False)
    pct, rank = pay_row(tab)
    pay_or = float(pd.DataFrame(rows).loc[
        pd.DataFrame(rows)["name"] == PAY, "or"].iloc[0])
    summary += [{"quantity": "Departure Only McFadden", "value": round(fit["mcfadden"], 4)},
                {"quantity": "Departure Only LPM R-squared", "value": round(full, 5)},
                {"quantity": "Departure Only Pay Satisfaction percent of R-squared", "value": round(pct, 2)},
                {"quantity": "Departure Only Pay Satisfaction rank", "value": rank},
                {"quantity": "Departure Only Pay Satisfaction odds ratio", "value": round(pay_or, 3)}]
    print(f"2023 departure only: McFadden = {fit['mcfadden']:.4f}, R-squared = {full:.5f}; "
          f"Pay {pct:.2f} percent, rank {rank}, OR = {pay_or:.3f}")

    w = df["postwt"].astype(float).values
    M = np.column_stack([y, X])
    wmean = (M * w[:, None]).sum(0) / w.sum()
    Mc = M - wmean
    cov = (Mc * w[:, None]).T @ Mc / w.sum()
    sd = np.sqrt(np.diag(cov))
    r2w = all_subset_r2(cov / np.outer(sd, sd), blocks)
    genw, _ = dominance_from_r2(r2w, len(blocks))
    share = float((y * w).sum() / w.sum())
    summary += [{"quantity": "Departure Only weighted Pay percent", "value": round(float(genw[term_names.index(PAY)] / r2w[-1] * 100), 2)},
                {"quantity": "Weighted share planning to leave the government (percent)", "value": round(share * 100, 2)}]
    print(f"2023 weighted: Pay {genw[term_names.index(PAY)] / r2w[-1] * 100:.2f} percent; "
          f"weighted leaving share = {share * 100:.2f} percent")

    # 3. Leave versus Move
    sub = df[df["dleaving"].isin(["C", "D"])]
    Xs = sub[terms].astype(float).values
    ys = (sub["dleaving"] == "D").astype(float).values
    rows, fit, _ = fit_logit(Xs, ys, terms, groups=sub["agency"].values, ci_from="cluster")
    pd.DataFrame(rows).to_csv("results/headtohead_model_2023.csv", index=False)
    tab, full = dominance_table(Xs, ys, term_names, blocks)
    tab.to_csv("results/headtohead_dominance_2023.csv", index=False)
    pct, rank = pay_row(tab)
    summary += [{"quantity": "Leave vs Move n", "value": len(sub)},
                {"quantity": "Leave vs Move McFadden", "value": round(fit["mcfadden"], 4)},
                {"quantity": "Leave vs Move Pay Satisfaction percent of R-squared", "value": round(pct, 2)},
                {"quantity": "Leave vs Move Pay Satisfaction rank", "value": rank}]
    print(f"2023 leave vs move: n = {len(sub):,}, McFadden = {fit['mcfadden']:.4f}; "
          f"Pay {pct:.2f} percent, rank {rank}")

    pd.DataFrame(summary).to_csv("results/replication_summary_2023.csv", index=False)
    print("2023 replication complete.")


if __name__ == "__main__":
    main()

"""Step 08: Destination model (2024): where leavers plan to go.

Part A: multinomial logistic regression with Stay (A) as the reference
category and two contrasts, Move within government (C) and Leave the
government (D), on the same 21 terms. Conventional and agency-clustered
standard errors.

Part B: the head-to-head model, Leave versus Move, fit on the 118,787
respondents considering leaving (1 = D, 0 = C): logistic regression with
cluster-robust confidence intervals, plus exact dominance analysis on the
linear probability model (all 2^21 subsets, telework dummies as one block).

Inputs:  data/processed/analysis_2024.csv (from step 02)
Outputs: results/destination_multinomial_2024.csv,
         results/destination_fit_2024.csv,
         results/destination_headtohead_2024.csv,
         results/destination_headtohead_dominance_2024.csv
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from fevs_utils import (all_subset_r2, dominance_from_r2, fit_logit,
                        predictor_blocks, ranks_desc)

META = ["dleaving", "agency", "postwt", "agency_transfer_departure", "departure_only"]


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("data/processed/analysis_2024.csv")
    terms = [c for c in df.columns if c not in META]
    X = df[terms].astype(float).values
    sds = X.std(0, ddof=1)
    Xd = sm.add_constant(X, has_constant="add")
    ycat = df["dleaving"].map({"A": 0, "C": 1, "D": 2}).astype(int).values

    # ---- Part A: multinomial ----------------------------------------------
    model = sm.MNLogit(ycat, Xd)
    res = model.fit(disp=0, maxiter=200)
    res_cl = model.fit(disp=0, maxiter=200, cov_type="cluster",
                       cov_kwds={"groups": df["agency"].values})
    rows = []
    # statsmodels stores the J-1 contrasts in columns 0..J-2 of params.
    for k, contrast in [(0, "Move (C) vs Stay (A)"), (1, "Leave (D) vs Stay (A)")]:
        for i, nm in enumerate(terms):
            b = float(res.params[i + 1, k])
            rows.append({
                "contrast": contrast, "predictor": nm, "coef": b,
                "se": float(res.bse[i + 1, k]),
                "se_cluster": float(res_cl.bse[i + 1, k]),
                "p": float(res.pvalues[i + 1, k]),
                "p_cluster": float(res_cl.pvalues[i + 1, k]),
                "or": float(np.exp(b)), "std_coef": float(b * sds[i]),
            })
    pd.DataFrame(rows).to_csv("results/destination_multinomial_2024.csv", index=False)
    counts = df["dleaving"].value_counts()
    fit_rows = [("n", len(df)), ("Stay (A)", int(counts["A"])),
                ("Move (C)", int(counts["C"])), ("Leave (D)", int(counts["D"])),
                ("McFadden pseudo R-squared", round(float(res.prsquared), 4))]
    pd.DataFrame(fit_rows, columns=["statistic", "value"]).to_csv(
        "results/destination_fit_2024.csv", index=False)
    print(f"Multinomial: n = {len(df):,}, McFadden = {res.prsquared:.4f}")

    # ---- Part B: Leave versus Move -----------------------------------------
    sub = df[df["dleaving"].isin(["C", "D"])]
    Xs = sub[terms].astype(float).values
    ys = (sub["dleaving"] == "D").astype(float).values
    rows, fit, _ = fit_logit(Xs, ys, terms, groups=sub["agency"].values,
                             ci_from="cluster")
    pd.DataFrame(rows).to_csv("results/destination_headtohead_2024.csv", index=False)

    term_names, blocks, _ = predictor_blocks(terms)
    corr = np.corrcoef(np.column_stack([ys, Xs]), rowvar=False)
    r2 = all_subset_r2(corr, blocks)
    gen, _ = dominance_from_r2(r2, len(blocks))
    full = float(r2[-1])
    table = pd.DataFrame({"predictor": term_names, "weight": gen,
                          "percent_of_r2": gen / full * 100,
                          "rank": ranks_desc(gen),
                          "k0_contribution": [float(r2[1 << j])
                                              for j in range(len(blocks))]})
    table.sort_values("rank").to_csv(
        "results/destination_headtohead_dominance_2024.csv", index=False)
    top = table.loc[table["rank"] == 1].iloc[0]
    print(f"Leave vs Move: n = {len(sub):,}, McFadden = {fit['mcfadden']:.4f}, "
          f"AUC = {fit['auc']:.4f}, LPM R-squared = {full:.5f}; top predictor "
          f"{top['predictor']} at {top['percent_of_r2']:.2f} percent")


if __name__ == "__main__":
    main()

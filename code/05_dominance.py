"""Step 05: Exact dominance analysis and Johnson relative weights (2024).

Runs for both outcomes (Agency Transfer + Departure; Departure Only).

Dominance analysis is fit on the linear probability model: the R-squared
of every one of the 2^21 subsets of the 21 terms is computed exactly from
the predictor correlation matrix (r' R^-1 r per subset), with the three
telework dummies treated as one block. General dominance weights sum
exactly to the full-model R-squared.

Johnson relative weights are computed on the logistic model (McFadden
scale, symmetric form) and their ranking is compared with the dominance
ranking (Spearman correlation; any rank difference over 3 places is
reported in the printed summary).

Inputs:  data/processed/analysis_2024.csv (from step 02)
Outputs: results/dominance_agency_2024.csv, results/dominance_departure_2024.csv,
         results/conditional_agency_2024.csv, results/conditional_departure_2024.csv,
         results/complete_pairs_agency_2024.csv, results/complete_pairs_departure_2024.csv
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fevs_utils import (all_subset_r2, complete_dominance, dominance_from_r2,
                        fit_logit, johnson_relative_weights, predictor_blocks,
                        ranks_desc)

META = ["dleaving", "agency", "postwt", "agency_transfer_departure", "departure_only"]


def run(df, outcome, tag):
    terms = [c for c in df.columns if c not in META]
    term_names, blocks, slices = predictor_blocks(terms)
    X = df[terms].astype(float).values
    y = df[outcome].astype(float).values

    corr = np.corrcoef(np.column_stack([y, X]), rowvar=False)
    r2 = all_subset_r2(corr, blocks)
    gen, cond = dominance_from_r2(r2, len(blocks))
    full = float(r2[-1])
    assert abs(gen.sum() - full) < 1e-9, "dominance weights must sum to R-squared"

    _, fit, params = fit_logit(X, y, terms, groups=df["agency"].values)
    eta = params[0] + X @ params[1:]
    rw, eps_sum = johnson_relative_weights(X, eta, fit["mcfadden"], slices)
    assert abs(eps_sum - 1) < 1e-8, "relative weights internal check failed"

    dom_rank = ranks_desc(gen)
    rw_rank = ranks_desc(rw)
    rho = float(spearmanr(dom_rank, rw_rank).statistic)
    table = pd.DataFrame({
        "predictor": term_names,
        "dominance_weight": gen,
        "percent_of_r2": gen / full * 100,
        "dominance_rank": dom_rank,
        "k0_contribution": [float(r2[1 << j]) for j in range(len(blocks))],
        "relative_weight": rw,
        "percent_of_mcfadden": rw / fit["mcfadden"] * 100,
        "relative_weight_rank": rw_rank,
    }).sort_values("dominance_rank")
    table.to_csv(f"results/dominance_{tag}_2024.csv", index=False)

    cond_df = pd.DataFrame(cond, index=term_names,
                           columns=[f"k={k}" for k in range(len(blocks))])
    cond_df.insert(0, "predictor", term_names)
    cond_df.to_csv(f"results/conditional_{tag}_2024.csv", index=False)

    pairs = complete_dominance(r2, len(blocks), term_names)
    pd.DataFrame(pairs, columns=["predictor_1", "predictor_2", "relationship",
                                 "min_difference", "max_difference"]).to_csv(
        f"results/complete_pairs_{tag}_2024.csv", index=False)

    big = [term_names[j] for j in range(len(blocks))
           if abs(int(dom_rank[j]) - int(rw_rank[j])) > 3]
    top = table.iloc[0]
    print(f"{tag}: LPM R-squared = {full:.5f}; top predictor "
          f"{top['predictor']} at {top['percent_of_r2']:.2f} percent; "
          f"RW vs dominance Spearman = {rho:.4f}; "
          f"rank differences over 3: {big if big else 'none'}")


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("data/processed/analysis_2024.csv")
    run(df, "agency_transfer_departure", "agency")
    run(df, "departure_only", "departure")


if __name__ == "__main__":
    main()

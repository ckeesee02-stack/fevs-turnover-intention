"""Step 03: Main model, Agency Transfer + Departure outcome (2024).

Outcome: 1 = planning to leave the current agency, whether for another
federal job (DLEAVING = C) or a job outside the federal government (D);
0 = planning to stay (A). This is the study's Step 2 model.

Inputs:  data/processed/analysis_2024.csv (from step 02; n = 485,203)
Outputs: results/agency_model_2024.csv (coefficient table),
         results/agency_fit_2024.csv (fit statistics)

Logistic regression on the 21 terms, unweighted, with conventional and
agency-clustered standard errors. Odds-ratio confidence intervals use the
conventional standard errors. A linear probability model on the same terms
gives the R-squared that the dominance analysis in step 05 decomposes.
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fevs_utils import fit_logit

META = ["dleaving", "agency", "postwt", "agency_transfer_departure", "departure_only"]


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("data/processed/analysis_2024.csv")
    terms = [c for c in df.columns if c not in META]
    X = df[terms].astype(float).values
    y = df["agency_transfer_departure"].astype(float).values

    rows, fit, _ = fit_logit(X, y, terms, groups=df["agency"].values,
                             ci_from="conventional")
    table = pd.DataFrame(rows)
    table.to_csv("results/agency_model_2024.csv", index=False)

    lpm = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
    fit_rows = [
        ("n", fit["n"]),
        ("Outcome = 1 (C or D)", fit["n_outcome_1"]),
        ("Outcome = 0 (A)", fit["n_outcome_0"]),
        ("McFadden pseudo R-squared", round(fit["mcfadden"], 4)),
        ("Nagelkerke R-squared", round(fit["nagelkerke"], 4)),
        ("AUC", round(fit["auc"], 4)),
        ("Linear probability model R-squared", round(float(lpm.rsquared), 5)),
        ("Weights", "Unweighted; POSTWT not used"),
    ]
    pd.DataFrame(fit_rows, columns=["statistic", "value"]).to_csv(
        "results/agency_fit_2024.csv", index=False)
    print(f"Agency Transfer + Departure (2024): n = {fit['n']:,}, "
          f"McFadden = {fit['mcfadden']:.4f}, AUC = {fit['auc']:.4f}, "
          f"LPM R-squared = {lpm.rsquared:.5f}")
    print(table.sort_values("or").head(3)[["name", "or"]].to_string(index=False))


if __name__ == "__main__":
    main()

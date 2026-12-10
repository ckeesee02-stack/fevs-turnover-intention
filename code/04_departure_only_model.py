"""Step 04: Departure Only model (2024), the government view.

Outcome: 1 = planning to leave the federal government (DLEAVING = D);
0 = staying in federal service, whether planning to stay in the agency (A)
or to move to another federal job (C). This is the study's Step 7 model.

Inputs:  data/processed/analysis_2024.csv (from step 02; n = 485,203)
Outputs: results/departure_model_2024.csv (coefficient table),
         results/departure_fit_2024.csv (fit statistics)

Logistic regression on the same 21 terms as step 03, unweighted, with
conventional and agency-clustered standard errors. Here the odds-ratio
confidence intervals use the cluster-robust standard errors, matching the
study's Step 7 specification.
"""
import os

import pandas as pd
import statsmodels.api as sm

from fevs_utils import fit_logit

META = ["dleaving", "agency", "postwt", "agency_transfer_departure", "departure_only"]


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("data/processed/analysis_2024.csv")
    terms = [c for c in df.columns if c not in META]
    X = df[terms].astype(float).values
    y = df["departure_only"].astype(float).values

    rows, fit, _ = fit_logit(X, y, terms, groups=df["agency"].values,
                             ci_from="cluster")
    pd.DataFrame(rows).to_csv("results/departure_model_2024.csv", index=False)

    lpm = sm.OLS(y, sm.add_constant(X, has_constant="add")).fit()
    fit_rows = [
        ("n", fit["n"]),
        ("Outcome = 1 (D)", fit["n_outcome_1"]),
        ("Outcome = 0 (A or C)", fit["n_outcome_0"]),
        ("McFadden pseudo R-squared", round(fit["mcfadden"], 4)),
        ("Nagelkerke R-squared", round(fit["nagelkerke"], 4)),
        ("AUC", round(fit["auc"], 4)),
        ("Linear probability model R-squared", round(float(lpm.rsquared), 5)),
        ("Weights", "Unweighted; POSTWT not used"),
    ]
    pd.DataFrame(fit_rows, columns=["statistic", "value"]).to_csv(
        "results/departure_fit_2024.csv", index=False)
    print(f"Departure Only (2024): n = {fit['n']:,}, "
          f"McFadden = {fit['mcfadden']:.4f}, AUC = {fit['auc']:.4f}, "
          f"LPM R-squared = {lpm.rsquared:.5f}")


if __name__ == "__main__":
    main()

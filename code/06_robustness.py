"""Step 06: Robustness checks (2024).

Four checks from the study, plus the survey-weighted dominance runs:

  Weighted: exact dominance for both outcomes using the POSTWT-weighted
    correlation matrix, with the weighted outcome shares.
  Check A: Intrinsic Work Experience rescored without Q3 (mean of Q2, Q4,
    Q6, Q7; at least 2 of 4 answered). Agency outcome; sample rebuilt.
  Check B: the three VIF-removed composites (Resilience, Innovation,
    Communication) added back, 24 terms, exact dominance over 2^24 subsets.
  Check C: outcome recoded so DLEAVING = B ("leaving for other reasons")
    counts as leaving: 1 = B, C or D; 0 = A. Sample rebuilt.
  Check F: mediation check. The eight dropped overall-attitude items
    (Q70, Q72, Q46, Q86-Q90) are added to the Step 03 logistic model as
    standalone items (sample rebuilt to require them), and the change in
    each predictor's standardized coefficient is reported.

Inputs:  data/processed/respondents_2024.csv (step 01),
         data/processed/analysis_2024.csv and analysis_2024_full.csv (step 02),
         results/dominance_agency_2024.csv (step 05, for rank comparisons)
Outputs: results/weighted_dominance_2024.csv, results/check_a_dominance.csv,
         results/check_b_dominance.csv, results/check_c_dominance.csv,
         results/check_f_attenuation.csv, results/robustness_summary.csv
"""
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

from fevs_utils import (ATTITUDE_ITEMS, COMPOSITES, all_subset_r2,
                        dominance_from_r2, predictor_blocks, ranks_desc,
                        score_composites)

PAY = "Pay Satisfaction (Q71, from Global Satisfaction Index)"
Q37 = "My organization is successful at accomplishing its mission (Q37)"
Q41 = "The approval process in my organization allows timely delivery of my work (Q41)"
IWE = "Intrinsic Work Experience"
DUMMY_LABELS = [
    "Telework: Q91 = 1 (Teleworks frequently or has a remote work agreement)",
    "Telework: Q91 = 2 (Teleworks infrequently; ranging from as-needed up to two days a week)",
    "Telework: Q91 = 4 (Chooses not to telework)",
]
KEPT_COMPOSITES = [c for c in COMPOSITES
                   if c not in ("Resilience", "Innovation", "Communication")]


def build_terms(resp, composites):
    """Predictor frame (24 terms max) from a respondents file."""
    scores = score_composites(resp, composites)
    frame = pd.DataFrame(index=resp.index)
    for name, s in scores.items():
        frame[name] = s
    frame[PAY] = resp["Q71"]
    frame[Q37] = resp["Q37"]
    frame[Q41] = resp["Q41"]
    q91 = resp["Q91"]
    for label, value in zip(DUMMY_LABELS, [1, 2, 4]):
        frame[label] = (q91 == value).astype(float).where(q91.isin([1, 2, 3, 4]))
    return frame


def dominance_table(X, y, tag):
    terms = list(X.columns)
    term_names, blocks, _ = predictor_blocks(terms)
    corr = np.corrcoef(np.column_stack([y, X.astype(float).values]), rowvar=False)
    r2 = all_subset_r2(corr, blocks)
    gen, _ = dominance_from_r2(r2, len(blocks))
    full = float(r2[-1])
    table = pd.DataFrame({"predictor": term_names, "weight": gen,
                          "percent_of_r2": gen / full * 100,
                          "rank": ranks_desc(gen)}).sort_values("rank")
    table.to_csv(f"results/check_{tag}_dominance.csv", index=False)
    return table, full


def main():
    os.makedirs("results", exist_ok=True)
    summary = []
    main_dom = pd.read_csv("results/dominance_agency_2024.csv")
    main_rank = dict(zip(main_dom["predictor"], main_dom["dominance_rank"]))

    # ---- Survey-weighted dominance, both outcomes -------------------------
    df = pd.read_csv("data/processed/analysis_2024.csv")
    meta = ["dleaving", "agency", "postwt", "agency_transfer_departure", "departure_only"]
    terms = [c for c in df.columns if c not in meta]
    term_names, blocks, _ = predictor_blocks(terms)
    X = df[terms].astype(float).values
    w = df["postwt"].astype(float).values
    wrows = []
    for outcome in ("agency_transfer_departure", "departure_only"):
        y = df[outcome].astype(float).values
        M = np.column_stack([y, X])
        wmean = (M * w[:, None]).sum(0) / w.sum()
        Mc = M - wmean
        cov = (Mc * w[:, None]).T @ Mc / w.sum()
        sd = np.sqrt(np.diag(cov))
        corr_w = cov / np.outer(sd, sd)
        r2 = all_subset_r2(corr_w, blocks)
        gen, _ = dominance_from_r2(r2, len(blocks))
        full = float(r2[-1])
        share = float((y * w).sum() / w.sum())
        for j, nm in enumerate(term_names):
            wrows.append({"outcome": outcome, "predictor": nm, "weight": gen[j],
                          "percent_of_r2": gen[j] / full * 100,
                          "rank": int(ranks_desc(gen)[j]),
                          "weighted_r2": full, "weighted_outcome_share": share})
        print(f"weighted {outcome}: R-squared = {full:.5f}, "
              f"weighted outcome share = {share * 100:.2f} percent")
    pd.DataFrame(wrows).to_csv("results/weighted_dominance_2024.csv", index=False)

    resp = pd.read_csv("data/processed/respondents_2024.csv")

    # ---- Check A: Intrinsic Work Experience without Q3 --------------------
    comp_a = dict(COMPOSITES)
    comp_a[IWE] = ["Q2", "Q4", "Q6", "Q7"]
    frame_a = build_terms(resp, comp_a)
    cols21 = KEPT_COMPOSITES + [PAY, Q37, Q41] + DUMMY_LABELS
    ok = (resp["agency_transfer_departure"].notna()
          & frame_a[list(comp_a)].notna().all(axis=1)
          & frame_a[[PAY, Q37, Q41] + DUMMY_LABELS].notna().all(axis=1))
    tab, full = dominance_table(frame_a.loc[ok, cols21],
                                resp.loc[ok, "agency_transfer_departure"].values, "a")
    rho = float(spearmanr([main_rank[p] for p in tab["predictor"]],
                          tab["rank"]).statistic)
    summary.append({"check": "A: Intrinsic Work Experience without Q3",
                    "n": int(ok.sum()), "r2": round(full, 5),
                    "pay_percent": round(float(tab.loc[tab["predictor"] == PAY, "percent_of_r2"].iloc[0]), 2),
                    "iwe_percent": round(float(tab.loc[tab["predictor"] == IWE, "percent_of_r2"].iloc[0]), 2),
                    "spearman_vs_main": round(rho, 4)})
    print(f"Check A: n = {int(ok.sum()):,}, R-squared = {full:.5f}, Spearman = {rho:.4f}")

    # ---- Check B: VIF-removed composites added back (24 terms) ------------
    full24 = pd.read_csv("data/processed/analysis_2024_full.csv")
    terms24 = [c for c in full24.columns if c not in meta]
    tab, full = dominance_table(full24[terms24],
                                full24["agency_transfer_departure"].values, "b")
    shared = [p for p in tab["predictor"] if p in main_rank]
    rho = float(spearmanr([main_rank[p] for p in shared],
                          [int(tab.loc[tab["predictor"] == p, "rank"].iloc[0])
                           for p in shared]).statistic)
    added = tab[tab["predictor"].isin(["Resilience", "Innovation", "Communication"])]
    summary.append({"check": "B: VIF-removed composites added back (24 terms)",
                    "n": len(full24), "r2": round(full, 5),
                    "pay_percent": round(float(tab.loc[tab["predictor"] == PAY, "percent_of_r2"].iloc[0]), 2),
                    "iwe_percent": round(float(tab.loc[tab["predictor"] == IWE, "percent_of_r2"].iloc[0]), 2),
                    "spearman_vs_main": round(rho, 4),
                    "note": "; ".join(f"{r.predictor} rank {r.rank}" for r in added.itertuples())})
    print(f"Check B: R-squared = {full:.5f}; added-back ranks: "
          + ", ".join(f"{r.predictor} {r.rank}" for r in added.itertuples()))

    # ---- Check C: DLEAVING = B counted as leaving --------------------------
    frame_c = build_terms(resp, COMPOSITES)
    y_c = np.where(resp["dleaving"].isin(["B", "C", "D"]), 1.0,
                   np.where(resp["dleaving"] == "A", 0.0, np.nan))
    ok = (~np.isnan(y_c) & frame_c[list(COMPOSITES)].notna().all(axis=1)
          & frame_c[[PAY, Q37, Q41] + DUMMY_LABELS].notna().all(axis=1))
    tab, full = dominance_table(frame_c.loc[ok, cols21], y_c[ok], "c")
    rho = float(spearmanr([main_rank[p] for p in tab["predictor"]],
                          tab["rank"]).statistic)
    summary.append({"check": "C: DLEAVING = B coded as leaving",
                    "n": int(ok.sum()), "r2": round(full, 5),
                    "pay_percent": round(float(tab.loc[tab["predictor"] == PAY, "percent_of_r2"].iloc[0]), 2),
                    "iwe_percent": round(float(tab.loc[tab["predictor"] == IWE, "percent_of_r2"].iloc[0]), 2),
                    "spearman_vs_main": round(rho, 4)})
    print(f"Check C: n = {int(ok.sum()):,}, R-squared = {full:.5f}, Spearman = {rho:.4f}")

    # ---- Check F: overall-attitude items added back (mediation) -----------
    frame_f = build_terms(resp, COMPOSITES)
    ok = (resp["agency_transfer_departure"].notna()
          & frame_f[list(COMPOSITES)].notna().all(axis=1)
          & frame_f[[PAY, Q37, Q41] + DUMMY_LABELS].notna().all(axis=1)
          & resp[ATTITUDE_ITEMS].notna().all(axis=1))
    X21 = frame_f.loc[ok, cols21].astype(float).values
    y = resp.loc[ok, "agency_transfer_departure"].astype(float).values
    Xa = np.column_stack([X21, resp.loc[ok, ATTITUDE_ITEMS].astype(float).values])
    sds = X21.std(0, ddof=1)

    def std_coefs(Xm):
        res = sm.Logit(y, sm.add_constant(Xm, has_constant="add")).fit(disp=0, maxiter=100)
        return res.params[1:], 1 - res.llf / res.llnull

    base, mcf_base = std_coefs(X21)
    ext, mcf_ext = std_coefs(Xa)
    att = pd.DataFrame({
        "predictor": cols21,
        "std_coef_base": base * sds,
        "std_coef_with_attitudes": ext[:len(cols21)] * sds,
    })
    att["percent_change"] = (att["std_coef_with_attitudes"].abs()
                             - att["std_coef_base"].abs()) / att["std_coef_base"].abs() * 100
    att.to_csv("results/check_f_attenuation.csv", index=False)
    summary.append({"check": "F: overall-attitude items added (mediation)",
                    "n": int(ok.sum()),
                    "note": f"McFadden {mcf_base:.4f} -> {mcf_ext:.4f}; "
                            f"Pay std coef {att.loc[att['predictor'] == PAY, 'std_coef_base'].iloc[0]:.3f} -> "
                            f"{att.loc[att['predictor'] == PAY, 'std_coef_with_attitudes'].iloc[0]:.3f}"})
    print(f"Check F: n = {int(ok.sum()):,}, McFadden {mcf_base:.4f} -> {mcf_ext:.4f}")

    pd.DataFrame(summary).to_csv("results/robustness_summary.csv", index=False)
    print("Robustness checks complete.")


if __name__ == "__main__":
    main()

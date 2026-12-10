"""Shared helpers for the FEVS turnover-intention analysis.

Used by scripts 02 to 08: the OPM composite definitions and scoring rule,
the iterative VIF filter, exact all-subsets R-squared computation from a
correlation matrix, dominance analysis, and Johnson's relative weights.

No file paths are defined here; each script handles its own input/output.
"""
import itertools
import math

import numpy as np

# ---------------------------------------------------------------------------
# OPM 2024 FEVS Technical Report composites: official name -> survey items.
# No item appears in more than one composite. The Global Satisfaction Index
# contributes only Q71 after the overall-attitude items are dropped, so Q71
# enters the models as a standalone item; the Employee Experience Index
# (Q86-Q90) is empty after the drops and is omitted.
# ---------------------------------------------------------------------------
COMPOSITES = {
    "Leaders Lead": ["Q57", "Q58", "Q59", "Q61", "Q62"],
    "Supervisors": ["Q48", "Q50", "Q51", "Q52", "Q54"],
    "Intrinsic Work Experience": ["Q2", "Q3", "Q4", "Q6", "Q7"],
    "Performance Confidence Index": ["Q20", "Q21", "Q22", "Q23"],
    "Employee Development": ["Q1", "Q10"],
    "Employee Voice": ["Q25", "Q66", "Q67"],
    "Employee Welfare": ["Q36", "Q43", "Q44"],
    "Work-Life Support": ["Q5", "Q34", "Q49", "Q63"],
    "Resilience": ["Q28", "Q31", "Q42", "Q65"],
    "Innovation": ["Q27", "Q29", "Q30", "Q64"],
    "Autonomy": ["Q13", "Q14"],
    "Accountability": ["Q11", "Q53"],
    "Goal Clarity": ["Q26", "Q38"],
    "Performance Feedback": ["Q12", "Q55", "Q56"],
    "Recognition": ["Q17", "Q35", "Q69"],
    "Communication": ["Q40", "Q60", "Q68"],
    "Cooperation": ["Q15", "Q18"],
    "Customer Responsiveness": ["Q32", "Q33"],
    "Merit Principles": ["Q8", "Q45"],
    "Performance Resources": ["Q9", "Q19", "Q24"],
}

STANDALONE_ITEMS = {
    "Pay Satisfaction (Q71, from Global Satisfaction Index)": "Q71",
    "My organization is successful at accomplishing its mission (Q37)": "Q37",
    "The approval process in my organization allows timely delivery of my work (Q41)": "Q41",
}

TELEWORK_NAME = "Telework schedule (Q91, block of 3 dummies; reference = 3, does not telework)"
TELEWORK_DUMMIES = [
    "Telework: Q91 = 1 (Teleworks frequently or has a remote work agreement)",
    "Telework: Q91 = 2 (Teleworks infrequently; ranging from as-needed up to two days a week)",
    "Telework: Q91 = 4 (Chooses not to telework)",
]

# Overall-attitude items dropped from the predictor set (Step 1 of the study).
# They are retained in the processed data only for the Check F mediation
# analysis in 06_robustness.py.
ATTITUDE_ITEMS = ["Q70", "Q72", "Q46", "Q86", "Q87", "Q88", "Q89", "Q90"]


def score_composites(df, composites=None):
    """Score composites as the mean of answered items.

    A composite is missing when the respondent answered fewer than half of
    its items (rounded up): 2 items -> at least 1, 3 -> at least 2,
    4 -> at least 2, 5 -> at least 3. "X" (Do Not Know) and blanks must
    already be coded as NaN by the caller.
    """
    if composites is None:
        composites = COMPOSITES
    out = {}
    for name, items in composites.items():
        sub = df[items]
        answered = sub.notna().sum(axis=1)
        out[name] = sub.mean(axis=1).where(answered >= math.ceil(len(items) / 2))
    return out


def cronbach_alpha(sub):
    """Cronbach's alpha for a DataFrame of items (complete rows only)."""
    m = sub.dropna()
    k = m.shape[1]
    if len(m) < 10 or k < 2:
        return float("nan")
    item_var = m.var(axis=0, ddof=1).sum()
    total_var = m.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def _gvif(corr, idxs):
    """Generalized VIF for a set of columns of a correlation matrix."""
    idxs = list(idxs)
    rest = [i for i in range(corr.shape[0]) if i not in idxs]
    d_all = np.linalg.slogdet(corr)[1]
    d_s = np.linalg.slogdet(corr[np.ix_(idxs, idxs)])[1]
    d_r = np.linalg.slogdet(corr[np.ix_(rest, rest)])[1] if rest else 0.0
    return float(np.exp(d_s + d_r - d_all))


def vif_filter(X, block_cols, block_names, threshold=5.0):
    """Iteratively remove the highest-VIF term until all are below threshold.

    X: DataFrame of predictor columns. block_cols: list of lists of column
    names, one list per model term (the telework dummies form one block).
    A single-column term is judged on its VIF; a multi-column block on
    GVIF^(1/(2*df)) against sqrt(threshold). Returns (kept_names, log_rows)
    where log_rows are (step, removed_name, value_at_removal).
    """
    corr = np.corrcoef(X[[c for cols in block_cols for c in cols]].astype(float).values,
                       rowvar=False)
    col_pos = {}
    pos = 0
    for cols in block_cols:
        for c in cols:
            col_pos[c] = pos
            pos += 1
    active = list(range(len(block_cols)))
    log = []
    step = 0
    while True:
        worst, worst_metric, worst_ratio = None, None, 0.0
        metrics = {}
        for ti in active:
            idxs = [col_pos[c] for c in block_cols[ti]]
            df = len(idxs)
            g = _gvif(corr, idxs)
            metric = g if df == 1 else g ** (1 / (2 * df))
            metrics[ti] = metric
            limit = threshold if df == 1 else math.sqrt(threshold)
            if metric >= limit and metric / limit > worst_ratio:
                worst, worst_metric, worst_ratio = ti, metric, metric / limit
        if worst is None:
            return [block_names[ti] for ti in active], log, metrics, active
        step += 1
        log.append((step, block_names[worst], round(float(worst_metric), 3)))
        active.remove(worst)


def all_subset_r2(corr, blocks, chunk=16384):
    """Exact R-squared for every subset of predictor blocks.

    corr: (P+1) x (P+1) correlation matrix with the outcome in row/column 0
    and the P predictor columns after it. blocks: list of lists of predictor
    column indices (0-based within the predictors). Returns an array of
    length 2**len(blocks), indexed by the block bitmask, with the R-squared
    of the linear regression of the outcome on that subset of columns,
    computed as r' R^-1 r for each subset (batched linear solves).
    """
    nb = len(blocks)
    total = 1 << nb
    r2 = np.zeros(total)
    masks = np.arange(total)
    pop = np.zeros(total, dtype=np.int32)
    for b in range(nb):
        pop += ((masks >> b) & 1).astype(np.int32)
    for k in range(1, nb + 1):
        sel = masks[pop == k]
        for start in range(0, len(sel), chunk):
            part = sel[start:start + chunk]
            cols_list = []
            for m in part:
                cols = []
                mm = int(m)
                for b in range(nb):
                    if (mm >> b) & 1:
                        cols.extend(blocks[b])
                cols_list.append(cols)
            # group by column count (the telework block adds 3 columns)
            by_kc = {}
            for i, cols in enumerate(cols_list):
                by_kc.setdefault(len(cols), []).append(i)
            for kc, ii in by_kc.items():
                idx = np.array([cols_list[i] for i in ii], dtype=int) + 1
                a = corr[idx[:, :, None], idx[:, None, :]]
                rhs = corr[0, idx]
                beta = np.linalg.solve(a, rhs[:, :, None])[:, :, 0]
                vals = np.einsum("ij,ij->i", rhs, beta)
                r2[part[ii]] = vals
    return r2


def dominance_from_r2(r2, nb):
    """General and conditional dominance weights from an all-subsets table.

    Returns (general_weights, conditional) where conditional[j, k] is block
    j's average added R-squared over subsets of exactly k other blocks.
    The general weights sum exactly to the full-model R-squared.
    """
    total = 1 << nb
    masks = np.arange(total)
    pop = np.zeros(total, dtype=np.int32)
    for b in range(nb):
        pop += ((masks >> b) & 1).astype(np.int32)
    gen = np.zeros(nb)
    cond = np.zeros((nb, nb))
    for j in range(nb):
        without = masks[((masks >> j) & 1) == 0]
        delta = r2[without | (1 << j)] - r2[without]
        sizes = pop[without]
        sums = np.bincount(sizes, weights=delta, minlength=nb + 1)
        cnts = np.bincount(sizes, minlength=nb + 1)
        cond[j] = [sums[k] / cnts[k] if cnts[k] > 0 else 0.0 for k in range(nb)]
        gen[j] = cond[j].mean()
    return gen, cond


def complete_dominance(r2, nb, names):
    """For every pair of blocks, whether one completely dominates the other.

    Returns rows of (name_1, name_2, relationship, min_diff, max_diff) where
    the differences are R2(S + block_1) - R2(S + block_2) over all subsets S
    containing neither block.
    """
    total = 1 << nb
    masks = np.arange(total)
    rows = []
    for i, j in itertools.combinations(range(nb), 2):
        base = masks[(((masks >> i) & 1) == 0) & (((masks >> j) & 1) == 0)]
        d = r2[base | (1 << i)] - r2[base | (1 << j)]
        if d.min() >= 0:
            rel = f"{names[i]} completely dominates {names[j]}"
        elif d.max() <= 0:
            rel = f"{names[j]} completely dominates {names[i]}"
        else:
            rel = "Neither completely dominates"
        rows.append((names[i], names[j], rel, float(d.min()), float(d.max())))
    return rows


def johnson_relative_weights(X, eta, mcfadden, block_slices):
    """Johnson's relative weights on a logistic model (McFadden scale).

    Symmetric (Tonidandel and LeBreton) form: with R the predictor
    correlation matrix, A = R^(1/2), Z = X_std R^(-1/2), and gamma the
    coefficients from regressing the standardized linear predictor eta on
    Z, each column's weight is sum_k A[j,k]^2 * gamma[k]^2. Column weights
    are summed within blocks and scaled so they total mcfadden.
    block_slices: list of (start, stop) column ranges, one per model term.
    Returns (block_weights, raw_eps_sum); raw_eps_sum equals 1 before
    scaling, which is the internal check.
    """
    Xs = (X - X.mean(0)) / X.std(0, ddof=1)
    R = np.corrcoef(X, rowvar=False)
    ev, V = np.linalg.eigh(R)
    a_half = V @ np.diag(np.sqrt(ev)) @ V.T
    r_inv_half = V @ np.diag(1.0 / np.sqrt(ev)) @ V.T
    Z = Xs @ r_inv_half
    eta_s = (eta - eta.mean()) / eta.std(ddof=1)
    gamma = np.linalg.lstsq(Z, eta_s, rcond=None)[0]
    eps = (a_half ** 2) @ (gamma ** 2)
    blocks = np.array([eps[s:e].sum() for s, e in block_slices]) * mcfadden
    return blocks, float(eps.sum())


def fit_logit(X, y, names, groups=None, ci_from="conventional"):
    """Binary logistic regression with optional cluster-robust SEs.

    X: (n, p) predictor matrix without intercept. y: 0/1 outcome. names:
    predictor names. groups: cluster labels (e.g. agency) or None.
    ci_from: which standard errors the odds-ratio confidence interval uses.
    Returns (rows, fit, params): rows is a list of dicts, one per predictor;
    fit holds n, outcome counts, McFadden and Nagelkerke pseudo R-squared
    and AUC; params includes the intercept first.
    """
    import statsmodels.api as sm
    from sklearn.metrics import roc_auc_score

    Xd = sm.add_constant(X, has_constant="add")
    model = sm.Logit(y, Xd)
    res = model.fit(disp=0, maxiter=100)
    if groups is not None:
        res_cl = model.fit(disp=0, maxiter=100, cov_type="cluster",
                           cov_kwds={"groups": groups})
    else:
        res_cl = res
    n = len(y)
    mcfadden = 1 - res.llf / res.llnull
    nagelkerke = ((1 - np.exp((2 / n) * (res.llnull - res.llf)))
                  / (1 - np.exp((2 / n) * res.llnull)))
    sds = X.std(0, ddof=1)
    rows = []
    for i, nm in enumerate(names):
        b = float(res.params[i + 1])
        se = float(res.bse[i + 1])
        se_cl = float(res_cl.bse[i + 1])
        se_ci = se_cl if ci_from == "cluster" else se
        rows.append({
            "name": nm, "coef": b, "se": se, "se_cluster": se_cl,
            "p": float(res.pvalues[i + 1]), "p_cluster": float(res_cl.pvalues[i + 1]),
            "or": float(np.exp(b)),
            "or_lo": float(np.exp(b - 1.96 * se_ci)),
            "or_hi": float(np.exp(b + 1.96 * se_ci)),
            "std_coef": float(b * sds[i]),
        })
    fit = {"n": int(n), "n_outcome_1": int(np.sum(y == 1)),
           "n_outcome_0": int(np.sum(y == 0)),
           "mcfadden": float(mcfadden), "nagelkerke": float(nagelkerke),
           "auc": float(roc_auc_score(y, res.predict(Xd)))}
    return rows, fit, res.params


def predictor_blocks(columns):
    """Group predictor columns into model terms (telework dummies = 1 block).

    Returns (term_names, blocks, block_slices): blocks are column-index
    lists into the predictor matrix; block_slices are (start, stop) ranges
    for the relative-weights computation.
    """
    term_names, blocks, slices = [], [], []
    pos = 0
    i = 0
    while i < len(columns):
        if columns[i].startswith("Telework:"):
            j = i
            while j < len(columns) and columns[j].startswith("Telework:"):
                j += 1
            term_names.append(TELEWORK_NAME)
            blocks.append(list(range(i, j)))
            slices.append((pos, pos + (j - i)))
            pos += j - i
            i = j
        else:
            term_names.append(columns[i])
            blocks.append([i])
            slices.append((pos, pos + 1))
            pos += 1
            i += 1
    return term_names, blocks, slices


def ranks_desc(values):
    """1-based ranks, largest value first."""
    order = np.argsort(-np.asarray(values))
    ranks = np.empty(len(values), dtype=int)
    for r, b in enumerate(order):
        ranks[b] = r + 1
    return ranks

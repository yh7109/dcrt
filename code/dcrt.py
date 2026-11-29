"""Truncation rules for ranked lists: DCRT and the baselines of the paper.

Every rule maps a query (features x, score list s) to a cut-off k_hat in {1..N}; the context is the top-k_hat
documents. The stopping depth K*(q) is the smallest k at which the recall target is reached, and a query is
covered iff K*(q) <= k_hat(q).

Conformal rules (finite-sample marginal guarantee P(K* <= k_hat) >= 1 - alpha); paper names in brackets:
  m_cf_k        conformal fixed depth [CF-k]
  m_cs_thr      conformal global raw-score threshold, as in TRAQ / C-RAG [Score-thr]
  m_cn_thr      conformal threshold on per-query normalised scores (Intrator et al.) [Norm-thr]
  m_aps         adaptive prediction sets on the cumulative softmax mass [APS]
  m_dcrt        conformalised quantile regression of log K* on QPP features [CQR-QPP]
  m_cr_abs      split-conformal regression of log K* [CR-RLT]
  m_dcrt_p      conformal threshold on the monotone estimate of the stopping-depth pmf p(k|q) [DCRT]
  m_dcrt_pm     Mondrian calibration within predicted-difficulty groups [DCRT-M]
Risk control of the expected fraction of missed evidence: m_dcrt_p_crc [DCRT-CRC], m_fixed_crc, m_thr_crc.
Heuristics without a guarantee: m_fixed [Fixed-k], m_gap_k [Gap-k], m_rlt_uncal [RLT regressor].
"""
from __future__ import annotations

import math
import warnings

import lightgbm as lgb
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning)

N = 100


# ----------------------------------------------------------------------------- targets
def target_depth(rel_ranks, n_rel_pool, gamma):
    """K*(q): smallest k with pool-recall@k >= gamma ('hit' = first relevant). inf if unreachable."""
    out = np.full(len(rel_ranks), np.inf)
    for i, (rr, n) in enumerate(zip(rel_ranks, n_rel_pool)):
        if n == 0:
            continue
        rr = np.sort(np.asarray(rr))
        need = 1 if gamma == "hit" else max(1, math.ceil(float(gamma) * n - 1e-9))
        out[i] = rr[need - 1]
    return out


def recall_at(rel_ranks, n_rel_pool, k):
    """Pool-relative recall of the top-k set for each query."""
    return np.array([np.sum(np.asarray(rr) <= kk) / max(n, 1) for rr, n, kk in zip(rel_ranks, n_rel_pool, k)])


def recall_matrix(rel_ranks, n_rel_pool):
    """M[i, k] = pool recall of the top-k documents of query i, for k = 0..N (vectorised lookups)."""
    M = np.zeros((len(rel_ranks), N + 1))
    for i, rr in enumerate(rel_ranks):
        rr = np.asarray(rr, dtype=int)
        rr = rr[(rr >= 1) & (rr <= N)]
        M[i, rr] += 1
    M = np.cumsum(M, 1) / np.maximum(np.asarray(n_rel_pool, dtype=float), 1)[:, None]
    return M


def mean_recall(M, k):
    return M[np.arange(len(k)), np.clip(np.asarray(k, dtype=int), 0, N)].mean()


# ----------------------------------------------------------------------------- conformal core
def conformal_quantile(scores, alpha):
    """Upper conformal quantile: the ceil((n+1)(1-alpha))-th smallest score (inf if beyond n)."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    r = math.ceil((n + 1) * (1 - alpha))
    return np.inf if r > n else s[r - 1]


def depth_from_threshold(values, tau, increasing):
    """Cutoff = number of leading ranks satisfying the threshold.

    increasing=False: values non-increasing in rank (scores); keep ranks with value >= tau.
    increasing=True:  values non-decreasing in rank (cumulative mass); k = first rank with value >= tau.
    """
    if increasing:
        k = (values < tau).sum(1) + 1
        return np.minimum(k, values.shape[1])
    return (values >= tau).sum(1)


def norm_scores(S, kind, T=1.0):
    S = S.astype(np.float64)
    if kind == "minmax":
        return (S - S[:, -1:]) / (S[:, :1] - S[:, -1:] + 1e-12)
    if kind == "z":
        return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)
    if kind == "softmax":
        Z = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)
        P = np.exp((Z - Z.max(1, keepdims=True)) / T)
        return P / P.sum(1, keepdims=True)
    if kind == "ratio":
        return S / (np.abs(S[:, :1]) + 1e-12)
    raise ValueError(kind)


def take_at(S, K):
    """S[i, K_i - 1] for finite K."""
    return S[np.arange(len(K)), K.astype(int) - 1]


# ----------------------------------------------------------------------------- regressors
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  n_jobs=1, verbose=-1)


def fit_quantile(X, y, q, seed=0, params=None):
    p = dict(LGB_PARAMS, **(params or {}))
    m = lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=seed, **p)
    m.fit(X, y)
    return m


def fit_point(X, y, seed=0):
    m = lgb.LGBMRegressor(objective="regression", random_state=seed, **LGB_PARAMS)
    m.fit(X, y)
    return m


def clip_k(k):
    return np.clip(np.ceil(k - 1e-9), 1, N).astype(int)


# ----------------------------------------------------------------------------- methods
class Split:
    """Container for one train / calibration / test split of a (dataset, retriever)."""

    def __init__(self, X, S, K, tr, ca, te, groups=None):
        self.X, self.S, self.K = X, S, K
        self.tr, self.ca, self.te = tr, ca, te
        self.groups = groups


def m_fixed(sp, alpha, k):
    return np.full(len(sp.te), k)


def m_cf_k(sp, alpha):
    q = conformal_quantile(sp.K[sp.ca], alpha)
    return np.full(len(sp.te), N if not np.isfinite(q) else int(q))


def m_cs_thr(sp, alpha):
    E = -take_at(sp.S[sp.ca], sp.K[sp.ca])
    tau = -conformal_quantile(E, alpha)
    return depth_from_threshold(sp.S[sp.te], tau, increasing=False)


def _best_on_train(sp, alpha, candidates, build):
    """Pick a normalisation by smallest mean set size at the conformal level, using a 50/50 split of
    the TRAINING queries only (calibration/test untouched, so validity is preserved)."""
    rng = np.random.default_rng(0)
    tr = rng.permutation(sp.tr)
    a, b = tr[: len(tr) // 2], tr[len(tr) // 2:]
    best, best_size = None, np.inf
    for c in candidates:
        E, depth = build(c)
        tau = conformal_quantile(E(a), alpha)
        size = depth(b, tau).mean()
        if size < best_size:
            best, best_size = c, size
    return best


def m_cn_thr(sp, alpha):
    cands = ["minmax", "z", "ratio"]

    def build(kind):
        V = norm_scores(sp.S, kind)
        return (lambda idx: -take_at(V[idx], sp.K[idx])), (lambda idx, tau: depth_from_threshold(V[idx], -tau, False))

    kind = _best_on_train(sp, alpha, cands, build)
    V = norm_scores(sp.S, kind)
    tau = -conformal_quantile(-take_at(V[sp.ca], sp.K[sp.ca]), alpha)
    return depth_from_threshold(V[sp.te], tau, increasing=False)


def m_aps(sp, alpha):
    cands = [0.25, 0.5, 1.0, 2.0, 4.0]

    def build(T):
        C = np.cumsum(norm_scores(sp.S, "softmax", T), 1)
        return (lambda idx: take_at(C[idx], sp.K[idx])), (lambda idx, tau: depth_from_threshold(C[idx], tau, True))

    T = _best_on_train(sp, alpha, cands, build)
    C = np.cumsum(norm_scores(sp.S, "softmax", T), 1)
    tau = conformal_quantile(take_at(C[sp.ca], sp.K[sp.ca]), alpha)
    if not np.isfinite(tau):
        return np.full(len(sp.te), N)
    return depth_from_threshold(C[sp.te], tau, increasing=True)


def m_gap_k(sp, alpha):
    """Adaptive-k heuristic: cut at the largest score gap within the top-50."""
    S = sp.S[sp.te, :50]
    return (S[:, :-1] - S[:, 1:]).argmax(1) + 1


def _logk(sp, idx):
    return np.log(sp.K[idx])


def m_cr_abs(sp, alpha, seed=0, cols=None):
    """CR-RLT: split-conformal regression of log K* (point regressor plus a calibrated residual quantile)."""
    X = sp.X if cols is None else sp.X[:, cols]
    m = fit_point(X[sp.tr], _logk(sp, sp.tr), seed)
    E = _logk(sp, sp.ca) - m.predict(X[sp.ca])
    q = conformal_quantile(E, alpha)
    return np.full(len(sp.te), N) if not np.isfinite(q) else clip_k(np.exp(m.predict(X[sp.te]) + q))


def m_rlt_uncal(sp, alpha, seed=0, cols=None):
    """Learned RLT regressor without calibration: the point prediction of CR-RLT (squared loss on log K*)."""
    X = sp.X if cols is None else sp.X[:, cols]
    m = fit_point(X[sp.tr], _logk(sp, sp.tr), seed)
    return clip_k(np.exp(m.predict(X[sp.te])))


def m_dcrt(sp, alpha, seed=0, model=None, return_model=False, cols=None):
    """CQR-QPP: conformalised quantile regression of log K* on the QPP features and the score profile."""
    X = sp.X if cols is None else sp.X[:, cols]
    if model is None:
        model = fit_quantile(X[sp.tr], _logk(sp, sp.tr), 1 - alpha, seed)
    E = _logk(sp, sp.ca) - model.predict(X[sp.ca])
    q = conformal_quantile(E, alpha)
    k = np.full(len(sp.te), N) if not np.isfinite(q) else clip_k(np.exp(model.predict(X[sp.te]) + q))
    return (k, model) if return_model else k


# ----------------------------------------------------------------------------- rank-level features
def rank_features(S):
    """Rank-level features [n, N, r]: position and the score at that position relative to its list."""
    S = S.astype(np.float64)
    n, m = S.shape
    mu, sd = S.mean(1, keepdims=True), S.std(1, keepdims=True) + 1e-9
    k = np.broadcast_to(np.arange(1, m + 1, dtype=np.float64), (n, m))
    z = (S - mu) / sd
    prev = np.concatenate([S[:, :1], S[:, :-1]], 1)
    nxt = np.concatenate([S[:, 1:], S[:, -1:]], 1)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    F = np.stack([k, np.log(k), z, (S[:, :1] - S) / sd, S / (np.abs(S[:, :1]) + 1e-9),
                  (S - S[:, -1:]) / (S[:, :1] - S[:, -1:] + 1e-9), (prev - S) / sd, (S - nxt) / sd,
                  np.cumsum(p, 1), p, S], axis=2)
    return F


# ----------------------------------------------------------------------------- DCRT: learned per-rank
# evidence probabilities, monotone-envelope conformity, (Mondrian) conformal calibration
REL_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=1, verbose=-1)


def envelope(P):
    """Right-to-left running max: env[:, k] = max_{j >= k} P[:, j] (non-increasing in k)."""
    return np.maximum.accumulate(P[:, ::-1], axis=1)[:, ::-1]


def prefix_from_envelope(Env, c, min1=True):
    k = (Env >= c).sum(1)
    return np.maximum(k, 1) if min1 else k


# rank features that move monotonically with the rank k, and the sign that makes p(k|q) non-increasing in k
MONO_RANK = [(0, -1), (1, -1), (2, +1), (3, -1), (4, +1), (5, +1), (8, -1), (9, +1), (10, +1)]


class RelModel:
    """Per-rank evidence probability from query-level QPP features and rank-level score features.

    target='stop': p(k|q) = P(K* = k | q), the stopping-depth pmf (the oracle-optimal conformity score).
    target='rel' : P(document at rank k is relevant | q).
    target='share': m(k|q) = E[r_k / R | q], the expected share of the query's evidence at rank k (the oracle
                    conformity function for the expected-recall risk); soft labels r_k/R, cross-entropy loss.
    mono=True     : shape-constrained boosting (monotone in the rank features), so p(k|q) is non-increasing
                    in k by construction and the conformal sets are nested prefixes without an envelope.
    """

    def __init__(self, sp, rel_ranks, seed=0, R=None, params=None, cols=None, use_query=True, target="stop",
                 mono=True):
        R = rank_features(sp.S) if R is None else R
        self.target = target
        self.R = R[:, :, [j for j, _ in MONO_RANK]] if mono else R
        X = sp.X if cols is None else sp.X[:, cols]
        self.X = X if use_query else np.zeros((len(sp.K), 1))
        rows, y = [], []
        for i in sp.tr:
            rows.append(np.hstack([np.repeat(self.X[i][None], N, 0), self.R[i]]))
            lab = np.zeros(N)
            if target == "stop":
                lab[int(sp.K[i]) - 1] = 1
            elif target == "share":
                rk = np.asarray(rel_ranks[i], dtype=int)
                lab[rk - 1] = 1.0 / len(rk)
            else:
                lab[np.asarray(rel_ranks[i], dtype=int) - 1] = 1
            y.append(lab)
        p = dict(REL_PARAMS, **(params or {}))
        if mono:
            p["monotone_constraints"] = [0] * self.X.shape[1] + [s for _, s in MONO_RANK]
            p["monotone_constraints_method"] = "advanced"
        if target == "share":
            self.model = lgb.LGBMRegressor(objective="cross_entropy", random_state=seed, **p)
        else:
            self.model = lgb.LGBMClassifier(objective="binary", random_state=seed, **p)
        self.model.fit(np.vstack(rows), np.concatenate(y))
        self.sp = sp
        self.P_ca, self.P_te = self.predict(sp.ca), self.predict(sp.te)
        self._P_tr = None

    def predict(self, idx):
        n = len(idx)
        Z = np.concatenate([np.repeat(self.X[idx], N, 0), self.R[idx].reshape(n * N, -1)], 1)
        if self.target == "share":  # cross-entropy objective: predict() returns the sigmoid-transformed output
            return self.model.predict(Z).reshape(n, N)
        return self.model.predict_proba(Z)[:, 1].reshape(n, N)

    @property
    def P_tr(self):
        if self._P_tr is None:
            self._P_tr = self.predict(self.sp.tr)
        return self._P_tr


def m_dcrt_p(sp, alpha, rm):
    """DCRT: conformity V(q,k) = envelope of learned evidence probability; score -V(q, K*)."""
    Eca = -take_at(envelope(rm.P_ca), sp.K[sp.ca])
    tau = conformal_quantile(Eca, alpha)
    if not np.isfinite(tau):
        return np.full(len(sp.te), N)
    return prefix_from_envelope(envelope(rm.P_te), -tau)


def rel_difficulty(P, depth=10, target="stop"):
    """Predicted probability that the evidence lies beyond rank `depth` (higher = harder)."""
    if target == "stop":
        return 1 - np.clip(P[:, :depth].sum(1), 0, 1) + 1e-6 * (1 - P[:, 0])
    return np.prod(1 - P[:, :depth], 1)


def rel_groups(rm, n_bins=3):
    t = rm.target
    d_tr, d_ca, d_te = (rel_difficulty(P, 10, t) for P in (rm.P_tr, rm.P_ca, rm.P_te))
    cuts = np.quantile(d_tr, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(cuts, d_ca, side="right"), np.searchsorted(cuts, d_te, side="right")


def m_dcrt_pm(sp, alpha, rm, n_bins=3, groups=None):
    """DCRT-M: Mondrian calibration per predicted-difficulty group (group-conditional guarantee)."""
    g_ca, g_te = rel_groups(rm, n_bins) if groups is None else (groups[sp.ca], groups[sp.te])
    Eca = -take_at(envelope(rm.P_ca), sp.K[sp.ca])
    Ete = envelope(rm.P_te)
    k = np.full(len(sp.te), N)
    for b in np.unique(g_te):
        cal_b = g_ca == b
        tau = conformal_quantile(Eca[cal_b], alpha) if cal_b.any() else np.inf
        te_b = g_te == b
        if np.isfinite(tau):
            k[te_b] = prefix_from_envelope(Ete[te_b], -tau)
    return k


def m_dcrt_p_crc(sp, alpha, rm, rel_ranks, n_rel):
    """DCRT-CRC: k_c = prefix with envelope >= c; c chosen by conformal risk control for E[1 - recall] <= alpha."""
    M = recall_matrix([rel_ranks[i] for i in sp.ca], n_rel[sp.ca])
    Eca, Ete = envelope(rm.P_ca), envelope(rm.P_te)
    cs = np.unique(np.quantile(Eca, np.linspace(0, 1, 400)))[::-1]  # descending: small sets first
    c = crc_lambda(lambda c: 1 - mean_recall(M, prefix_from_envelope(Eca, c)), list(cs) + [-1.0], len(sp.ca), alpha)
    return prefix_from_envelope(Ete, c)


# ----------------------------------------------------------------------------- risk control
def crc_lambda(loss_fn, lambdas, n, alpha, B=1.0):
    """Conformal risk control: smallest lambda with (n R_hat + B)/(n+1) <= alpha (losses non-increasing)."""
    for lam in lambdas:
        if (n * loss_fn(lam) + B) / (n + 1) <= alpha:
            return lam
    return lambdas[-1]


def m_fixed_crc(sp, alpha, rel_ranks, n_rel):
    M = recall_matrix([rel_ranks[i] for i in sp.ca], n_rel[sp.ca])
    lam = crc_lambda(lambda k: 1 - M[:, k].mean(), list(range(1, N + 1)), len(sp.ca), alpha)
    return np.full(len(sp.te), lam)


def m_thr_crc(sp, alpha, rel_ranks, n_rel):
    M = recall_matrix([rel_ranks[i] for i in sp.ca], n_rel[sp.ca])
    taus = np.unique(sp.S[sp.tr][:, :N].ravel())[::-1]
    taus = taus[np.linspace(0, len(taus) - 1, min(400, len(taus))).astype(int)]
    lam = crc_lambda(lambda t: 1 - mean_recall(M, depth_from_threshold(sp.S[sp.ca], t, False)), list(taus),
                     len(sp.ca), alpha)
    return depth_from_threshold(sp.S[sp.te], lam, increasing=False)

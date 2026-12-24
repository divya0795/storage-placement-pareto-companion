"""Non-evolutionary baselines.

greedy(model, scheme): cost-based extent tiering in the spirit of Guerra et al. (FAST 2011)
under ONE fixed redundancy scheme with g = 1. Each class goes to the tier that minimizes
its own capacity-plus-IOPS cost (the drives it would need for its bytes and for its I/O
at rho_max, priced per drive-month), ignoring other classes; then the model's repair
moves the coldest classes out of any tier over its drive cap.

exhaustive(model): every one of 36^K placements, kept if feasible without repair, reduced
to the exact Pareto front. Practical for K <= 4 (1.7 million placements).
"""
import itertools
import numpy as np
from options import TIERS, SCHEMES, G_CHOICES

N_RED = 12


def red_index(scheme, g):
    i = 0
    for name, *_ in SCHEMES:
        for gg in G_CHOICES[name]:
            if name == scheme and gg == g:
                return i
            i += 1
    raise KeyError((scheme, g))


def greedy(model, scheme):
    r = red_index(scheme, 1)
    K = model.K
    best = np.zeros(K, int)
    for c in range(K):
        costs = []
        for t in range(3):
            o = t * N_RED + r
            raw = model.bytes[c] * model.o_ovh[o]
            dev_io = model.acc[c] * ((1 - model.w) + model.w * model.o_wios[o])
            n_cap = raw / (model.fill * model.D[t])
            n_io = dev_io * model.S[t, c] / (model.rho_max * model.q[t])
            costs.append(max(n_cap, n_io) * model.drive_month[t])
        best[c] = int(np.argmin(costs))
    O = (best * N_RED + r)[None, :]
    O = model.repair_options(O)
    F, CV, N = model.evaluate_options(O)
    return F[0], O[0], CV[0]


def extremes(model):
    """Seeds for the extremes-seeded control (+X): the four greedy placements and the 36
    uniform placements (every class on the same option), repaired, feasible ones only. These
    carry the per-objective corners a practitioner would try first, with none of the rule
    family's density ordering."""
    O = [greedy(model, s[0])[1] for s in SCHEMES]
    n_opt = model.o_ovh.shape[0]
    O += [np.full(model.K, o, int) for o in range(n_opt)]
    O = model.repair_options(np.array(O))
    F, CV, _ = model.evaluate_options(O)
    ok = CV <= 0
    F, O = F[ok], O[ok]
    F, idx = np.unique(F, axis=0, return_index=True)
    return F, O[idx]


try:
    from numba import njit
except ImportError:          # pragma: no cover - numba is in requirements.txt
    njit = None


def _nd_scan_py(F):
    keep = np.zeros(len(F), np.bool_)
    kept = []
    for i in range(len(F)):
        fi = F[i]
        if not any(np.all(F[j] <= fi) and np.any(F[j] < fi) for j in kept):
            keep[i] = True
            kept.append(i)
    return keep


if njit is not None:
    @njit(cache=True)
    def _nd_scan(F):
        """F sorted lexicographically: a row is non-dominated iff no earlier kept row
        dominates it (a dominating row precedes it in that order, and dominance is
        transitive, so checking kept rows suffices)."""
        n, d = F.shape
        keep = np.zeros(n, np.bool_)
        kept = np.empty(n, np.int64)
        nk = 0
        for i in range(n):
            dominated = False
            for jj in range(nk):
                j = kept[jj]
                le = True
                lt = False
                for c in range(d):
                    a = F[j, c]
                    b = F[i, c]
                    if a > b:
                        le = False
                        break
                    if a < b:
                        lt = True
                if le and lt:
                    dominated = True
                    break
            if not dominated:
                keep[i] = True
                kept[nk] = i
                nk += 1
        return keep
else:
    _nd_scan = _nd_scan_py


def nd_filter(F, block=20000):
    """Indices of the non-dominated rows of F (minimization), in lexicographic order of F."""
    F = np.ascontiguousarray(F, dtype=np.float64)
    order = np.lexsort(F.T[::-1])
    return order[np.where(_nd_scan(F[order]))[0]]


def nd_filter_dense(F, block=20000):
    """The former block-wise numpy implementation of nd_filter (kept as a reference)."""
    order = np.lexsort(F.T[::-1])
    F = F[order]
    keep = []
    front = np.empty((0, F.shape[1]))
    for s in range(0, len(F), block):
        B = F[s:s + block]
        # within-block non-dominance
        ok = np.ones(len(B), bool)
        for i in range(0, len(B), 2000):
            sub = B[i:i + 2000]
            dom = (np.all(B[None, :, :] <= sub[:, None, :], 2) & np.any(B[None, :, :] < sub[:, None, :], 2)).any(1)
            ok[i:i + 2000] &= ~dom
        if len(front):
            Bk = B[ok]
            dom = np.zeros(len(Bk), bool)
            for j in range(0, len(front), 2000):
                fr = front[j:j + 2000]
                dom |= (np.all(fr[None, :, :] <= Bk[:, None, :], 2) & np.any(fr[None, :, :] < Bk[:, None, :], 2)).any(1)
            idx_ok = np.where(ok)[0][~dom]
        else:
            idx_ok = np.where(ok)[0]
        front = np.vstack([front, B[idx_ok]])
        keep.extend((s + idx_ok).tolist())
    # earlier blocks cannot be dominated by later ones under lexicographic order
    return order[np.array(keep, int)]


def exhaustive(model, chunk=200000):
    K, n_opt = model.K, len(model.opts)
    total = n_opt ** K
    Fs, Os = [], []
    for s in range(0, total, chunk):
        idx = np.arange(s, min(total, s + chunk))
        O = np.stack([(idx // n_opt ** j) % n_opt for j in range(K)], 1)
        F, CV, _ = model.evaluate_options(O)
        ok = CV <= 0
        Fs.append(F[ok]); Os.append(O[ok])
    F = np.vstack(Fs); O = np.vstack(Os)
    F, u = np.unique(F, axis=0, return_index=True)
    O = O[u]
    keep = nd_filter(F)
    return F[keep], O[keep], int(total), int(len(F))


def rule_family(model, chunk=200000):
    """Pooling-aware constructive rules (the strong non-evolutionary baseline).

    Classes are ordered by request density (requests/s per TB). A rule picks one feasible
    redundancy choice per tier (scheme and g meeting the floor), puts the nf densest classes
    on flash, the nc least dense on the cold pool and the rest on HDD, and is priced with the
    pooled drive counts of the full model. Every combination of per-tier choices and every
    (nf, nc) split is evaluated; the feasible non-dominated set is returned as option
    matrices O (n, K) with objectives F. Greedy per-scheme tiering prices classes one at a
    time; these rules see the pooled tiers, so a class can ride on drives bought for others.
    """
    K = model.K
    order = np.argsort(-model.density)                     # densest first
    feas = {t: [o.idx % N_RED for o in model.opts if o.tier == TIERS[t] and model.feasible_option[o.idx]]
            for t in range(3)}
    splits = [(nf, nc) for nf in range(K + 1) for nc in range(K - nf + 1)]
    tier_of = np.empty((len(splits), K), int)
    for i, (nf, nc) in enumerate(splits):
        t = np.ones(K, int)
        t[order[:nf]] = 0
        if nc:
            t[order[K - nc:]] = 2
        tier_of[i] = t
    Fs, Os = [], []
    for rf in feas[0]:
        for rh in feas[1]:
            for rc in feas[2]:
                red = np.array([rf, rh, rc])
                O_all = tier_of * N_RED + red[tier_of]
                for s in range(0, len(O_all), chunk):
                    O = O_all[s:s + chunk]
                    F, CV, _ = model.evaluate_options(O)
                    ok = CV <= 0
                    if ok.any():
                        k = nd_filter(F[ok])
                        Fs.append(F[ok][k]); Os.append(O[ok][k])
    F = np.vstack(Fs); O = np.vstack(Os)
    F, u = np.unique(F, axis=0, return_index=True)
    O = O[u]
    k = nd_filter(F)
    return F[k], O[k]


def control_run_files(raw_dir, inst_name):
    """Run files of the search-budget controls (run_controls.sh) for one instance, if the
    environment variable REF_CONTROLS names their directory (results/raw_controls); else [].
    analyze.py and front_anatomy.py add these archives to the reference front, so the front is
    the union of every run the paper reports."""
    import glob, os
    d = os.environ.get('REF_CONTROLS', '')
    if not d:
        return []
    import re
    return sorted(f for kind in ('budget', 'extremes')
                  for f in glob.glob(os.path.join(d, f'{inst_name}-{kind}', '*.npz'))
                  if re.search(r'_[0-9]+\.npz$', f))      # run files only, not rules/greedy/bounds


class ChunkedIGDPlus:
    """IGD+ (Ishibuchi et al. 2015) against reference set Z, equal to pymoo's IGDPlus(Z)(A) but
    computed in blocks of Z, so memory stays near `cells` floats however large Z and A are
    (pymoo materialises |Z| x |A| x M arrays: ~32 GB for the K = 96 fronts with the controls)."""

    def __init__(self, Z, cells=4_000_000):
        self.Z = np.asarray(Z, float)
        self.cells = cells

    def __call__(self, A):
        A = np.asarray(A, float)
        M = A.shape[1]
        b = max(1, self.cells // max(1, len(A) * M))
        total = 0.0
        for i in range(0, len(self.Z), b):
            D = A[None, :, :] - self.Z[i:i + b, None, :]
            np.maximum(D, 0.0, out=D)
            total += np.sqrt((D * D).sum(2)).min(1).sum()
        return total / len(self.Z)

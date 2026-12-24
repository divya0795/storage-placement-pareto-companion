"""Search algorithms over the categorical placement genome.

NSGA-II, SPEA2 and MOEA/D come from pymoo 0.6 and share one set of operators: uniform
crossover, random-reset mutation (rate 1/L per gene) and the model's Lamarckian repair.
MOPSO is implemented here, after OMOPSO (Sierra and Coello 2005): continuous positions in
[0,1)^L decoded to categories, a crowding-truncated external archive, leaders drawn by
binary tournament on crowding distance, and uniform turbulence on a third of the swarm.
The weighted-sum GA runs pymoo's single-objective GA once per Das-Dennis weight vector,
splitting the same evaluation budget across the vectors.

Every algorithm runs on a Recorder that keeps the non-dominated set of every feasible
placement it evaluates (an external archive), so each run reports all it found, not only its
final population. A name ending in '+S' (NSGA-II+S, SPEA2+S, MOEA/D+S) seeds half the initial
population with members of the rule-family front (baselines.rule_family), always including the
members that minimise each objective; the rest of the population is random.
"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'))

from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.mutation import Mutation
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.spea2 import SPEA2
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.optimize import minimize
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.termination import get_termination


class PlacementProblem(Problem):
    def __init__(self, model, constrained=True, lo=None, hi=None):
        self.model, self.constrained = model, constrained
        self.lo = None if lo is None else np.asarray(lo, float)
        self.span = None if hi is None else np.maximum(np.asarray(hi, float) - self.lo, 1e-12)
        K = model.K
        super().__init__(n_var=2 * K, n_obj=4, n_ieq_constr=1 if constrained else 0, xl=0,
                         xu=np.array([2] * K + [11] * K), vtype=int)

    def _evaluate(self, X, out, *args, **kwargs):
        F, CV, _ = self.model.evaluate(np.rint(X).astype(int))
        if self.lo is not None:
            F = (F - self.lo) / self.span      # MOEA/D decomposes normalized objectives
        if self.constrained:
            out['F'] = F
            out['G'] = CV[:, None]
        else:
            # pymoo's MOEA/D takes no constraints; after repair CV is 0 (cold is uncapped),
            # so this penalty is a safety net that never fires in our instances
            out['F'] = F + 1e9 * CV[:, None]


class WeightedProblem(Problem):
    def __init__(self, model, w, lo, hi):
        self.model, self.w, self.lo, self.span = model, w, lo, np.maximum(hi - lo, 1e-12)
        K = model.K
        super().__init__(n_var=2 * K, n_obj=1, n_ieq_constr=1, xl=0,
                         xu=np.array([2] * K + [11] * K), vtype=int)

    def _evaluate(self, X, out, *args, **kwargs):
        F, CV, _ = self.model.evaluate(np.rint(X).astype(int))
        out['F'] = (((F - self.lo) / self.span) * self.w).sum(1)
        out['G'] = CV[:, None]
        out['F4'] = F


class Recorder:
    """Wraps a Model; keeps the non-dominated set of every feasible placement evaluated."""

    def __init__(self, model):
        self._m = model
        self.AF = np.empty((0, 4))
        self.AX = np.empty((0, 2 * model.K), int)
        self.n = 0

    def __getattr__(self, k):
        if k.startswith('__') or k == '_m':
            raise AttributeError(k)
        return getattr(self._m, k)

    def evaluate(self, X):
        X = np.rint(np.asarray(X)).astype(int)
        F, CV, N = self._m.evaluate(X)
        self.n += len(X)
        ok = CV <= 0
        if ok.any():
            self.AF, self.AX = archive_update(self.AF, self.AX, F[ok], X[ok])
        return F, CV, N


def archive_update(AF, AX, BF, BX):
    """Non-dominated set of the archive (AF, AX) plus new points (BF, BX), exactly as
    nd_feasible(vstack) would return it (rows sorted by F, ties kept from the archive), but
    comparing only new points with the archive and with each other."""
    BF, i = np.unique(BF, axis=0, return_index=True)
    BX = BX[i]
    if len(AF):
        le = np.all(AF[None, :, :] <= BF[:, None, :], 2)          # (b, a): a <= b everywhere
        lt = np.any(AF[None, :, :] < BF[:, None, :], 2)
        hit = (le & lt).any(1) | (le & ~lt).any(1)               # dominated by, or equal to, an archive row
        BF, BX = BF[~hit], BX[~hit]
    if len(BF) > 1:
        le = np.all(BF[None, :, :] <= BF[:, None, :], 2)
        lt = np.any(BF[None, :, :] < BF[:, None, :], 2)
        keep = ~(le & lt).any(1)
        BF, BX = BF[keep], BX[keep]
    if len(BF) == 0:
        return AF, AX
    if len(AF):
        dom = (np.all(BF[None, :, :] <= AF[:, None, :], 2) & np.any(BF[None, :, :] < AF[:, None, :], 2)).any(1)
        AF, AX = AF[~dom], AX[~dom]
    F = np.vstack([AF, BF]); X = np.vstack([AX, BX])
    o = np.lexsort(F.T[::-1])
    return F[o], X[o]


class SeededSampling(Sampling):
    """Half the initial population from seed genomes (objective minimisers first), half random."""

    def __init__(self, S, SF):
        super().__init__()
        self.S, self.SF = np.asarray(S, int), np.asarray(SF, float)

    def _do(self, problem, n_samples, **kwargs):
        rng = kwargs.get('random_state') or np.random.default_rng()
        n_seed = min(len(self.S), n_samples // 2)
        must = list(dict.fromkeys(int(np.argmin(self.SF[:, j])) for j in range(self.SF.shape[1])))
        rest = [i for i in range(len(self.S)) if i not in must]
        extra = rng.choice(rest, max(0, n_seed - len(must)), replace=False) if rest else []
        idx = (must + list(extra))[:n_seed]
        R = rng.integers(0, problem.xu + 1, size=(n_samples - len(idx), problem.n_var))
        return np.vstack([self.S[idx], R])


class CatSampling(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        rng = kwargs.get('random_state') or np.random.default_rng()
        X = rng.integers(0, problem.xu + 1, size=(n_samples, problem.n_var))
        return X


class ResetMutation(Mutation):
    def _do(self, problem, X, **kwargs):
        rng = kwargs.get('random_state') or np.random.default_rng()
        X = np.rint(X).astype(int)
        mask = rng.random(X.shape) < 1.0 / problem.n_var
        R = rng.integers(0, problem.xu + 1, size=X.shape)
        X[mask] = R[mask]
        return X


class ModelRepair(Repair):
    def _do(self, problem, X, **kwargs):
        return problem.model.repair(np.rint(X).astype(int))


def _ops():
    return dict(sampling=CatSampling(), crossover=UniformCrossover(prob=0.9),
                mutation=ResetMutation(), repair=ModelRepair(), eliminate_duplicates=True)


def nd_feasible(F, CV, X):
    ok = CV <= 0
    F, X = F[ok], X[ok]
    if len(F) == 0:
        return F, X
    F_u, idx = np.unique(F, axis=0, return_index=True)
    X_u = X[idx]
    front = NonDominatedSorting().do(F_u, only_non_dominated_front=True)
    return F_u[front], X_u[front]


def run_pymoo(name, model, seed, n_eval, pop=100, lo=None, hi=None, sampling=None):
    if name == 'MOEA/D':
        prob = PlacementProblem(model, constrained=False, lo=lo, hi=hi)
    else:
        prob = PlacementProblem(model)
    ops = _ops()
    if sampling is not None:
        ops['sampling'] = sampling
    if name == 'NSGA-II':
        alg = NSGA2(pop_size=pop, **ops)
    elif name == 'SPEA2':
        alg = SPEA2(pop_size=pop, **ops)
    elif name == 'MOEA/D':
        ref = get_reference_directions('das-dennis', 4, n_partitions=6)   # 84 directions
        o = ops; o.pop('eliminate_duplicates')
        alg = MOEAD(ref, n_neighbors=15, prob_neighbor_mating=0.9,
                    decomposition=Tchebicheff(), **o)
    else:
        raise ValueError(name)
    res = minimize(prob, alg, get_termination('n_eval', n_eval), seed=seed, verbose=False)
    X = np.rint(res.pop.get('X')).astype(int)
    F, CV, _ = getattr(model, '_m', model).evaluate(X)       # re-scoring, not a search evaluation
    return nd_feasible(F, CV, X)


# ---------------- MOPSO ----------------
def _crowding(F):
    n, M = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    d = np.zeros(n)
    for j in range(M):
        o = np.argsort(F[:, j])
        span = F[o[-1], j] - F[o[0], j]
        d[o[0]] = d[o[-1]] = np.inf
        if span > 0:
            d[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / span
    return d


def _dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def run_mopso(model, seed, n_eval, swarm=100, archive_cap=100):
    rng = np.random.default_rng(seed)
    K = model.K
    card = np.array([3] * K + [12] * K)
    L = 2 * K

    def decode(Xc):
        return np.minimum((Xc * card).astype(int), card - 1)

    def evaluate(Xc):
        Xi = model.repair(decode(Xc))
        Xc_rep = (Xi + rng.random(Xi.shape)) / card     # Lamarckian: move into the repaired bin
        F, CV, _ = model.evaluate(Xi)
        return Xc_rep, Xi, F, CV

    x = rng.random((swarm, L))
    v = np.zeros((swarm, L))
    x, xi, F, CV = evaluate(x)
    n = swarm
    pbx, pbF, pbCV = x.copy(), F.copy(), CV.copy()
    AF, AX = nd_feasible(F, CV, xi)
    while n < n_eval:
        # leaders: binary tournament on archive crowding distance
        cd = _crowding(AF) if len(AF) else None
        lead = np.empty((swarm, L))
        for i in range(swarm):
            if len(AF) == 0:
                lead[i] = pbx[i]
                continue
            a, b = rng.integers(0, len(AF), 2)
            j = a if cd[a] >= cd[b] else b
            lead[i] = (AX[j] + 0.5) / card
        w = rng.uniform(0.1, 0.5, (swarm, 1))
        c1 = rng.uniform(1.5, 2.0, (swarm, 1)); c2 = rng.uniform(1.5, 2.0, (swarm, 1))
        v = w * v + c1 * rng.random((swarm, L)) * (pbx - x) + c2 * rng.random((swarm, L)) * (lead - x)
        v = np.clip(v, -0.5, 0.5)
        x = x + v
        # reflect at the bounds
        lo, hi = x < 0, x >= 1
        x[lo] = -x[lo]; v[lo] = -v[lo]
        x[hi] = 2 - x[hi] - 1e-9; v[hi] = -v[hi]
        x = np.clip(x, 0, 1 - 1e-9)
        # turbulence on the first third
        third = swarm // 3
        tm = rng.random((third, L)) < 1.0 / L
        x[:third][tm] = rng.random(tm.sum())
        x, xi, F, CV = evaluate(x)
        n += swarm
        # personal bests
        for i in range(swarm):
            better = (CV[i] < pbCV[i]) or (CV[i] == pbCV[i] and _dominates(F[i], pbF[i]))
            incomparable = CV[i] == pbCV[i] and not _dominates(pbF[i], F[i])
            if better or (incomparable and rng.random() < 0.5):
                pbx[i], pbF[i], pbCV[i] = x[i], F[i], CV[i]
        # archive update with crowding truncation
        AF, AX = nd_feasible(np.vstack([AF, F]) if len(AF) else F,
                             np.concatenate([np.zeros(len(AF)), CV]) if len(AF) else CV,
                             np.vstack([AX, xi]) if len(AF) else xi)
        while len(AF) > archive_cap:
            cd = _crowding(AF)
            k = np.argmin(cd)
            AF = np.delete(AF, k, 0); AX = np.delete(AX, k, 0)
    return AF, AX


# ---------------- weighted-sum GA ----------------
def run_wsga(model, seed, n_eval, lo, hi, n_partitions=3, pop=40):
    W = get_reference_directions('das-dennis', 4, n_partitions=n_partitions)   # 20 vectors
    per = max(pop * 2, n_eval // len(W))
    Fs, Xs = [], []
    for j, w in enumerate(W):
        prob = WeightedProblem(model, w, lo, hi)
        alg = GA(pop_size=pop, **_ops())
        res = minimize(prob, alg, get_termination('n_eval', per), seed=seed * 1000 + j, verbose=False)
        if res.X is None:
            continue
        X = np.rint(np.atleast_2d(res.X)).astype(int)
        F, CV, _ = getattr(model, '_m', model).evaluate(X)
        Fs.append(F); Xs.append(X)
    F = np.vstack(Fs); X = np.vstack(Xs)
    _, CV, _ = getattr(model, '_m', model).evaluate(X)
    return nd_feasible(F, CV, X)


# ---------------- archive local search (control) ----------------
def run_ls(model, seed, n_eval, sampling, batch=100):
    """Mutation-only archive search, in the spirit of SEMO (Laumanns et al. 2004): start
    from the same seeded population as the +S variants, then repeatedly pick parents
    uniformly from the archive of non-dominated feasible placements, reset one or two genes
    of each at random, repair and evaluate. No crossover and no population-level selection:
    the archive (kept by the Recorder) is the only memory. A control for what the MOEAs'
    variation and selection add on top of the rules."""
    rng = np.random.default_rng(seed)
    prob = PlacementProblem(model)
    X = sampling._do(prob, batch, random_state=rng)
    X = model.repair(np.rint(X).astype(int))
    model.evaluate(X)
    hi = np.asarray(prob.xu, int)
    while model.n < n_eval:
        A = model.AX if len(model.AX) else X
        P = A[rng.integers(0, len(A), size=min(batch, n_eval - model.n))].copy()
        k = rng.integers(1, 3, size=len(P))                   # one or two genes
        for i in range(len(P)):
            j = rng.choice(P.shape[1], size=k[i], replace=False)
            P[i, j] = rng.integers(0, hi[j] + 1)
        model.evaluate(model.repair(P))
    return model.AF, model.AX


ALGOS = ['NSGA-II', 'MOEA/D', 'SPEA2', 'MOPSO', 'WS-GA']
SEEDED = ['NSGA-II+S', 'SPEA2+S', 'MOEA/D+S', 'LS+S']


def run(name, model, seed, n_eval, lo=None, hi=None, seeds=None):
    """Run one algorithm. Returns dict with the archive (F, X), the final population's
    non-dominated feasible set (F_pop, X_pop), the evaluations used and seconds."""
    rec = Recorder(model)
    t = time.perf_counter()
    seeded = name.endswith('+S') or name.endswith('+X')     # +X: extremes-seeded control
    base = name[:-2] if seeded else name
    sampling = None
    if seeded:
        SF, SX = seeds
        sampling = SeededSampling(SX, SF)
    if base in ('NSGA-II', 'SPEA2', 'MOEA/D'):
        Fp, Xp = run_pymoo(base, rec, seed, n_eval, lo=lo, hi=hi, sampling=sampling)
    elif base == 'MOPSO':
        Fp, Xp = run_mopso(rec, seed, n_eval)
    elif base == 'WS-GA':
        Fp, Xp = run_wsga(rec, seed, n_eval, lo, hi)
    elif base == 'LS':
        Fp, Xp = run_ls(rec, seed, n_eval, sampling)
    else:
        raise ValueError(name)
    secs = time.perf_counter() - t
    return dict(F=rec.AF, X=rec.AX, F_pop=Fp, X_pop=Xp, n_evals=rec.n, seconds=secs)

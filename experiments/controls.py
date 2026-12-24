"""Score the search-budget controls (run_controls.sh) against the reference fronts.

For each instance and control algorithm: median HV as a percentage of the reference front's
HV, median IGD+, the share of the run's archive that the union of the main runs
(reference_front_main.npy when analyze.py ran with REF_CONTROLS, else the reference front)
does not dominate (new points the main runs missed), and Holm-corrected two-sided Mann-Whitney tests with the
Vargha-Delaney A12 against SPEA2+S (from runs.csv) and a comparison with the rule family.
Normalization, reference point and indicators are those of analyze.py.

Usage: python controls.py <results/raw> <results/raw_controls> <results/summary>
"""
import glob, os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from pymoo.indicators.hv import HV

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import a12, holm  # noqa: E402
from baselines import ChunkedIGDPlus as IGDPlus  # noqa: E402

INSTANCES = ['alibaba-K24', 'tencent-K24', 'alibaba-K96', 'tencent-K96']
CONTROLS = [('budget', 'NSGA-II'), ('budget', 'SPEA2'), ('budget', 'MOEA/D'),
            ('extremes', 'NSGA-II+X'), ('extremes', 'SPEA2+X')]


def dominated_by(ref, F):
    out = np.zeros(len(F), bool)
    for i in range(0, len(F), 500):
        B = F[i:i + 500]
        out[i:i + 500] = (np.all(ref[None] <= B[:, None], 2) & np.any(ref[None] < B[:, None], 2)).any(1)
    return out


if __name__ == '__main__':
    raw, rawc, out = sys.argv[1:4]
    runs = pd.read_csv(os.path.join(out, 'runs.csv'))
    meta = {m['instance']: m for m in json.load(open(os.path.join(out, 'instances_meta.json')))}
    rows, srows = [], []
    for inst in INSTANCES:
        ref = np.load(os.path.join(raw, inst, 'reference_front.npy'))
        pm = os.path.join(raw, inst, 'reference_front_main.npy')
        ref_main = np.load(pm) if os.path.exists(pm) else ref
        ideal, nadir = ref.min(0), ref.max(0)
        span = np.where(nadir > ideal, nadir - ideal, 1.0)
        norm = lambda F: (F - ideal) / span
        hv = HV(ref_point=np.full(4, 1.1)); igd = IGDPlus(norm(ref))
        hv_ref = float(hv(norm(ref)))
        for kind, algo in CONTROLS:
            d = os.path.join(rawc, f'{inst}-{kind}')
            for s, f in enumerate(sorted(glob.glob(os.path.join(d, f"{algo.replace('/', '')}_*.npz"))), 1):
                r = np.load(f); F = r['F']
                rows.append(dict(instance=inst, control=kind, algo=algo, seed=s,
                                 n_evals=int(r['n_evals']), seconds=float(r['seconds']), n_front=len(F),
                                 hv=float(hv(norm(F))) if len(F) else 0.0,
                                 igdp=float(igd(norm(F))) if len(F) else np.nan,
                                 new_share=float((~dominated_by(ref_main, F)).mean()) if len(F) else 0.0,
                                 gap_cost=float((F[:, 0].min() - ideal[0]) / span[0]) if len(F) else np.nan,
                                 gap_loss=float((F[:, 2].min() - ideal[2]) / span[2]) if len(F) else np.nan))
        df = pd.DataFrame([r for r in rows if r['instance'] == inst])
        if df.empty:
            print(inst, 'no control runs, skipped', flush=True)
            continue
        base = runs[(runs.instance == inst) & (runs.algo == 'SPEA2+S')]
        names = [a for _, a in CONTROLS if a in set(df.algo)]
        ps = [mannwhitneyu(base.hv, df[df.algo == a].hv, alternative='two-sided').pvalue for a in names]
        adj = holm(ps)
        for i, a in enumerate(names):
            x = df[df.algo == a]
            srows.append(dict(instance=inst, control=x.control.iloc[0], algo=a,
                              evals=int(x.n_evals.median()), seconds_median=x.seconds.median(),
                              hv_pct_median=100 * x.hv.median() / hv_ref,
                              hv_pct_q1=100 * x.hv.quantile(.25) / hv_ref, hv_pct_q3=100 * x.hv.quantile(.75) / hv_ref,
                              igdp_median=x.igdp.median(), new_share_median=x.new_share.median(),
                              gap_cost_median=x.gap_cost.median(), gap_loss_median=x.gap_loss.median(),
                              rules_hv_pct=100 * meta[inst]['rules_hv'] / hv_ref,
                              spea2s_hv_pct_median=100 * base.hv.median() / hv_ref,
                              p_holm_vs_spea2s=adj[i], a12_spea2s_vs=a12(base.hv, x.hv),
                              beats_rules_share=float((100 * x.hv / hv_ref > 100 * meta[inst]['rules_hv'] / hv_ref).mean())))
    pd.DataFrame(rows).to_csv(os.path.join(out, 'controls_runs.csv'), index=False)
    S = pd.DataFrame(srows)
    S.to_csv(os.path.join(out, 'controls.csv'), index=False)
    pd.set_option('display.width', 220)
    print(S.round(4).to_string())

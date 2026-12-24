"""Why MOPSO and WS-GA moved at K = 96 between the two model versions (review R2.9).

The burst-repair fix (racks emptied by a burst are rebuilt at mu_R instead of mu) moved HDD 3-rep
at g = 2 from 5.29e-8 to 1.18e-7 annual loss, over the 1e-7 floor. The algorithm code and the run
seeds did not change. This script separates the two effects that changed the K = 96 HV shares:
the runs themselves and the reference front they are scored against. It re-evaluates each
version's run archives under the other version's model, scores every set against both versions'
reference fronts and normalisation bounds, and counts how often the fronts use HDD 3-rep g = 2.

The pre-fix version is commit e4e9ee18 of the paper repository. Extract its model, K = 96 runs and
instance metadata into a directory laid out like this companion, e.g. from the repository root:

  P=Idea_4002_Evolutionary_Storage_Tier_Placement/companion
  mkdir -p /tmp/old && git archive e4e9ee18 $P/model $P/results/raw/alibaba-K96 \
      $P/results/raw/tencent-K96 $P/results/summary/instances_meta.json \
      | tar -x --strip-components=2 -C /tmp/old

Usage: python version_shift.py <old companion dir> <results/raw> <results/summary>
Output: <results/summary>/version_shift.csv (HV shares, % of each version's reference HV) and
        <results/summary>/version_shift_usage.csv (use of HDD 3-rep g = 2 on the fronts).
Under a minute on one core.
"""
import glob, json, os, subprocess, sys, tempfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
INSTANCES = ['alibaba-K96', 'tencent-K96']
ALGOS = ['MOPSO', 'WS-GA', 'NSGA-II']


def reeval(model_dir, run_dir, inst_path, out):
    """Child process: evaluate every run archive under the model in model_dir."""
    sys.path.insert(0, model_dir)
    from options import load_params
    from evaluate import Model
    with open(inst_path) as f:
        M = Model(json.load(f), load_params(os.path.join(model_dir, 'params.json')))
    res = {}
    for a in ALGOS:
        for f in sorted(glob.glob(os.path.join(run_dir, f'{a}_*.npz'))):
            X = np.load(f)['X']
            F0, CV0, _ = M.evaluate(X)                 # as stored
            F1, CV1, _ = M.evaluate(M.repair(X))       # after this model's repair
            k = os.path.basename(f)[:-4]
            res[k + '|raw'] = F0[CV0 <= 0]
            res[k + '|rep'] = F1[CV1 <= 0]
    np.savez(out, **res)


def option_index(model_dir, tier, scheme, g):
    sys.path.insert(0, model_dir)
    import options
    o = [o for o in options.build_options(options.load_params(os.path.join(model_dir, 'params.json')))
         if o.tier == tier and o.scheme == scheme and o.g == g]
    sys.path.pop(0)
    return o[0].idx


if __name__ == '__main__':
    if sys.argv[1] == '--reeval':
        reeval(*sys.argv[2:6])
        sys.exit(0)
    old, raw, out = sys.argv[1:4]
    new_model = os.path.join(HERE, '..', 'model')
    old_model = os.path.join(old, 'model')
    inst_dir = os.path.join(HERE, '..', 'data', 'instances')
    from pymoo.indicators.hv import HV
    hv = HV(ref_point=np.full(4, 1.1))
    meta = {'old': {m['instance']: m for m in json.load(open(os.path.join(old, 'results', 'summary', 'instances_meta.json')))},
            'new': {m['instance']: m for m in json.load(open(os.path.join(out, 'instances_meta.json')))}}
    o13 = option_index(old_model, 'hdd', '3-rep', 2)
    rows, urows = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for inst in INSTANCES:
            d = {'old': os.path.join(old, 'results', 'raw', inst), 'new': os.path.join(raw, inst)}
            ip = os.path.join(inst_dir, inst + '.json')
            z = {}
            for runs, model in (('old', new_model), ('new', old_model)):
                f = os.path.join(tmp, f'{inst}-{runs}.npz')
                subprocess.run([sys.executable, __file__, '--reeval', model, d[runs], ip, f], check=True)
                z[runs] = np.load(f)

            def pct(Fs, which):
                m = meta[which][inst]
                lo = np.array(m['ideal']); sp = np.array(m['nadir']) - lo
                return 100 * float(np.median([hv((F - lo) / sp) for F in Fs])) / m['hv_ref']

            for a in ALGOS:
                stored = {v: [np.load(f)['F'] for f in sorted(glob.glob(os.path.join(d[v], f'{a}_*.npz')))]
                          for v in d}
                keys = {v: sorted(k for k in z[v].files if k.startswith(a + '_') and k.endswith('|rep'))
                        for v in z}
                sets = {('old', 'old'): stored['old'], ('new', 'new'): stored['new'],
                        ('old', 'new, repaired'): [z['old'][k] for k in keys['old']],
                        ('new', 'old'): [z['new'][k.replace('|rep', '|raw')] for k in keys['new']]}
                for (runs, model), Fs in sets.items():
                    rows.append(dict(instance=inst, algo=a, runs=runs, model=model, n_runs=len(Fs),
                                     hv_pct_old_ref=pct(Fs, 'old'), hv_pct_new_ref=pct(Fs, 'new'),
                                     front_median=float(np.median([len(F) for F in Fs]))))
                for v in d:
                    X = np.vstack([np.load(f)['X'] for f in sorted(glob.glob(os.path.join(d[v], f'{a}_*.npz')))])
                    K = X.shape[1] // 2
                    O = X[:, :K] * 12 + X[:, K:]
                    urows.append(dict(instance=inst, algo=a, runs=v, placements=len(O),
                                      placements_using_hdd_3rep_g2=int((O == o13).any(1).sum()),
                                      gene_share=float((O == o13).mean())))
    pd.DataFrame(rows).to_csv(os.path.join(out, 'version_shift.csv'), index=False)
    pd.DataFrame(urows).to_csv(os.path.join(out, 'version_shift_usage.csv'), index=False)
    pd.set_option('display.width', 200)
    print(pd.DataFrame(rows).round(1).to_string())
    print(pd.DataFrame(urows).to_string())

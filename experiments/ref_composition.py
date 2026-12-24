"""How much of each reference front the control runs supply (review R2.3; Protocol section).

analyze.py with REF_CONTROLS builds two fronts per K = 24 / 96 instance: reference_front.npy, the
non-dominated union of every main run, every control run (results/raw_controls), the greedy
placements and the rule family, and reference_front_main.npy, the same union without the
controls. Both are non-dominated sets of objective vectors taken from the same files, so the
comparison is exact set arithmetic on rows:

  control_only   members of the full front that are not on the main-run front;
  by source      share of those members found in each control group's archives or final
                 populations (a member found by several groups counts for each);
  main_dominated share of the main-run front that is not on the full front, i.e. dominated by
                 some control member.

Usage: python ref_composition.py <results/raw> <results/raw_controls> <results/summary>
Output: <results/summary>/ref_composition.csv. Seconds on one core.
"""
import glob, os, re, sys
import numpy as np
import pandas as pd

INSTANCES = ['alibaba-K24', 'tencent-K24', 'alibaba-K96', 'tencent-K96']
GROUPS = {'MOEA/D matched': ('budget', 'MOEAD'), 'NSGA-II matched': ('budget', 'NSGA-II'),
          'SPEA2 matched': ('budget', 'SPEA2'), '+X': ('extremes', None)}


def rows(a):
    return {r.tobytes() for r in np.ascontiguousarray(a, dtype=np.float64)}


def group_rows(ctrl, inst, kind, algo):
    out = set()
    for f in glob.glob(os.path.join(ctrl, f'{inst}-{kind}', '*.npz')):
        b = os.path.basename(f)
        if not re.search(r'_[0-9]+\.npz$', b) or (algo and not b.startswith(algo + '_')):
            continue
        z = np.load(f)
        for k in ('F', 'F_pop'):
            if k in z.files and len(z[k]):
                out |= rows(z[k])
    return out


if __name__ == '__main__':
    raw, ctrl, out = sys.argv[1:4]
    res = []
    for inst in INSTANCES:
        full = rows(np.load(os.path.join(raw, inst, 'reference_front.npy')))
        main = rows(np.load(os.path.join(raw, inst, 'reference_front_main.npy')))
        only = full - main
        row = dict(instance=inst, front_main=len(main), front_full=len(full),
                   control_only=len(only), control_only_share=len(only) / len(full),
                   main_dominated_share=len(main - full) / len(main))
        for g, (kind, algo) in GROUPS.items():
            row[f'share_{g}'] = len(only & group_rows(ctrl, inst, kind, algo)) / max(len(only), 1)
        res.append(row)
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(out, 'ref_composition.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', None):
        print(df.round(4))

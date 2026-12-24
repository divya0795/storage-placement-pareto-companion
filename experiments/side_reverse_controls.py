"""Side driver: run the tencent-K96 matched-budget controls in REVERSE seed order on idle cores,
alongside run_controls.sh (which runs them forward). Same job args as run_benchmark.py; results
are written atomically (tmp + rename) so the forward pass never sees a partial file."""
import os, sys
sys.path.insert(0, os.path.expanduser('~/idea4002/companion/experiments'))
os.chdir(os.path.expanduser('~/idea4002/companion/experiments'))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import run_benchmark as rb

def job(args):
    algo, seed, inst_path, params_path, n_eval, out_dir, lo, hi = args
    from algorithms import run
    out = os.path.join(out_dir, f"{algo.replace('/', '')}_{seed:02d}.npz")
    if os.path.exists(out):
        return 'skip ' + out
    model, _ = rb.load_model(inst_path, params_path)
    r = run(algo, model, seed, n_eval, lo, hi, seeds=None)
    tmp = out + '.side.tmp.npz'
    np.savez_compressed(tmp, **r)
    if os.path.exists(out):
        os.remove(tmp); return 'dup ' + out
    os.replace(tmp, out)
    return 'wrote ' + out

if __name__ == '__main__':
    inst = '../data/instances/tencent-K96.json'
    out_dir = '../results/raw_controls/tencent-K96-budget'
    params = os.path.join(rb.HERE, '..', 'model', 'params.json')
    os.makedirs(out_dir, exist_ok=True)
    model, _ = rb.load_model(inst, params)
    lo, hi = rb.bounds(model)
    jobs = [(al, s, inst, params, 875540, out_dir, lo, hi)
            for s in range(30, 0, -1) for al in ['MOEA/D', 'SPEA2', 'NSGA-II']]
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
        for r in ex.map(job, jobs):
            print(r, flush=True)
    print('side done')

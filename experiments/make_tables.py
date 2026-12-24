"""Write the paper's result tables (LaTeX tabular bodies) from results/summary.

Outputs in results/summary/tex/: tab_algos.tex, tab_igd.tex, tab_gaps.tex, tab_greedy.tex, tab_anatomy.tex,
tab_drift.tex, tab_durability.tex, tab_sensitivity.tex, tab_latency.tex,
tab_ablation.tex (each written only
when its source CSV exists). The tables are pasted verbatim into body.tex.

Usage: python make_tables.py <results/summary>
"""
import json, os, sys
import numpy as np
import pandas as pd

ALGOS = ['NSGA-II', 'NSGA-II+S', 'SPEA2', 'SPEA2+S', 'MOEA/D', 'MOEA/D+S', 'MOPSO', 'WS-GA', 'LS+S']
INST = ['alibaba-K4', 'tencent-K4', 'alibaba-K24', 'tencent-K24', 'alibaba-K96', 'tencent-K96']


def sci(x, d=2):
    m, e = f'{x:.{d}e}'.split('e')
    return f'${m}\\times10^{{{int(e)}}}$'


def tab_algos(S, R, meta):
    """Median archive HV as % of the reference front's HV; bold = best median, dagger = not
    significantly worse than the best (Holm-adjusted Mann-Whitney p >= 0.05). Last row: the
    deterministic rule family. Last column: median wall-clock seconds per run on tencent-K96 (every run there uses the incremental archive)."""
    M = {m['instance']: m for m in meta}
    R = R.copy()
    R['pct'] = [100 * h / M[i]['hv_ref'] for h, i in zip(R.hv, R.instance)]
    med = R.groupby(['instance', 'algo']).pct.median()
    sec = R.groupby(['instance', 'algo']).seconds.median()
    rows = []
    for a in ALGOS:
        cells = []
        for i in INST:
            s = S[(S.instance == i) & (S.algo == a)].iloc[0]
            v = f'{med[(i, a)]:.1f}'
            if bool(s.best):
                v = f'\\textbf{{{v}}}'
            elif s.p_holm >= 0.05:
                v = v + '$^{\\dagger}$'
            cells.append(v)
        cells.append(f'{sec[("tencent-K96", a)]:.1f}')
        rows.append(f'{a} & ' + ' & '.join(cells) + ' \\\\')
    rows.append('\\midrule')
    rows.append('rule family & ' + ' & '.join(f"{100 * M[i]['rules_hv'] / M[i]['hv_ref']:.1f}" for i in INST)
                + ' & -- \\\\')
    return '\n'.join(rows) + '\n'


def tab_igd(S, meta):
    """Median IGD+ (x100, normalized space, lower is better); bold = best median, dagger = not
    significantly worse than it (Holm)."""
    M = {m['instance']: m for m in meta}
    rows = []
    for a in ALGOS:
        cells = []
        for i in INST:
            s = S[(S.instance == i) & (S.algo == a)].iloc[0]
            v = f'{100 * s.igdp_median:.2f}'
            if bool(s.igd_best):
                v = f'\\textbf{{{v}}}'
            elif s.p_holm_igd >= 0.05:
                v = v + '$^{\\dagger}$'
            cells.append(v)
        rows.append(f'{a} & ' + ' & '.join(cells) + ' \\\\')
    rows.append('\\midrule')
    rows.append('rule family & ' + ' & '.join(f"{100 * M[i]['rules_igdp']:.2f}" for i in INST) + ' \\\\')
    return '\n'.join(rows) + '\n'


def tab_gaps(S, meta):
    """Median normalized distance of a run's cheapest (cost) and most durable (loss) member from
    the reference front's ideal, x100, on the K24 and K96 instances."""
    M = {m['instance']: m for m in meta}
    I = ['alibaba-K24', 'tencent-K24', 'alibaba-K96', 'tencent-K96']
    rows = []
    for a in ALGOS:
        cells = []
        for i in I:
            s = S[(S.instance == i) & (S.algo == a)].iloc[0]
            cells += [f'{100 * s.gap_cost_median:.1f}', f'{100 * s.gap_loss_median:.1f}']
        rows.append(f'{a} & ' + ' & '.join(cells) + ' \\\\')
    rows.append('\\midrule')
    rows.append('rule family & ' + ' & '.join(f"{100 * M[i]['rules_gap_cost']:.1f} & {100 * M[i]['rules_gap_loss']:.1f}"
                                              for i in I) + ' \\\\')
    return '\n'.join(rows) + '\n'


def tab_greedy(G):
    """Each fixed-scheme greedy placement against the best reference-front member that dominates
    it (largest cost saving), and against the rule family alone."""
    rows = []
    for _, g in G[G.instance.str.contains('K24|K96')].iterrows():
        rule = f'{g.rules_cost_saving_pct:.0f}' if bool(g.rules_dominated) else 'no'
        if g.dominated:
            rows.append(f'{g.instance} & {g.scheme} & {g.greedy_cost_usd_month / 1e3:.1f} & '
                        f'{g.dom_cost_usd_month / 1e3:.1f} & {g.cost_saving_pct:.0f} & '
                        f'{g.loss_orders:.2f} & {g.repair_saving_pct:.0f} & {g.latency_saving_pct:.1f} & {rule} \\\\')
        else:
            rows.append(f'{g.instance} & {g.scheme} & {g.greedy_cost_usd_month / 1e3:.1f} & '
                        f'\\multicolumn{{5}}{{c}}{{not dominated}} & {rule} \\\\')
    return '\n'.join(rows) + '\n'


def tab_anatomy(A):
    lab = {'knee': 'knee', 'min_cost_usd_month': 'min cost', 'min_latency_ms': 'min latency',
           'min_log10_loss': 'min loss', 'min_repair_tb_year': 'min repair', 'mean_over_front': 'front mean'}
    rows = []
    for inst in ('alibaba-K24', 'tencent-K24'):
        rows.append(f'\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{inst}}}}} \\\\')
        for m in ('min_cost_usd_month', 'knee', 'min_latency_ms', 'min_log10_loss', 'min_repair_tb_year', 'mean_over_front'):
            x = A[(A.instance == inst) & (A.member == m)].iloc[0]
            pct = lambda c: f'{100 * x[c]:.0f}'
            rows.append(f'{lab[m]} & {x.cost_usd_month / 1e3:.1f} & {x.latency_ms:.1f} & {x.log10_loss:.1f} & '
                        f'{x.repair_tb_year:.0f} & {pct("tier_flash")}/{pct("tier_hdd")}/{pct("tier_cold")} & '
                        f'{pct("scheme_3-rep")} & {pct("scheme_RS(6,3)")} & {pct("scheme_RS(10,4)")} & '
                        f'{pct("scheme_LRC(12,2,2)")} & {100 * (1 - x.g1):.0f} \\\\')
    return '\n'.join(rows) + '\n'


def tab_drift(D):
    rows = []
    for _, d in D.iterrows():
        w = 'week 1 (control)' if d.week == 1 else f'week {int(d.week)}'
        ex = 100 * (d.knee1_cost / d.kneew_cost - 1)
        rows.append(f'{w} & {d.rate_corr:.2f} & {d.total_rate_ratio:.3f} & {100 * d.nondominated:.0f} & '
                    f'{d.hv_ratio:.3f} & {d.eps_add:.3f} & {d.knee1_cost / 1e3:.1f} & {d.kneew_cost / 1e3:.1f} & '
                    f'{ex:.1f} \\\\')
    return '\n'.join(rows) + '\n'


def tab_durability(F, E):
    rows = []
    for (_, f), (_, e) in zip(F.iterrows(), E.iterrows()):
        mark = lambda ok: '' if ok else '$^{*}$'
        rows.append(f'{f.scheme} & {f.g} & {f.sim_losses} & {sci(f.sim_rate)} & '
                    f'{sci(f.ctmc_unit)}{mark(f.unit_in_ci)} & {sci(f.ctmc_base)}{mark(f.base_in_ci)} & '
                    f'{e.ratio_base:.2f}{mark(e.base_in_ci)} \\\\')
    return '\n'.join(rows) + '\n'


SENS_LABEL = {
    'base': 'base (Table~\\ref{tab:params})',
    'burst=0': 'rack bursts $\\beta=0$',
    'burst=0.001': 'rack bursts $\\beta=0.001$',
    'burst=0.05': 'rack bursts $\\beta=0.05$',
    'writes=0': 'write fraction 0',
    'writes=0.75': 'write fraction 0.75',
    'flash price x0.5': 'flash price $\\times0.5$',
    'flash price x2': 'flash price $\\times2$',
    'SSD AFR x4': 'SSD AFR $\\times4$',
    'cold AFR 0.62%': 'cold AFR 0.62\\%',
    'repair bw x0.25': 'repair bandwidth $\\times0.25$',
    'floor=1e-9': 'durability floor $10^{-9}$',
    'floor=1e-5': 'durability floor $10^{-5}$',
    'floor=1e-11': 'durability floor $10^{-11}$',
    'HDD price x0.5': 'HDD price $\\times0.5$',
    'HDD price x1.5': 'HDD price $\\times1.5$',
    'cold price x0.5': 'cold price $\\times0.5$',
    'cold price x1.5': 'cold price $\\times1.5$',
    'flash cap 5%': 'flash cap 5\\% of bytes',
    'flash cap 20%': 'flash cap 20\\% of bytes',
    'rho_max 0.5': 'utilization cap 0.5',
    'rho_max 0.85': 'utilization cap 0.85',
    'repair bw x4': 'repair bandwidth $\\times4$',
    'outages 10/yr, 4 h': 'rack outages 10/yr, 4\\,h',
}


def tab_sensitivity(S):
    """One row per variant; each cell pair is alibaba-K24 / tencent-K24."""
    rows = []
    for v in S.variant.unique():
        a = S[(S.instance == 'alibaba-K24') & (S.variant == v)].iloc[0]
        t = S[(S.instance == 'tencent-K24') & (S.variant == v)].iloc[0]
        pair = lambda f: f'{f(a)} / {f(t)}'
        g_gt1 = lambda r: f"{100 * (1 - r['front_g=1']):.0f}"
        rows.append(f"{SENS_LABEL.get(v, v)} & {pair(lambda r: int(r.front))} & "
                    f"{pair(lambda r: f'{r.min_cost / 1e3:.1f}')} & "
                    f"{pair(lambda r: f'{r.knee_cost / 1e3:.1f}')} & {pair(lambda r: f'{r.knee_loss_log10:.1f}')} & "
                    f"{pair(lambda r: f'{r.min_repair:.1f}')} & {pair(g_gt1)} & "
                    f"{pair(lambda r: f'{100 * r.members_with_g_gt1:.0f}')} \\\\")
    return '\n'.join(rows) + '\n'


def tab_latency(L, diag):
    """Hour 18 by member: analytic, Poisson, request-level and extent-level simulation; the
    last column is the extent-level median over the sampled hours whose analytic queue is
    stable (the drives are not overloaded)."""
    order = ['min-cost', 'knee', 'min-latency', 'min-loss', 'min-repair', 'random-1', 'random-2', 'random-3']
    rows = []
    for m in order:
        e = L[L.member == m]
        if not len(e):
            continue
        e18 = e[e.hour == 18].iloc[0]
        p = diag[(diag['mode'] == 'poisson') & (diag.hour == 18) & (diag.member == m)].iloc[0]
        r = diag[(diag['mode'] == 'request') & (diag.hour == 18) & (diag.member == m)].iloc[0]
        rows.append(f"{m} & {int(e18.drives_flash)}/{int(e18.drives_hdd)}/{int(e18.drives_cold)} & "
                    f"{e18.analytic_hour_ms:.2f} & {p.sim_hour_ms:.2f} & {r.sim_hour_ms:.2f} & "
                    f"{e18.sim_hour_ms:.0f} & {e[np.isfinite(e.analytic_hour_ms)].sim_hour_ms.median():.0f} \\\\")
    return '\n'.join(rows) + '\n'


def tab_ablation(A):
    rows = []
    for v in A.variant.unique():
        a = A[(A.instance == 'alibaba-K4') & (A.variant == v)].iloc[0]
        t = A[(A.instance == 'tencent-K4') & (A.variant == v)].iloc[0]
        rows.append(f"{v.replace('g = 1', '$g=1$')} & {int(a.front)} & {a.hv_pct:.1f} & {a.min_repair:.0f} & "
                    f"{int(t.front)} & {t.hv_pct:.1f} & {t.min_repair:.0f} \\\\")
    return '\n'.join(rows) + '\n'


def tab_anatomy3(A):
    """Three-objective (cost, loss, repair) anatomy, K = 24 (anatomy_3obj.csv)."""
    lab = {'knee': 'compromise', 'min_cost_usd_month': 'min cost', 'min_log10_loss': 'min loss',
           'min_repair_tb_year': 'min repair', 'mean_over_front': 'front mean'}
    rows = []
    for inst in ('alibaba-K24', 'tencent-K24'):
        rows.append(f'\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{inst}}}}} \\\\')
        for m in ('min_cost_usd_month', 'knee', 'min_log10_loss', 'min_repair_tb_year', 'mean_over_front'):
            x = A[(A.instance == inst) & (A.member == m)].iloc[0]
            pct = lambda c: f'{100 * x[c]:.0f}'
            rows.append(f'{lab[m]} & {x.cost_usd_month / 1e3:.1f} & {x.latency_ms:.1f} & {x.log10_loss:.1f} & '
                        f'{x.repair_tb_year:.0f} & {pct("tier_flash")}/{pct("tier_hdd")}/{pct("tier_cold")} & '
                        f'{pct("scheme_3-rep")} & {pct("scheme_RS(6,3)")} & {pct("scheme_RS(10,4)")} & '
                        f'{pct("scheme_LRC(12,2,2)")} & {100 * (1 - x.g1):.0f} \\\\')
    return '\n'.join(rows) + '\n'


CTRL_INST = ['alibaba-K24', 'tencent-K24', 'alibaba-K96', 'tencent-K96']


def tab_controls(C, S):
    """Budget and seeding controls (controls.csv) beside SPEA2+S and the rule family."""
    def cell(inst, algo):
        x = C[(C.instance == inst) & (C.algo == algo)].iloc[0]
        up = '$^{\\uparrow}$' if x.hv_pct_median > x.spea2s_hv_pct_median else ''
        if x.p_holm_vs_spea2s >= 0.01:
            print('WARNING tab_controls:', inst, algo, 'p_holm', x.p_holm_vs_spea2s)
        return f'{x.hv_pct_median:.1f}{up}'
    first = C.groupby('instance').first()
    sec = lambda algo: S[(S.instance == 'tencent-K96') & (S.algo == algo)].seconds_median.iloc[0]
    rows = ['SPEA2+S (Table~\\ref{tab:algos}) & ' + ' & '.join(f'{first.loc[i].spea2s_hv_pct_median:.1f}' for i in CTRL_INST)
            + f' & {sec("SPEA2+S"):.1f} \\\\',
            'rule family & ' + ' & '.join(f'{first.loc[i].rules_hv_pct:.1f}' for i in CTRL_INST) + ' & -- \\\\',
            '\\midrule']
    names = [('NSGA-II', 'NSGA-II, matched'), ('SPEA2', 'SPEA2, matched'), ('MOEA/D', 'MOEA/D, matched'),
             ('NSGA-II+X', 'NSGA-II+X'), ('SPEA2+X', 'SPEA2+X')]
    for algo, label in names:
        s = C[(C.instance == 'tencent-K96') & (C.algo == algo)].seconds_median.iloc[0]
        s = f'{s:.0f}' if s >= 10 else f'{s:.1f}'
        rows.append(f'{label} & ' + ' & '.join(cell(i, algo) for i in CTRL_INST) + f' & {s} \\\\')
    return '\n'.join(rows) + '\n'


def tab_targets(T):
    """Cheapest placement at the 1e-12 and 1e-13 loss targets (operator_targets.csv, loss only)."""
    T = T[(T.target == 'loss') & T.log10_loss_max.isin([-12, -13])]
    def pct(v, ref):
        if not np.isfinite(v):
            return '--'
        d = round(100 * (v / ref - 1))
        return '0' if d == 0 else (f'+{d}' if d > 0 else f'$-{-d}$')
    rows = []
    for inst in CTRL_INST:
        for t in (-12, -13):
            x = T[(T.instance == inst) & (T.log10_loss_max == t)].iloc[0]
            r = x.reference
            rows.append(f'{inst} & $10^{{{t}}}$ & {r / 1e3:.1f} & {pct(x.rules, r)} & {pct(x.unseeded, r)} & '
                        f'{pct(x.unseeded_matched_budget, r)} & {pct(x["SPEA2+S_run_median"], r)} & '
                        f'{pct(x["NSGA-II_run_median"], r)} \\\\')
    return '\n'.join(rows) + '\n'


if __name__ == '__main__':
    s = sys.argv[1]
    t = os.path.join(s, 'tex'); os.makedirs(t, exist_ok=True)
    p = lambda n: os.path.join(s, n)
    meta = json.load(open(p('instances_meta.json')))
    S = pd.read_csv(p('stats.csv'))
    open(os.path.join(t, 'tab_algos.tex'), 'w').write(tab_algos(S, pd.read_csv(p('runs.csv')), meta))
    open(os.path.join(t, 'tab_igd.tex'), 'w').write(tab_igd(S, meta))
    open(os.path.join(t, 'tab_gaps.tex'), 'w').write(tab_gaps(S, meta))
    open(os.path.join(t, 'tab_greedy.tex'), 'w').write(tab_greedy(pd.read_csv(p('greedy.csv'))))
    open(os.path.join(t, 'tab_anatomy.tex'), 'w').write(tab_anatomy(pd.read_csv(p('anatomy.csv'))))
    open(os.path.join(t, 'tab_drift.tex'), 'w').write(tab_drift(pd.read_csv(p('drift.csv'))))
    if os.path.exists(p('sim_stripe_x30_fixed.csv')) and os.path.exists(p('sim_stripe_x30_exp.csv')):
        open(os.path.join(t, 'tab_durability.tex'), 'w').write(
            tab_durability(pd.read_csv(p('sim_stripe_x30_fixed.csv')), pd.read_csv(p('sim_stripe_x30_exp.csv'))))
    if os.path.exists(p('sensitivity.csv')):
        open(os.path.join(t, 'tab_sensitivity.tex'), 'w').write(tab_sensitivity(pd.read_csv(p('sensitivity.csv'))))
    if os.path.exists(p('sim_latency.csv')):
        import glob
        diag = pd.concat([pd.read_csv(f) for f in glob.glob(p('sim_latency_*_h*.csv'))])
        open(os.path.join(t, 'tab_latency.tex'), 'w').write(tab_latency(pd.read_csv(p('sim_latency.csv')), diag))
    if os.path.exists(p('ablation.csv')):
        open(os.path.join(t, 'tab_ablation.tex'), 'w').write(tab_ablation(pd.read_csv(p('ablation.csv'))))
    if os.path.exists(p('anatomy_3obj.csv')):
        open(os.path.join(t, 'tab_anatomy3.tex'), 'w').write(tab_anatomy3(pd.read_csv(p('anatomy_3obj.csv'))))
    if os.path.exists(p('controls.csv')):
        open(os.path.join(t, 'tab_controls.tex'), 'w').write(tab_controls(pd.read_csv(p('controls.csv')), S))
    if os.path.exists(p('operator_targets.csv')):
        open(os.path.join(t, 'tab_targets.tex'), 'w').write(tab_targets(pd.read_csv(p('operator_targets.csv'))))
    print('written', sorted(os.listdir(t)))

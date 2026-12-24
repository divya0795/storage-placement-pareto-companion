"""Write the paper's pgfplots figures, with coordinates embedded, from results/summary.

Outputs (in results/summary/tex/):
  fig_hv.tex       box plots of archive hypervolume as % of the reference front's, one panel per
                   instance, one box per algorithm (a seeded variant sits next to its base
                   algorithm, in a darker fill); the dashed line is the rule family
  fig_front.tex    alibaba-K24 and tencent-K24 reference fronts projected on cost x loss and
                   cost x repair traffic, with the four greedy fixed-scheme placements marked
The figures are pasted verbatim into body.tex (the arXiv package carries no figure files).

Usage: python make_figures.py <results/summary>
"""
import json, os, sys
import numpy as np
import pandas as pd

ALGOS = ['NSGA-II', 'NSGA-II+S', 'SPEA2', 'SPEA2+S', 'MOEA/D', 'MOEA/D+S', 'MOPSO', 'WS-GA', 'LS+S']
BASE = {'NSGA-II': 0, 'SPEA2': 1, 'MOEA/D': 2, 'MOPSO': 3, 'WS-GA': 4, 'LS': 5}
# validated categorical palette (dataviz validator: all checks pass, light mode)
COLORS = ['257de0', 'f47230', '00b894', 'f2a600', 'ee7fac', '6b7280']  # last: neutral gray for the LS+S control
INST = ['alibaba-K4', 'alibaba-K24', 'alibaba-K96', 'tencent-K4', 'tencent-K24', 'tencent-K96']


def colors():
    return ''.join(f'\\definecolor{{c{i}}}{{HTML}}{{{c}}}\n' for i, c in enumerate(COLORS))


def fig_hv(S, R, meta):
    M = {m['instance']: m for m in meta}
    n = len(ALGOS)
    out = [colors(), '\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=3 by 2, '
           'horizontal sep=1.0cm, vertical sep=2.3cm}, width=0.36\\textwidth, height=4.6cm, '
           f'xtick={{{",".join(str(i + 1) for i in range(n))}}}, xticklabels={{{",".join(ALGOS)}}}, '
           'x tick label style={rotate=60, anchor=east, font=\\tiny}, '
           'y tick label style={font=\\scriptsize, /pgf/number format/fixed}, '
           'title style={font=\\small}, ymajorgrids, grid style={gray!25}, '
           'boxplot/draw direction=y, enlarge x limits=0.08]\n']
    for name in INST:
        g = R[R.instance == name]
        if g.empty:
            continue
        ref = M[name]['hv_ref']
        out.append(f'\\nextgroupplot[title={{{name}}}, ylabel={{HV (\\% of reference)}}]\n' if name.endswith('K4')
                   else f'\\nextgroupplot[title={{{name}}}]\n')
        for i, a in enumerate(ALGOS):
            c = BASE[a.replace('+S', '')]
            fill = f'c{c}!85' if a.endswith('+S') else f'c{c}!30'
            x = 100 * g[g.algo == a].hv.to_numpy() / ref
            q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
            iqr = q3 - q1
            lw = x[x >= q1 - 1.5 * iqr].min(); uw = x[x <= q3 + 1.5 * iqr].max()
            out.append(f'\\addplot[draw=c{c}!70!black, fill={fill}, line width=0.5pt, boxplot prepared={{'
                       f'draw position={i + 1}, median={med:.4f}, lower quartile={q1:.4f}, '
                       f'upper quartile={q3:.4f}, lower whisker={lw:.4f}, upper whisker={uw:.4f}}}] '
                       f'coordinates {{}};\n')
            outl = x[(x < lw) | (x > uw)]
            if len(outl):
                pts = ' '.join(f'({i + 1},{v:.4f})' for v in np.unique(outl))
                out.append(f'\\addplot[only marks, mark=o, mark size=1.0pt, draw=c{c}!70!black] coordinates {{{pts}}};\n')
        rv = 100 * M[name]['rules_hv'] / ref
        out.append(f'\\addplot[black!70, dashed, line width=0.6pt, domain=0.5:{n + 0.5}, samples=2] {{{rv:.4f}}};\n')
    out.append('\\end{groupplot}\n\\end{tikzpicture}\n')
    return ''.join(out)


def thin(F, n=300):
    if len(F) <= n:
        return F
    idx = np.unique(np.linspace(0, len(F) - 1, n).astype(int))
    return F[np.argsort(F[:, 0])][idx]


def fig_front(summary, meta):
    out = [colors(), '\\begin{tikzpicture}\n\\begin{groupplot}[group style={group size=2 by 2, '
           'horizontal sep=1.6cm, vertical sep=1.6cm}, width=0.47\\textwidth, height=5.0cm, '
           'xlabel={cost (k\\$/month)}, label style={font=\\small}, tick label style={font=\\scriptsize}, '
           'title style={font=\\small}, grid=major, grid style={gray!25}]\n']
    marks = {'3-rep': 'square*', 'RS(6,3)': 'triangle*', 'RS(10,4)': 'diamond*', 'LRC(12,2,2)': 'pentagon*'}
    first = True
    for name in ('alibaba-K24', 'tencent-K24'):
        p = os.path.join(summary, f'front_{name}.csv')
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        F = thin(d[['cost_usd_month', 'latency_ms', 'log10_loss', 'repair_tb_year', 'bytes_g_gt1']].to_numpy())
        m = next(x for x in meta if x['instance'] == name)
        G = np.array(m['greedy_F']); sch = m['greedy_schemes']
        for col, lab in ((2, 'log$_{10}$ annual fraction lost'), (3, 'repair traffic (TB/year)')):
            opts = f'title={{{name}}}, ylabel={{{lab}}}'
            if first:
                opts += (', legend to name=frontlegend, legend columns=3, '
                         'legend style={font=\\scriptsize, draw=none, column sep=6pt}')
            out.append(f'\\nextgroupplot[{opts}]\n')
            fp = '' if first else ', forget plot'
            g1 = F[F[:, 4] <= 1e-9]; g2 = F[F[:, 4] > 1e-9]
            pts = ' '.join(f'({a / 1e3:.3f},{b:.4f})' for a, b in zip(g1[:, 0], g1[:, col]))
            out.append(f'\\addplot[only marks, mark=*, mark size=1.1pt, draw=c0, fill=c0!60{fp}] coordinates {{{pts}}};\n')
            if first:
                out.append('\\addlegendentry{front member, every class at $g=1$}\n')
            pts = ' '.join(f'({a / 1e3:.3f},{b:.4f})' for a, b in zip(g2[:, 0], g2[:, col]))
            out.append(f'\\addplot[only marks, mark=o, mark size=1.3pt, draw=c1{fp}] coordinates {{{pts}}};\n')
            if first:
                out.append('\\addlegendentry{front member, some bytes at $g>1$}\n')
            for k, s in enumerate(sch):
                out.append(f'\\addplot[only marks, mark={marks[s]}, mark size=2.8pt, draw=white, line width=0.4pt, '
                           f'fill=black{fp}] coordinates {{({G[k, 0] / 1e3:.3f},{G[k, col]:.4f})}};\n')
                if first:
                    out.append(f'\\addlegendentry{{greedy {s}}}\n')
            first = False
    out.append('\\end{groupplot}\n'
               '\\node[anchor=north] at ($(group c1r2.south)!0.5!(group c2r2.south) + (0,-1.1cm)$) '
               '{\\pgfplotslegendfromname{frontlegend}};\n\\end{tikzpicture}\n')
    return ''.join(out)


if __name__ == '__main__':
    summary = sys.argv[1]
    os.makedirs(os.path.join(summary, 'tex'), exist_ok=True)
    R = pd.read_csv(os.path.join(summary, 'runs.csv'))
    S = pd.read_csv(os.path.join(summary, 'stats.csv'))
    meta = json.load(open(os.path.join(summary, 'instances_meta.json')))
    open(os.path.join(summary, 'tex', 'fig_hv.tex'), 'w').write(fig_hv(S, R, meta))
    open(os.path.join(summary, 'tex', 'fig_front.tex'), 'w').write(fig_front(summary, meta))
    print('written')

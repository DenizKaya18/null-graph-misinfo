"""Absolute performance table (paper Appendix Table A4): for every real - null comparison of Table 4 / TOST, report
not only the difference but the ABSOLUTE value of every arm: real graph, DP-Null, TS-Null / perm, edgeless and (where
available) graph-free references (meta / b' / news_x MLP, stratified chance). Needs no new runs; it uses the same files,
row filters and units as src.utils.tost (null arms = mean over null seeds, `<null>@ort`).

For every arm: mean over seeds per unit (event / topic / fold) -> mean over units and 95% t CI (df = K - 1).
Units: those shared by the real arm and all null / edgeless arms (the same K as TOST).
Optionally (--with-random) the in-distribution (random split) rows of the same files: a single "unit" (random) -> seed CI.

Usage:
    python -m src.utils.abs_table --local data/processed [--out data/processed/abs_local.pkl]            # HGB (local)
    python -m src.utils.abs_table --drive <Drive>/results --out <Drive>/results/abs_drive.pkl              # Colab: GNN
    [--with-random] [--csv table.csv]
"""

import argparse
import collections
import csv
import math
import os
import pickle
import statistics as S

from src.utils.null_seed_compare import add_means, load
from src.utils.tost import SPECS

BASELINES = ['meta', "b'", 'news_x', 'stratified']
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        15: 2.131, 20: 2.086, 30: 2.042}
RANDOM_P = {'random', 'P1', 'P2'}


def t975(df):
    return T975[max(k for k in T975 if k <= df)]


def unit_means(rows, sel, model, metric):
    acc = collections.defaultdict(dict)
    for r in rows:
        if sel(r) and r['model'] == model and metric in r and r[metric] == r[metric]:
            acc[r['grp']][r['seed']] = r[metric]
    return {u: S.fmean(d.values()) for u, d in acc.items() if d}


def seed_values(rows, sel, model, metric):
    return [r[metric] for r in rows if sel(r) and r['model'] == model and metric in r and r[metric] == r[metric]]


def summary(v):
    K = len(v)
    m = S.fmean(v)
    h = t975(K - 1) * S.stdev(v) / math.sqrt(K) if K > 1 else float('nan')
    return m, h, K


def run_spec(sp, roots, with_random):
    root = roots.get(sp['root'])
    if root is None:
        return []
    files = [f for f in sp['files'] if os.path.exists(os.path.join(root, f.rpartition(':')[0]))]
    if not files or files[0] != sp['files'][0]:
        print(f'[skipped] {sp["key"]}: {sp["files"][0]} not found')
        return []
    rows, _ = load([os.path.join(root, f) for f in files], set(sp['nulls']))
    add_means(rows, set(sp['nulls']), list(sp['metrics']))
    present = {r['model'] for r in rows}
    arms = [('real', sp['ref'])] + [(c, f'{c}@ort') for c in sp['nulls']] + [(c, c) for c in sp['others']]
    arms += [(b, b) for b in BASELINES if b in present]
    Ps = list(sp['Ps'])
    if with_random:
        Ps += sorted({r['P'] for r in rows if r['P'] in RANDOM_P})
    out = []
    for P in Ps:
        for sub in sp['subsets']:
            for metric in sp['metrics']:
                sel = lambda r: (r['P'] == P and r['subset'] == sub and r['task'] == sp['task']
                                 and (sp['stage'] is None or r['stage'] == sp['stage']))
                rec = {'key': sp['key'], 'label': sp['label'], 'P': P, 'subset': sub, 'metric': metric,
                       'n_null': len(files), 'arms': {}}
                if P in RANDOM_P:  # in distribution: seed CI
                    for name, model in arms:
                        v = seed_values(rows, sel, model, metric)
                        if v:
                            rec['arms'][name] = summary(v)
                    rec['unit'] = 'seed'
                else:
                    um = {name: unit_means(rows, sel, model, metric) for name, model in arms}
                    core = [n for n, _ in arms if n not in BASELINES and um[n]]
                    if 'real' not in core:
                        continue
                    units = set.intersection(*(set(um[n]) for n in core))
                    if len(units) < 2:
                        continue
                    for name, _ in arms:
                        if um[name] and units <= set(um[name]):
                            rec['arms'][name] = summary([um[name][u] for u in sorted(units)])
                    rec['units'] = sorted(map(str, units))
                    rec['unit'] = 'group'
                if 'real' in rec['arms']:
                    out.append(rec)
    return out


def arm_label(name):
    return {'real': 'real'}.get(name, name.replace('bigcn_', '').replace('b_', '').replace('gn_', '')
                                 .replace('_bigcn', '').replace('_sage', ''))


def print_table(res):
    print('\nAbsolute values: mean over units [half-width of the 95% t CI]; K = number of units (in distribution: seeds)')
    for r in res:
        cells = ' | '.join(f'{arm_label(n)} {m:.3f}±{h:.3f}' for n, (m, h, K) in r['arms'].items())
        K = r['arms']['real'][2]
        print(f'{r["label"][:26]:26s} {r["P"]:>6s} {r["subset"]:>6s} {r["metric"]:>6s} K={K:<2d} {cells}')


def write_csv(res, path):
    names = sorted({n for r in res for n in r['arms']}, key=lambda n: (n != 'real', n))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['key', 'label', 'P', 'subset', 'metric', 'K', 'n_null'] + [f'{n}{s}' for n in names for s in ('', '_ci95')])
        for r in res:
            row = [r['key'], r['label'], r['P'], r['subset'], r['metric'], r['arms']['real'][2], r['n_null']]
            for n in names:
                m, h, _ = r['arms'].get(n, (float('nan'),) * 3)
                row += [f'{m:.4f}', f'{h:.4f}']
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--local')
    ap.add_argument('--drive')
    ap.add_argument('--with-random', action='store_true')
    ap.add_argument('--only', nargs='+')
    ap.add_argument('--out')
    ap.add_argument('--csv')
    args = ap.parse_args()
    roots = {k: v for k, v in (('local', args.local), ('drive', args.drive)) if v}
    res = []
    for sp in SPECS:
        if args.only is None or sp['key'] in args.only:
            res += run_spec(sp, roots, args.with_random)
    print_table(res)
    if args.out:
        with open(args.out, 'wb') as f:
            pickle.dump(res, f)
        print(f'saved: {args.out}')
    if args.csv:
        write_csv(res, args.csv)
        print(f'saved: {args.csv}')


if __name__ == '__main__':
    main()

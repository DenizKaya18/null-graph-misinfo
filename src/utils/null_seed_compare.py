"""Null-seed comparison: how much does the "real - null" difference move when the same experiment is run with
different samples of the null trees / graphs (--null-seed k)? (The null models were first generated with a
single sample.)

Input: result pickles of the same experiment, each given as `path:k` (k = null seed; 0 if ':k' is missing). Rows of
null models are relabelled `<model>@k`; null-independent models (real tree, metadata, b') are taken from the first
file and compared with those in the other files (they must be identical). For every null model, `<model>@ort` =
mean over null seeds ("ort" = mean).

Supported row formats:
- E9 / E10 / E11 / E12: {stage, task, subset, P, grp, seed, model, <metric>}
- E7 (mcfake_null_models --out) and E8 (mcfake_rewired_gnn): {P, split, seed, model, <metric>} -> grp = split,
  task 'rumour', subset 'hepsi' (all); OOD protocols P3 / P4 (LOTO), P5 (prior-matched).

Output: (1) for every subset x protocol, the mean of the real model and of each null seed, and the range across
null seeds; (2) for OOD protocols, a table of event / topic confidence intervals (real - null@k and real - null@ort).

    python -m src.utils.null_seed_compare e10_t15.pkl:0 nullseed/e10_t15_ns1.pkl:1 nullseed/e10_t15_ns2.pkl:2 \
        --ref 'Emp S+Z+J' --nulls TS-Null DP-Null [--metrics auc f1] [--stage hgb]
"""
import argparse
import collections
import pickle
import re
import statistics as S

import numpy as np

from src.utils import cluster_bootstrap as cb

OOD = {'loeo', 'P3', 'P4', 'P5'}
NULLISH = re.compile(r'(_dp|_perm|_ts|-Null)$|Null')  # names of models trained on null graphs


def norm(r):
    if 'stage' in r:
        return r
    return {**r, 'stage': 'hgb', 'task': 'rumour', 'subset': 'hepsi', 'grp': r['split']}


def load(specs, nulls):
    rows, base, checks = [], {}, collections.defaultdict(list)
    for i, spec in enumerate(specs):
        path, _, k = spec.rpartition(':')
        if not k.isdigit():  # no ':k' (or a Windows drive letter)
            path, k = spec, '0'
        with open(path, 'rb') as f:
            R = pickle.load(f)
        for r in map(norm, R['rows']):
            key = (r['stage'], r['task'], r['subset'], r['P'], r['grp'], r['seed'], r['model'])
            if r['model'] in nulls:
                rows.append({**r, 'model': f'{r["model"]}@{k}'})
            elif i == 0:
                rows.append(r)
                base[key] = r
            elif key in base:  # null-independent model: must equal the first file
                for m in ('auc', 'f1', 'acc'):
                    a, b = base[key].get(m), r.get(m)
                    if a is not None and b is not None and a == a and b == b:
                        checks[r['model']].append(abs(a - b))
    return rows, {m: max(v) for m, v in checks.items()}


def add_means(rows, nulls, metrics):
    acc = collections.defaultdict(list)
    for r in rows:
        name, _, k = r['model'].rpartition('@')
        if name in nulls and k != 'ort':
            acc[(r['stage'], r['task'], r['subset'], r['P'], r['grp'], r['seed'], name)].append(r)
    for (st, task, sub, P, grp, seed, name), rs in acc.items():
        row = {'stage': st, 'task': task, 'subset': sub, 'P': P, 'grp': grp, 'seed': seed, 'model': f'{name}@ort',
               'n_null': len(rs)}
        for m in metrics:
            v = [x[m] for x in rs if m in x and x[m] == x[m]]
            row[m] = S.fmean(v) if v else float('nan')
        rows.append(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pkls', nargs='+', help='path[:null_seed]')
    ap.add_argument('--ref', required=True, help="real-graph model (e.g. 'Emp S+Z+J', bigcn_emp)")
    ap.add_argument('--nulls', nargs='+', required=True, help='null models (e.g. TS-Null DP-Null, bigcn_dp bigcn_perm)')
    ap.add_argument('--metrics', nargs='+', default=['auc', 'f1'])
    ap.add_argument('--stage', default=None, help='hgb / gnn (default: all)')
    ap.add_argument('--tasks', nargs='+', default=None)
    ap.add_argument('--subsets', nargs='+', default=None)
    ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args()

    rows, checks = load(args.pkls, set(args.nulls))
    for m, d in checks.items():
        note = ('' if d < 1e-9 else "  (null-dependent model not listed in --nulls; expected)" if NULLISH.search(m)
                else '  <-- NOT IDENTICAL')
        print(f'check: {m} max. difference across null-seed files {d:.2e}' + note)
    add_means(rows, set(args.nulls), args.metrics)
    rows = [r for r in rows if (args.stage is None or r['stage'] == args.stage)
            and (args.tasks is None or r['task'] in args.tasks) and (args.subsets is None or r['subset'] in args.subsets)]
    ks = sorted({r['model'].rpartition('@')[2] for r in rows if '@' in r['model'] and not r['model'].endswith('@ort')})

    def mean(sel, metric):
        per_seed = collections.defaultdict(list)
        for r in rows:
            if sel(r) and metric in r and r[metric] == r[metric]:
                per_seed[r['seed']].append(r[metric])
        return S.fmean(S.fmean(v) for v in per_seed.values()) if per_seed else float('nan')

    combos = list(dict.fromkeys((r['stage'], r['task'], r['subset'], r['P']) for r in rows))
    for metric in args.metrics:
        print(f'\n## {metric}: means of the real model and of each null seed (mean over seeds; OOD = mean over units)')
        head = f'{"":34s}{args.ref[:12]:>12s}' + ''.join(f'{n[:9] + "@" + k:>13s}' for n in args.nulls for k in ks + ['ort'])
        print(head + ''.join(f'{"range " + n[:6]:>14s}' for n in args.nulls))
        for st, task, sub, P in combos:
            sel = lambda m: (lambda r: (r['stage'], r['task'], r['subset'], r['P'], r['model']) == (st, task, sub, P, m))
            ref = mean(sel(args.ref), metric)
            if ref != ref:
                continue
            vals = {(n, k): mean(sel(f'{n}@{k}'), metric) for n in args.nulls for k in ks + ['ort']}
            line = f'{st + " " + task + " " + sub + "/" + P:34s}{ref:>12.3f}' + ''.join(f'{vals[(n, k)]:>13.3f}' for n in args.nulls for k in ks + ['ort'])
            for n in args.nulls:
                v = [vals[(n, k)] for k in ks if vals[(n, k)] == vals[(n, k)]]
                line += f'{(max(v) - min(v)) if v else float("nan"):>14.3f}'
            print(line)
        for st, task, sub, P in combos:
            if P not in OOD:
                continue
            data, units = cb.from_rows(rows, lambda r: (r['stage'], r['task'], r['subset'], r['P']) == (st, task, sub, P),
                                       'grp', 'model', metric)
            models = [args.ref] + [f'{n}@{k}' for n in args.nulls for k in ks + ['ort']]
            if units and args.ref in data:
                cb.table(data, units, models, [args.ref], f'{st} {task} {sub} {P} {metric} - null seed CI', B=args.B)


if __name__ == '__main__':
    main()

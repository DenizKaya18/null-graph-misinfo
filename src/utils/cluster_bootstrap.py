"""Confidence intervals over topics / events (bootstrap over held-out groups).

Question: how uncertain are our LOTO (MC-Fake, 5 topics) and LOEO (PHEME, 9 events) means? "+/- seed std" only
measures training randomness. The main source of uncertainty is which topics / events we happen to have: how much
would the mean move if 5 other topics had been chosen?

Unit = held-out topic / event (fold). For every model a score matrix M [K units x S seeds] (seeds share the split
seed across units and are paired across models).

  seed CI     t interval over the seed means (averaged over units). The CI version of "+/- std".
  topic CI    hierarchical bootstrap: resample units with replacement, then seeds within every resampled unit,
              take the mean; 2.5% / 97.5% percentiles (B = 10000). With small K (5) the percentile bootstrap is
              too narrow, so a t interval over the unit means (df = K - 1) is reported next to it.
  difference  A - B over the same (unit, seed) pairs -> the same two CIs (* = the t CI excludes 0, ~ = only the
              bootstrap CI excludes 0) + in how many units A > B +
              an exact sign-flip test on the unit means. With K = 5 the smallest two-sided p = 2 / 32 = 0.0625:
              with 5 topics no topic-level difference can be significant at 5%.

numpy only. Input format: {model: {unit: array(S)}}; the adapters below convert result pickles and row lists to it.
`report_all` also reads result pickles of early exploration notebooks (08 / 09 / 11) that are not part of this
repository; the paper's intervals come from `table` / `from_rows`, called by the experiment scripts.

Usage (local, E1 rows):
    python -m src.utils.cluster_bootstrap --e1_rows data/processed/mcfake/e1_meta_probe_rows.pkl
Colab (Drive pickles): python -m src.utils.cluster_bootstrap --results_dir <Drive>/results
Called from notebooks/12, section 3.
"""

import argparse
import itertools
import pickle

import numpy as np

B_DEFAULT = 10000
# t_{0.975, df}; close to 1.96 for df > 30, here K <= 9
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df):
    return T975.get(df, T975[max(k for k in T975 if k <= df)] if df > 0 else float('nan'))


def to_matrix(per_unit, units):
    """{unit: array(S)} -> [K x S]; single-value units (seedless trivial baselines) are broadcast to S."""
    arrs = [np.atleast_1d(np.asarray(per_unit[u], dtype=float)) for u in units]
    S = max(len(a) for a in arrs)
    return np.stack([np.full(S, a[0]) if len(a) == 1 else a for a in arrs])


def t_interval(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float('nan'), float('nan')
    h = t975(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def hier_boot(M, B=B_DEFAULT, seed=0):
    """M [K x S] -> B bootstrap means (units, then seeds within units, with replacement)."""
    rng = np.random.default_rng(seed)
    K, S = M.shape
    ui = rng.integers(0, K, (B, K))
    si = rng.integers(0, S, (B, K, S))
    return M[ui[..., None], si].mean(axis=(1, 2))


def sign_flip_p(d):
    """Exact two-sided sign-flip test on the unit means d (H0: difference 0, symmetric)."""
    d = np.asarray(d, dtype=float)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    null = np.abs((signs * d).mean(axis=1))
    return float((null >= abs(d.mean()) - 1e-12).mean())


def summarize(M, B=B_DEFAULT, seed=0):
    bs = hier_boot(M, B, seed)
    unit_means = M.mean(axis=1)
    return {'mean': M.mean(), 'K': M.shape[0], 'S': M.shape[1],
            'seed_ci': t_interval(M.mean(axis=0)),
            'boot_ci': tuple(np.percentile(bs, [2.5, 97.5])),
            'unit_t_ci': t_interval(unit_means),
            'unit_means': unit_means,
            'wins': int((unit_means > 0).sum()),
            'p_flip': sign_flip_p(unit_means)}


def table(data, units, models, refs, title, B=B_DEFAULT, digits=3):
    """data {model: {unit: array}} -> printed table; returns {model: summary, (model, ref): difference summary}."""
    out = {}
    f = f'.{digits}f'
    ci = lambda c: f'[{c[0]:{f}}, {c[1]:{f}}]'
    models = [m for m in models if m in data and all(u in data[m] for u in units)]
    bad = [u for u in units if any(not np.all(np.isfinite(to_matrix(data[m], [u]))) for m in models)]
    units = [u for u in units if u not in bad]  # e.g. AUC is undefined for a single-class event
    print(f'\n### {title}  (K = {len(units)} units: {", ".join(map(str, units))})'
          + (f'  [removed, NaN: {", ".join(map(str, bad))}]' if bad else ''))
    if not units:
        print('(no valid units - skipped)')
        return out
    print(f'{"model":24s}{"mean":>7s}{"seed CI":>19s}{"topic CI (boot)":>19s}{"topic CI (t)":>19s}   unit means')
    for m in models:
        if m not in data or any(u not in data[m] for u in units):
            continue
        r = out[m] = summarize(to_matrix(data[m], units), B)
        print(f'{m:24s}{r["mean"]:>7{f}}{ci(r["seed_ci"]):>19s}{ci(r["boot_ci"]):>19s}{ci(r["unit_t_ci"]):>19s}   '
              + ' '.join(f'{v:{f}}' for v in r['unit_means']))
    for ref in refs:
        if ref not in out:
            continue
        print(f'{"diff - " + ref:24s}{"mean":>7s}{"seed CI":>19s}{"topic CI (boot)":>19s}{"topic CI (t)":>19s} '
              f'{"wins":>7s}{"p_flip":>8s}')
        for m in models:
            if m == ref or m not in out:
                continue
            A, R = to_matrix(data[m], units), to_matrix(data[ref], units)
            s = min(A.shape[1], R.shape[1])  # E13: fine-tuned arms have 3 seeds, frozen ones 5 -> shared seeds (in order 0..s-1)
            D = A[:, :s] - R[:, :s]
            r = out[(m, ref)] = summarize(D, B)
            ex = lambda c: c[0] > 0 or c[1] < 0
            flag = '*' if ex(r['unit_t_ci']) else ('~' if ex(r['boot_ci']) else ' ')
            print(f'  {m:22s}{r["mean"]:>+7{f}}{ci(r["seed_ci"]):>19s}{ci(r["boot_ci"]):>19s}{ci(r["unit_t_ci"]):>19s}{flag}'
                  f'{r["wins"]:>5d}/{r["K"]:<2d}{r["p_flip"]:>8.3f}')
    return out


# --- adapters ----------------------------------------------------------------------------------------

def from_rows(rows, select, unit_key, model_key, metric, seed_key='seed'):
    """Row list -> ({model: {unit: array(seed)}}, units)."""
    acc = {}
    for r in rows:
        if not select(r) or metric not in r:
            continue
        acc.setdefault(r[model_key], {}).setdefault(r[unit_key], {})[r[seed_key]] = r[metric]
    data = {m: {u: np.array([v[s] for s in sorted(v)]) for u, v in d.items()} for m, d in acc.items()}
    units = sorted({u for d in data.values() for u in d})
    return data, units


def from_mcfake_results(R, P, group='loto', metric='f1', hybrid=False):
    """RESULTS of notebooks 09 / 11 -> ({model: {topic: array(seed)}}, topics). In 11, P5 = the '_p5' fields of the P4 run."""
    base = 'P4' if (hybrid and P == 'P5') else P
    keys = sorted({k for (k, _, _) in R['runs'] if k.startswith(base + '/') and
                   (k.split('/')[-1].startswith('loto:') if group == 'loto' else not k.split('/')[-1].startswith('loto:'))})
    seeds = sorted({s for (_, _, s) in R['runs']})
    models = sorted({m for (_, m, _) in R['runs']})
    idx = 0 if metric == 'f1' else 1
    field = metric + ('_p5' if hybrid and P == 'P5' else '')
    tsuf = '#P5' if hybrid and P == 'P5' else ''
    unit = lambda k: k.split('/')[-1].replace('loto:', '')
    data = {}
    for m in models:
        try:
            data[m] = {unit(k): np.array([R['runs'][(k, m, s)][field] if hybrid else R['runs'][(k, m, s)][idx]
                                          for s in seeds]) for k in keys}
        except KeyError:
            pass
    for t in ('majority', 'topic', 'source', 'stratified'):
        try:
            data[t] = {unit(k): np.array([R['trivial'][(k + tsuf, s)][t][idx] for s in seeds]) for k in keys}
        except KeyError:
            pass
    return data, [unit(k) for k in keys]


def from_pheme_08(R):
    """RESULTS of notebook 08 (LOEO macro-F1 only; one trivial value per event) -> ({model: {event: array}}, events)."""
    data = {m: dict(per_event) for m, per_event in R['loeo'].items()}
    data['trivial'] = {ev: np.array([v]) for ev, v in R['trivial'].items()}
    return data, sorted(R['trivial'])


def _load(path):
    import os
    if not os.path.exists(path):
        print(f'\n[skipped] {path} not found')
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def report_e1(rows, B=B_DEFAULT):
    models = ['stratified', 'source', 'topic', 'zaman_mutlak', 'etkilesim', 'graf_meta', 'news_x',
              'goreli_hepsi', 'hepsi+zaman']
    for P in ('P3', 'P4', 'P5'):
        for metric in ('f1', 'auc'):
            data, units = from_rows(rows, lambda r: r['P'] == P and r['group'] == 'loto', 'split', 'model', metric)
            data = {m: {u.replace('loto:', ''): v for u, v in d.items()} for m, d in data.items()}
            table(data, [u.replace('loto:', '') for u in units], models, ['stratified', 'news_x'],
                  f'E1 metadata probe - {P} LOTO {metric}', B=B)


def report_all(results_dir, B=B_DEFAULT, e1_rows=None):
    """Pickles of notebooks 08 / 08 appendix 2 / 09 / 11 under Drive results/ -> topic / event CI tables."""
    R = _load(f'{results_dir}/09_mcfake_graph_classification.pkl')
    if R is not None:
        for P in ('P3', 'P4', 'P5'):
            for metric in ('f1', 'auc'):
                data, units = from_mcfake_results(R, P, 'loto', metric)
                table(data, units, ['stratified', 'source', "b'", 'b', 'c'], ["b'", 'stratified'],
                      f'09 MC-Fake {P} LOTO {metric}', B=B)
    R = _load(f'{results_dir}/11_mcfake_hybrid.pkl')
    if R is not None:
        for P in ('P3', 'P4', 'P5'):
            for metric in ('f1', 'auc'):
                data, units = from_mcfake_results(R, P, 'loto', metric, hybrid=True)
                table(data, units, ['stratified', 'source', "b'", 'H-yapi', 'H', 'H+DECOR', 'H+ET', 'H+ET+DECOR',
                                    'T', 'SGT'], ["b'", 'T', 'stratified'], f'11 MC-Fake hybrid {P} LOTO {metric}', B=B)
    rows = _load(f'{results_dir}/08_ek_path_a_probes.pkl')
    R = _load(f'{results_dir}/08_graph_classification.pkl')
    if R is not None:
        data, units = from_pheme_08(R)
        models = list(R['loeo']) + ['trivial']
        if rows is not None:  # stratified baseline of appendix 2: same LOEO splits, same seeds
            strat, _ = from_rows(rows, lambda r: r['P'] == 'loeo', 'grp', 'm', 'f1_4')
            data['stratified'] = strat['stratified']
            models.append('stratified')
        table(data, units, models, [models[0], 'stratified'], '08 PHEME LOEO 4-class macro-F1', B=B)
    if rows is not None:
        models = ['majority', 'stratified', 'kaynak_hesap_cogunlugu', 'zaman_mutlak', 'goreli_hepsi', 'metin_kNN']
        for metric in ('f1_4', 'f1_b', 'auc_b'):
            data, units = from_rows(rows, lambda r: r['P'] == 'loeo', 'grp', 'm', metric)
            table(data, units, [m for m in models if m in data] + [m for m in data if m not in models],
                  ['stratified', 'goreli_hepsi'], f'08 appendix 2 PHEME LOEO probe {metric}', B=B)
    if e1_rows is not None:
        rows = _load(e1_rows)
        if rows is not None:
            report_e1(rows, B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e1_rows', help='E1 rows (local: data/processed/mcfake/e1_meta_probe_rows.pkl)')
    ap.add_argument('--results_dir', help="Drive results/ directory (pickles of notebooks 08 / 09 / 11)")
    ap.add_argument('--B', type=int, default=B_DEFAULT)
    args = ap.parse_args()
    if args.results_dir:
        report_all(args.results_dir, args.B, args.e1_rows)
    elif args.e1_rows:
        report_e1(_load(args.e1_rows), args.B)


if __name__ == '__main__':
    main()

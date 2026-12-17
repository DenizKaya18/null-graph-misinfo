"""E11: Weibo (raw repost trees of Ma et al., 2016) - structure x time null test on another platform + time confounder.

Data: rumdect.zip (Dropbox, 607 MB, no API needed; the link in the Bi-GCN README). Weibo.txt lines are
'eid:<id> label:<0/1> <post ids>' (1 = rumour, "false information" reports of the Sina community management centre;
0 = non-rumour); Weibo/<eid>.json = list of posts, the first being the source; fields mid, parent (parent mid, 'None'
for the source), t (unix seconds), uid, user profile, text (repost text with the //@ chain removed). Edge = REPOST
(not a reply as in PHEME). A post whose parent is missing is attached to the source; order: from the root, the
earliest post on the frontier (as in E9 / E10).

Sample (800 events): 35.2% of reposts have a non-root parent, 0 are timed before their parent; median max. depth
rumour 6 / non-rumour 3. TIME CONFOUNDER: median source time 2015-11 for non-rumours, 2013-01 for rumours -> the
classes were collected in different periods; structural differences may also reflect changes of the platform over time.

Task: rumour (binary; no 4-class / veracity). Features:
  meta        log posts, log distinct uids, source account profile (log followers / friends / statuses, verified), the
              4 temporal features of E9 (the news_x counterpart)
  S / Z / J   E7's structure / time-multiset / structure x time groups; statik (static) S+Z; TS-Null; DP-Null; Z alone
  zaman_mutlak  absolute source posting time (the probe of Pelrine et al., 2021)
  metin       character 1-3-gram TF-IDF of the source text -> kNN (metin_kNN; no word segmentation needed for Chinese)
  kaynak_hesap_cogunlugu  (source-account majority)
Subsets: hepsi (all) / orta (medium) / derin (deep) (E9 definitions) + z_esl (time-matched: in every calendar month that
contains both classes, an equal number of events from each class, seed 0 -> within a month time carries no label)
+ z_der (z_esl and deep).
Protocols: random (stratified by label 70 / 30, 5 seeds) and 'loeo' = claim-cluster folds (components joined by source
text TF-IDF cosine >= --cos, 5 folds; reposts of the same rumour fall in the same fold).

Usage (local, CPU):
    python -m src.data.weibo_probe <rumdect.zip> --out results/e11_weibo.pkl [--max-events N]
    python -m src.models.pheme_deep_threads --report results/e11_weibo.pkl
"""

import argparse
import collections
import heapq
import json
import os
import pickle
import time
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.mcfake_null_models import dp_null, features as tree_features, ts_null
from src.data.twitter1516_probe import claim_folds
from src.models.pheme_deep_threads import (SUBSETS, auc_bin, depth_of, describe, f1m, hgb_splits, run_hgb,
                                           temporal_features)

MODELS = ['meta', 'Emp S+Z+J', 'statik S+Z', 'TS-Null', 'DP-Null', 'S', 'Z', 'J', 'meta+SZJ', 'meta+DP-Null',
          'zaman_mutlak']
# null-seed repetitions (--only-null): models that depend on the null tree + Emp (check: must not depend on the null seed)
NULL_MODELS = ['Emp S+Z+J', 'TS-Null', 'DP-Null', 'meta+SZJ', 'meta+DP-Null']
SUB_ORDER = ['hepsi', 'orta', 'derin', 'z_esl', 'z_der']


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def tree_of(posts):
    """List of posts (the first is the source) -> (parent [n], t [n] seconds after the source, statistics)."""
    st = collections.Counter()
    root = posts[0]['mid']
    t = {p['mid']: num(p['t']) for p in posts}
    children = collections.defaultdict(list)
    for p in posts[1:]:
        par = p.get('parent')
        if par not in t or par == p['mid']:
            st['parent_missing'] += 1
            par = root
        children[par].append(p['mid'])
    order, seen = [root], {root}
    heap = [(t[c], c) for c in children[root]]
    heapq.heapify(heap)
    while heap:
        _, u = heapq.heappop(heap)
        if u in seen:
            continue
        seen.add(u)
        order.append(u)
        for c in children[u]:
            heapq.heappush(heap, (t[c], c))
    rest = sorted((p['mid'] for p in posts if p['mid'] not in seen), key=lambda m: t[m])
    st['unreachable_to_root'] += len(rest)
    idx = {m: i for i, m in enumerate(order + rest)}
    par_of = {p['mid']: p.get('parent') for p in posts}
    parent = np.zeros(len(idx), dtype=np.int64)
    for m in order[1:]:
        q = par_of[m]
        parent[idx[m]] = idx[q] if q in idx and idx[q] < idx[m] else 0
    tt = np.array([t[m] - t[root] for m in order + rest], dtype=np.float64)
    st['time_inversions'] += int(sum(tt[v] < tt[parent[v]] for v in range(1, len(tt))))
    return parent, tt, st


def build(zip_path, null_seed=0, cos=0.5, max_events=0):
    z = zipfile.ZipFile(zip_path)
    lab = {}
    for line in z.read('Weibo.txt').decode('utf8').splitlines():
        f = line.split('\t')
        lab[f[0].split(':')[1]] = int(f[1].split(':')[1])
    ids = sorted(lab)
    if max_events:
        ids = sorted(np.random.default_rng(0).choice(ids, max_events, replace=False).tolist())
    rng = np.random.default_rng(null_seed)
    np.seterr(invalid='ignore')
    T = {'y4': np.array([lab[i] for i in ids], dtype=np.int64), 'ids': ids, 'stats': collections.Counter(),
         'trees': {}, 'feat': {v: [] for v in ('emp', 'ts', 'dp')}}
    meta, n_nodes, max_depth, src_uid, src_t, texts = [], [], [], [], [], []
    t0 = time.time()
    for k, i in enumerate(ids):
        posts = json.loads(z.read(f'Weibo/{i}.json'))
        parent, t, st = tree_of(posts)
        T['stats'].update(st)
        n = len(parent)
        d = depth_of(parent)
        n_nodes.append(n)
        max_depth.append(int(d.max()))
        s = posts[0]
        src_uid.append(s.get('uid'))
        src_t.append(num(s.get('t')))
        texts.append(s.get('original_text') or s.get('text') or '')
        prof = [np.log1p(num(s.get('followers_count'))), np.log1p(num(s.get('friends_count'))),
                np.log1p(num(s.get('statuses_count'))), float(str(s.get('verified')) == 'True')]
        deltas = sorted(x for x in t[1:] if x >= 0)
        meta.append([np.log1p(n - 1), np.log1p(len({p.get('uid') for p in posts}))] + prof + temporal_features(deltas))
        t_ts = ts_null(n, parent, t, rng)[1] if n > 1 else t
        p_dp, _ = dp_null(n, parent, t, rng)
        T['feat']['emp'].append(tree_features(n, parent, t))
        T['feat']['ts'].append(tree_features(n, parent, t_ts))
        T['feat']['dp'].append(tree_features(n, p_dp, t))
        if (k + 1) % 500 == 0:
            print(f'  {k + 1}/{len(ids)} events ({time.time() - t0:.0f} s)', flush=True)
    T['feat'] = {v: tuple(np.array([r[j] for r in rows], dtype=np.float64) for j in range(3))
                 for v, rows in T['feat'].items()}
    T['n_nodes'], T['max_depth'] = np.array(n_nodes), np.array(max_depth)
    T['src_uid'], T['t_abs'] = np.array(src_uid), np.array(src_t)
    y = T['y4']
    # time-matched: in every month that contains both classes, an equal number of events per class (seed 0) -> time carries no label
    month = np.floor(T['t_abs'] / (86400 * 30.44)).astype(np.int64)
    zrng = np.random.default_rng(0)
    zm = np.zeros(len(y), dtype=bool)
    T['z_months'] = 0
    for mo in np.unique(month):
        a, b = np.where((month == mo) & (y == 0))[0], np.where((month == mo) & (y == 1))[0]
        k = min(len(a), len(b))
        if k:
            zm[zrng.choice(a, k, replace=False)] = zm[zrng.choice(b, k, replace=False)] = True
            T['z_months'] += 1
    base = {s: (T['n_nodes'] >= a) & (T['max_depth'] >= b) for s, (a, b) in SUBSETS.items()}
    base['z_esl'], base['z_der'] = zm, zm & base['derin']
    T['subsets'] = {s: np.where(base[s])[0] for s in SUB_ORDER if base[s].sum() >= 20}
    T['TF'] = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), sublinear_tf=True, min_df=2).fit_transform(texts)
    T['event'], sizes = claim_folds(T['TF'], cos=cos)
    T['n_claims'], T['max_claim'] = len(sizes), max(sizes.values())
    (S_e, Z, J_e), (_, _, J_t), (S_d, _, J_d) = T['feat']['emp'], T['feat']['ts'], T['feat']['dp']
    M = np.array(meta, dtype=np.float64)
    T['X'] = {'meta': M, 'Emp S+Z+J': np.column_stack([S_e, Z, J_e]), 'statik S+Z': np.column_stack([S_e, Z]),
              'TS-Null': np.column_stack([S_e, Z, J_t]), 'DP-Null': np.column_stack([S_d, Z, J_d]),
              'S': S_e, 'Z': Z, 'J': J_e, 'meta+SZJ': np.column_stack([M, S_e, Z, J_e]),
              'meta+DP-Null': np.column_stack([M, S_d, Z, J_d]),
              'zaman_mutlak': ((T['t_abs'] - T['t_abs'].min()) / 86400.0)[:, None]}
    return T


def run_extra(T, seeds):
    """Source-account majority + source-text kNN on the rumour task (same rules as E10)."""
    rows, y, k = [], T['y4'], 2
    for sub, idx in T['subsets'].items():
        for P, grp, seed, tr, te in hgb_splits(idx, y, T['event'], seeds):
            base = {'stage': 'hgb', 'task': 'rumour', 'subset': sub, 'P': P, 'grp': grp, 'seed': seed, 'n_te': len(te)}
            acc = collections.defaultdict(list)
            for i in tr:
                acc[T['src_uid'][i]].append(y[i])
            pred = np.full(len(te), np.bincount(y[tr], minlength=k).argmax())
            score = np.full(len(te), y[tr].mean())
            seen = np.zeros(len(te), dtype=bool)
            for j, i in enumerate(te):
                g = acc.get(T['src_uid'][i])
                if g:
                    pred[j], score[j], seen[j] = np.bincount(g, minlength=k).argmax(), np.mean(g), True
            rows.append({**base, 'model': 'kaynak_hesap_cogunlugu', 'f1': f1m(y[te], pred, k),
                         'auc': auc_bin(y[te], score), 'gorulen': float(seen.mean())})
            Sim = (T['TF'][te] @ T['TF'][tr].T).toarray()
            kk = min(10, len(tr) - 1)
            part = np.argpartition(-Sim, kk, axis=1)[:, :kk]
            w = np.maximum(np.take_along_axis(Sim, part, axis=1), 0)
            nb = tr[part]
            pi = y[tr].mean()
            wf, wr = (w * (y[nb] == 1)).sum(1) / pi, (w * (y[nb] == 0)).sum(1) / (1 - pi)
            sc = np.where(wf + wr > 0, wf / np.maximum(wf + wr, 1e-12), 0.5)
            top = Sim.max(1)
            rows.append({**base, 'model': 'metin_kNN', 'f1': f1m(y[te], (sc > 0.5).astype(int), k), 'auc': auc_bin(y[te], sc),
                         'cos>=0.8': float((top >= 0.8).mean())})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zip', help='rumdect.zip')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--cos', type=float, default=0.5)
    ap.add_argument('--null-seed', type=int, default=0)
    ap.add_argument('--only-null', action='store_true', help='only NULL_MODELS, no extra probes (null-seed repetition)')
    ap.add_argument('--max-events', type=int, default=0, help='quick test: N random events')
    ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args()
    t0 = time.time()
    T = build(args.zip, args.null_seed, args.cos, args.max_events)
    import contextlib
    import datetime as dt
    import io
    buf = io.StringIO()
    day = lambda s: dt.datetime.fromtimestamp(s, dt.timezone.utc).strftime('%Y-%m-%d')
    with contextlib.redirect_stdout(buf):
        st, y = T['stats'], T['y4']
        nr = int((T['n_nodes'] - 1).sum())
        print(f'Weibo: {len(y)} events, {T["n_nodes"].sum()} posts | parent missing {st["parent_missing"] / max(nr, 1):.1%}, '
              f'timed before parent {st["time_inversions"]}')
        describe(T, tree_lines=False)
        for l in (0, 1):
            q = np.quantile(T['t_abs'][y == l], [0.1, 0.5, 0.9])
            print(f'label {l}: source time p10 / p50 / p90 {" / ".join(map(day, q))} | median max. depth '
                  f'{np.median(T["max_depth"][y == l]):.0f} | median posts {np.median(T["n_nodes"][y == l]):.0f}')
        zs = {k: len(T['subsets'].get(k, [])) for k in ('z_esl', 'z_der')}
        print(f'time-matched (balanced per month, {T["z_months"]} months containing both classes): '
              f'z_esl {zs["z_esl"]}, z_der {zs["z_der"]} (skipped if below 20)')
        print(f'claim clusters (character TF-IDF cos >= {args.cos}): {T["n_claims"]} components, largest {T["max_claim"]} | '
              f'distinct source accounts {len(set(T["src_uid"]))}')
        for f in sorted(set(T['event'])):
            m = T['event'] == f
            print(f'  {f}: n {m.sum()} | rumour {y[m].mean():.1%}')
    print(buf.getvalue(), flush=True)
    print(f'trees + features ready ({time.time() - t0:.0f} s)', flush=True)
    from src.models.pheme_deep_threads import report
    rows = run_hgb(T, range(args.seeds), NULL_MODELS if args.only_null else MODELS, tasks=['rumour']) + ([] if args.only_null else run_extra(T, range(args.seeds)))
    R = {'config': {'cos': args.cos, 'max_events': args.max_events}, 'describe': buf.getvalue(), 'done': {('hgb',)},
         'hgb_models': MODELS + ['kaynak_hesap_cogunlugu', 'metin_kNN'], 'ga_subsets': ('derin', 'z_esl', 'z_der'),
         'rows': rows}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(R, f)
    print(f'done: {(time.time() - t0) / 60:.1f} min | {args.out}')
    report(R, args.B)


if __name__ == '__main__':
    main()

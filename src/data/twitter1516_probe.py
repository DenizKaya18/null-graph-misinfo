"""E10: Twitter15 / Twitter16 (raw trees of Ma et al., 2017) - shortcut probes + the structure x time null tests of
E7 / E9 on a dataset with multi-level propagation structure.

Data: rumdetect2017.zip (Dropbox, no API needed; Bi-GCN / RvNN repository) -> rumor_detection_acl2017/twitter1{5,6}/
  label.txt          'label:source tweet ID' (non-rumor / true / false / unverified, balanced)
  source_tweets.txt  source tweet text (no text for the other tweets)
  tree/<id>.txt      "['uid', 'tweet ID', 'delay (min)']->[...]" edges; the first line is ROOT -> source
Node = (uid, tweet ID, delay) triple: retweets carry the source's tweet ID with the retweeting uid. Self-loops are
skipped, a second parent (second edge into the same triple) is ignored, nodes unreachable from the root are attached
to the root. Order: from the root, the earliest node on the frontier (as in E9). Labels are mapped to the PHEME order
(non-rumor -> 0, true -> 1, false -> 2, unverified -> 3), so E9's rumour / 4sinif (four-class) / veracity tasks apply
unchanged.

Features: "meta" instead of news_x (log nodes, log distinct uids, E9's 4 temporal features; no profile), E7's S / Z / J,
TS-Null / DP-Null. Shortcut probes: zaman_mutlak (Snowflake time from the source tweet ID; Pelrine et al., 2021),
kaynak_hesap_cogunlugu (source-account majority, root uid), metin_kNN (source text TF-IDF, same rules as the PHEME
text probe).

Protocols: random (stratified by label within the subset, 70 / 30, 5 seeds) and 'loeo' = 5 event-disjoint folds.
Events: column 2 of data/Twitter1x/Twitter1x_label_All.txt in the Bi-GCN repository (--events; Twitter15 298, Twitter16
182 events, EVERY EVENT HAS A SINGLE LABEL -> Ma et al. derived the source-tweet label from the event label). Events are
assigned to the lightest fold by size (independent of the seed). Fallback without --events: components joined by
source text TF-IDF cosine >= --cos (union-find; on Twitter15 1490 tweets -> 1270 components, weak grouping).
Additional oracle baseline: olay_cogunlugu (event majority: the label of an event seen in training; the ceiling of
event leakage under random splits).

Usage (local, CPU, ~minutes):
    python -m src.data.twitter1516_probe <rumor_detection_acl2017 dir> --dataset twitter15 --out results/e10_t15.pkl
    python -m src.models.pheme_deep_threads --report results/e10_t15.pkl
"""

import argparse
import collections
import heapq
import os
import pickle
import re
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.mcfake_null_models import dp_null, features as tree_features, ts_null
from src.data.mcfake_snowflake import snowflake_to_ms
from src.models.pheme_deep_threads import (HGB_TASKS, SUBSETS, auc_bin, depth_of, describe, f1m, hgb_splits,
                                           run_hgb, task_labels, temporal_features)

LABEL_MAP = {'non-rumor': 0, 'true': 1, 'false': 2, 'unverified': 3}
NODE = re.compile(r"\['([^']*)', '([^']*)', '([^']*)'\]")
MODELS = ['meta', 'Emp S+Z+J', 'statik S+Z', 'TS-Null', 'DP-Null', 'S', 'J', 'meta+SZJ', 'meta+DP-Null', 'zaman_mutlak']
# null-seed repetitions (--only-null): models that depend on the null tree + Emp (check: must not depend on the null seed)
NULL_MODELS = ['Emp S+Z+J', 'TS-Null', 'DP-Null', 'meta+SZJ', 'meta+DP-Null']


def read_tree(path):
    """-> (parent [n], t [n] seconds, list of uids, statistics); root = 0, in time-topological order."""
    st = collections.Counter()
    par, children, root = {}, collections.defaultdict(list), None
    with open(path, encoding='utf8') as f:
        for line in f:
            a, b = NODE.findall(line)
            if a[0] == 'ROOT':
                root = root or b
                continue
            if a == b:
                st['self_loop'] += 1
                continue
            if b in par or b == root:
                st['multi_parent'] += 1
                continue
            par[b] = a
            children[a].append(b)
    nodes = {root} | set(par) | set(par.values())
    t = {k: float(k[2]) * 60.0 for k in nodes}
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
    rest = sorted((k for k in nodes if k not in seen), key=lambda k: t[k])
    st['unreachable_to_root'] += len(rest)
    idx = {k: i for i, k in enumerate(order + rest)}
    n = len(idx)
    parent = np.zeros(n, dtype=np.int64)
    for k in order[1:]:
        parent[idx[k]] = idx[par[k]]
    tt = np.array([t[k] - t[root] for k in order + rest], dtype=np.float64)
    st['time_inversions'] += int(sum(tt[v] < tt[parent[v]] for v in range(1, n)))
    return parent, tt, [k[0] for k in order + rest], root, st


def clean(t):
    t = re.sub(r'https?://\S+|\bURL\b|@\w+|\bRT\b', ' ', (t or '').lower())
    return ' '.join(re.sub(r'[^\w#\s]', ' ', t).split())


def balanced_folds(groups, k=5):
    """Assign groups, largest first, to the lightest fold -> array of fold names."""
    sizes = collections.Counter(groups)
    load, fold_of = [0] * k, {}
    for c, s in sorted(sizes.items(), key=lambda x: (-x[1], str(x[0]))):
        f = int(np.argmin(load))
        fold_of[c] = f
        load[f] += s
    return np.array([f'katman{fold_of[c]}' for c in groups]), sizes


def claim_folds(TF, k=5, cos=0.5):
    """Join source texts with cosine >= cos (union-find) -> component folds."""
    return balanced_folds(claim_components(TF, cos), k)


def claim_components(TF, cos=0.5):
    """Join source texts with cosine >= cos (union-find) -> array of component ids."""
    S = (TF @ TF.T).tocoo()
    up = list(range(TF.shape[0]))

    def find(x):
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    for i, j, v in zip(S.row, S.col, S.data):
        if i < j and v >= cos:
            up[find(i)] = find(j)
    return np.array([find(i) for i in range(TF.shape[0])])


def build(root_dir, dataset, null_seed=0, cos=0.5, events_path=None):
    base = os.path.join(root_dir, dataset)
    lab = {}
    with open(os.path.join(base, 'label.txt')) as f:
        for line in f:
            l, i = line.strip().split(':')
            lab[i] = LABEL_MAP[l]
    text = {}
    with open(os.path.join(base, 'source_tweets.txt'), encoding='utf8') as f:
        for line in f:
            i, s = line.rstrip('\n').split('\t', 1)
            text[i] = s
    ids = sorted(lab)
    rng = np.random.default_rng(null_seed)
    np.seterr(invalid='ignore')
    T = {'y4': np.array([lab[i] for i in ids], dtype=np.int64), 'ids': ids, 'stats': collections.Counter(),
         'trees': {}, 'feat': {v: [] for v in ('emp', 'ts', 'dp')}}
    meta, n_nodes, max_depth, src_uid = [], [], [], []
    for i in ids:
        parent, t, uids, root, st = read_tree(os.path.join(base, 'tree', i + '.txt'))
        T['stats'].update(st)
        n = len(parent)
        d = depth_of(parent)
        n_nodes.append(n)
        max_depth.append(int(d.max()))
        src_uid.append(root[0])
        deltas = sorted(x for x in t[1:] if x >= 0)
        meta.append([np.log1p(n - 1), np.log1p(len(set(uids)))] + temporal_features(deltas))
        t_ts = ts_null(n, parent, t, rng)[1] if n > 1 else t
        p_dp, _ = dp_null(n, parent, t, rng)
        T['feat']['emp'].append(tree_features(n, parent, t))
        T['feat']['ts'].append(tree_features(n, parent, t_ts))
        T['feat']['dp'].append(tree_features(n, p_dp, t))
    T['feat'] = {v: tuple(np.array([r[k] for r in rows], dtype=np.float64) for k in range(3))
                 for v, rows in T['feat'].items()}
    T['n_nodes'], T['max_depth'] = np.array(n_nodes), np.array(max_depth)
    T['subsets'] = {s: np.where((T['n_nodes'] >= a) & (T['max_depth'] >= b))[0] for s, (a, b) in SUBSETS.items()}
    T['src_uid'] = np.array(src_uid)
    T['texts'] = [clean(text.get(i, '')) for i in ids]
    T['TF'] = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1).fit_transform(T['texts'])
    if events_path:
        with open(events_path) as f:
            ev = {r[2]: r[1] for r in (line.rstrip('\n').split('\t') for line in f)}
        T['ev_id'] = np.array([ev[i] for i in ids])
        T['event'], sizes = balanced_folds(T['ev_id'])
        T['group_kind'] = 'event'
    else:
        T['event'], sizes = claim_folds(T['TF'], cos=cos)
        T['group_kind'] = f'claim cluster (cos >= {cos})'
    T['n_claims'], T['max_claim'] = len(sizes), max(sizes.values())
    (S_e, Z, J_e), (_, _, J_t), (S_d, _, J_d) = T['feat']['emp'], T['feat']['ts'], T['feat']['dp']
    M = np.array(meta, dtype=np.float64)
    t_abs = np.array([snowflake_to_ms(int(i)) for i in ids], dtype=np.float64)
    T['X'] = {'meta': M, 'Emp S+Z+J': np.column_stack([S_e, Z, J_e]), 'statik S+Z': np.column_stack([S_e, Z]),
              'TS-Null': np.column_stack([S_e, Z, J_t]), 'DP-Null': np.column_stack([S_d, Z, J_d]),
              'S': S_e, 'J': J_e, 'meta+SZJ': np.column_stack([M, S_e, Z, J_e]),
              'meta+DP-Null': np.column_stack([M, S_d, Z, J_d]),
              'zaman_mutlak': ((t_abs - t_abs.min()) / 86400e3)[:, None]}
    T['t_abs'] = t_abs
    return T


def run_extra(T, seeds):
    """Shortcut probes without training / HGB: source-account majority, source-text kNN (same rules as the PHEME probe)."""
    rows = []
    for task in HGB_TASKS:
        y, k, ok = task_labels(T, task)
        yb = (T['y4'] != 0).astype(np.int64)
        for sub, sidx in T['subsets'].items():
            idx = np.intersect1d(sidx, ok)
            for P, grp, seed, tr, te in hgb_splits(idx, y, T['event'], seeds):
                base = {'stage': 'hgb', 'task': task, 'subset': sub, 'P': P, 'grp': grp, 'seed': seed, 'n_te': len(te)}
                # group majority: majority class of the account / event seen in training, share of class 1 (binary score)
                for name, group in (('kaynak_hesap_cogunlugu', T['src_uid']), ('olay_cogunlugu', T.get('ev_id'))):
                    if group is None:
                        continue
                    pred = np.full(len(te), np.bincount(y[tr], minlength=k).argmax())
                    score = np.full(len(te), (y[tr] == 1).mean())
                    acc = collections.defaultdict(list)
                    for i in tr:
                        acc[group[i]].append(y[i])
                    seen = np.zeros(len(te), dtype=bool)
                    for j, i in enumerate(te):
                        g = acc.get(group[i])
                        if g:
                            pred[j], score[j], seen[j] = np.bincount(g, minlength=k).argmax(), np.mean(np.array(g) == 1), True
                    rows.append({**base, 'model': name, 'f1': f1m(y[te], pred, k),
                                 'auc': auc_bin(y[te], score) if k == 2 else float('nan'), 'gorulen': float(seen.mean())})
                # kNN (k = 10, similarity-weighted, balanced by the class prior)
                Sim = (T['TF'][te] @ T['TF'][tr].T).toarray()
                kk = min(10, len(tr) - 1)
                part = np.argpartition(-Sim, kk, axis=1)[:, :10]
                w = np.maximum(np.take_along_axis(Sim, part, axis=1), 0)
                nb = tr[part]
                prior = np.maximum(np.bincount(y[tr], minlength=k) / len(tr), 1e-9)
                votes = np.stack([(w * (y[nb] == c)).sum(1) / prior[c] for c in range(k)], axis=1)
                tot = votes.sum(1)
                sc = np.where(tot > 0, votes[:, 1] / np.maximum(tot, 1e-12), 0.5) if k == 2 else None
                top = Sim.max(1)
                rows.append({**base, 'model': 'metin_kNN', 'f1': f1m(y[te], votes.argmax(1), k),
                             'auc': auc_bin(y[te], sc) if k == 2 else float('nan'),
                             'cos>=0.8': float((top >= 0.8).mean()), 'cos>=0.5': float((top >= 0.5).mean())})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root', help='rumor_detection_acl2017 directory')
    ap.add_argument('--dataset', default='twitter15', choices=['twitter15', 'twitter16'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--events', help='Bi-GCN Twitter1x_label_All.txt (event ID = column 2); otherwise claim clusters')
    ap.add_argument('--cos', type=float, default=0.5, help='without --events: claim-cluster threshold (TF-IDF cosine)')
    ap.add_argument('--null-seed', type=int, default=0)
    ap.add_argument('--only-null', action='store_true', help='only NULL_MODELS, no extra probes (null-seed repetition)')
    ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args()
    t0 = time.time()
    T = build(args.root, args.dataset, args.null_seed, args.cos, args.events)
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st = T['stats']
        print(f'{args.dataset}: self-loops {st["self_loop"]}, second parents {st["multi_parent"]}, attached to root '
              f'{st["unreachable_to_root"]}, timed before parent {st["time_inversions"]} nodes')
        print(f'{len(T["y4"])} trees, {T["n_nodes"].sum()} nodes')
        describe(T, tree_lines=False)
        days = (T['t_abs'].max() - T['t_abs'].min()) / 86400e3
        print(f'groups = {T["group_kind"]}: {T["n_claims"]}, largest {T["max_claim"]} source tweets | '
              f'distinct source accounts {len(set(T["src_uid"]))} | source time span {days:.0f} days')
        for f in sorted(set(T['event'])):
            m = T['event'] == f
            print(f'  {f}: n {m.sum()} | labels {np.bincount(T["y4"][m], minlength=4).tolist()}')
    print(buf.getvalue(), flush=True)
    R = {'config': {'dataset': args.dataset, 'cos': args.cos, 'events': bool(args.events)}, 'describe': buf.getvalue(), 'done': {('hgb',)},
         'hgb_models': MODELS + ['kaynak_hesap_cogunlugu', 'olay_cogunlugu', 'metin_kNN']}
    R['rows'] = run_hgb(T, range(args.seeds), NULL_MODELS if args.only_null else MODELS) + ([] if args.only_null else run_extra(T, range(args.seeds)))
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(R, f)
    print(f'done: {(time.time() - t0) / 60:.1f} min | {args.out}')
    from src.models.pheme_deep_threads import report
    report(R, args.B)


if __name__ == '__main__':
    main()

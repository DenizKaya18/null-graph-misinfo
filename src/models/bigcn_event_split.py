"""E12: Bi-GCN (Bian et al., 2020) + the PHEME GNN b on Twitter15 / Twitter16 / Weibo - the literature protocol
(random 5-fold CV) versus event-disjoint / claim-disjoint / time-matched splits and null graphs ("does the structural
gain reported in the literature survive event-disjoint splits and null graphs?").

Trees and node features come from the Bi-GCN repository (the same input as the literature):
data/Twitter15/data.TD_RvNN.vol_5000.txt (Twitter15 + Twitter16 combined, 3098 events; row = event, parent index, node
index, max. degree, max. length, 5000-word TF vector 'word:count') and data/Weibo/weibotree.txt(.zip) (event, parent,
node, vector; 4659 events). These RvNN trees are smaller than the raw trees (Twitter15 median 28 nodes) and carry NO
TIME. Node order: from the root, the smallest index on the frontier (on Twitter 16541 edges have a parent index larger
than the child's); --max-nodes (Weibo 500) keeps the first N nodes in this order (on Weibo the indices are already
topological -> the first 500 posts). Weibo vectors use the full vocabulary (~472k words) -> --vocab: the 5000 most
frequent words by node frequency. 138 events of weibotree are also missing from the Bi-GCN label file; the 4521 events
that match rumdect are used (Bi-GCN's label x tree intersection is 4527).

Labels, subsets, folds and meta come from the E10 / E11 builds (raw trees): subsets hepsi / orta / derin (all / medium /
deep; n and max. depth in the raw tree; on Weibo also z_esl / z_der), 'loeo' folds = Bi-GCN event IDs on Twitter
(balanced_folds), claim clusters on Weibo (source text character TF-IDF cos >= 0.5). meta = the meta features of
E10 / E11 (the news_x counterpart). Task: Twitter 4sinif (four-class, as in the literature), Weibo rumour.

Graph variants (fixed null_seed):
  emp       the Bi-GCN tree
  dp        DP-Null: node order + out-degrees fixed, parents re-drawn from earlier nodes
  perm      the TS-Null counterpart (the trees have no time): fixed topology, text vectors of non-root nodes shuffled
            within the tree (breaks the structure x content alignment)
  kenarsiz  (edgeless) no edges (in Bi-GCN only self-loops -> node MLP + root feature + mean pooling)
Models:
  bigcn_<v>  Bi-GCN as published: TD and BU branches, 2x GCNConv(5000 -> 64 -> 64), root feature enhancement (the root's
             raw vector into the 2nd layer, the root's 1st-layer output into the pooling), mean pooling,
             Linear(256 -> k); edge dropping 0.2 during training (TD / BU independent), dropout 0.5, Adam lr 5e-4
             (BU layers lr / 5), wd 1e-4, batch 128. Difference: Bi-GCN early-stops on the TEST set; here on a
             validation set held out from training.
  b_<v>      the PHEME b: 2x SAGEConv(64) (node = text vector + source flag + log depth) -> mean+max pooling ->
             concat with meta; weighted CE, Adam lr 2e-3, wd 5e-4
  b'         meta MLP (no structure and no text)
All with batch 128, at most --epochs; early stopping as in Bi-GCN with score = (acc + macro-F1) / 2, patience 10
(Bi-GCN does this on the test set, here on validation); weights of the best epoch.

Protocols (within a pool; on Weibo the pools are hepsi + z_esl):
  random  for every seed 5 folds stratified by label (Bi-GCN load5foldDataT), validation = 15% of training (stratified)
  loeo    fixed event / claim folds, validation = ~15% of the events / claim clusters in training (group-disjoint)
Rows {stage 'gnn', task, subset, P, grp, seed, model, acc, f1, auc, ver_f1, n_te}; auc = rumour AUC
(for 4sinif 1 - p(non-rumour)), ver_f1 = veracity macro-F1 on rumours (columns 1..3 of the 4sinif output). In the z_esl
pool the subset names are ze_hv / zd_hv. Report: src.models.pheme_deep_threads.report.

Usage:
    # 1) preparation (local, CPU; raw data + Bi-GCN files -> cache)
    python -m src.models.bigcn_event_split prep --dataset twitter15 --out data/processed/e12/t15.pkl
    python -m src.models.bigcn_event_split prep --dataset weibo --out data/processed/e12/weibo.pkl
    # 2) training (Colab GPU; resumable)
    python -m src.models.bigcn_event_split train data/processed/e12/t15.pkl --out results/15_t15.pkl [--seeds 3]
        [--models ...] [--pools hepsi z_esl] [--protocols random loeo] [--epochs 200] [--smoke N]
    python -m src.models.pheme_deep_threads --report results/15_t15.pkl
"""

import argparse
import collections
import copy
import heapq
import io
import os
import pickle
import time
import zipfile

import numpy as np
import scipy.sparse as sp

from src.data.mcfake_null_models import dp_null
from src.models.pheme_deep_threads import MIN_TEST, auc_bin, depth_of, f1m

VARIANTS = ['emp', 'kenarsiz', 'dp', 'perm']
# priority order: if a run is interrupted, the most informative models are finished first
MODELS = ['bigcn_emp', 'bigcn_kenarsiz', "b'", 'bigcn_dp', 'bigcn_perm', 'b_emp', 'b_kenarsiz', 'b_dp', 'b_perm']
PAIRS = [('bigcn_emp', 'bigcn_kenarsiz'), ('bigcn_emp', 'bigcn_dp'), ('bigcn_emp', 'bigcn_perm'), ('bigcn_emp', "b'"),
         ('b_emp', "b'"), ('b_emp', 'b_kenarsiz'), ('b_emp', 'b_dp'), ('b_emp', 'b_perm')]
KEYS = {'4sinif': (('acc', 'accuracy'), ('f1', 'macro-F1'), ('auc', 'rumour AUC'), ('ver_f1', 'veracity F1 (rumour)')),
        'rumour': (('acc', 'accuracy'), ('f1', 'macro-F1'), ('auc', 'rumour AUC'))}
DEFAULTS = {'twitter15': ('data/raw/bigcn/Twitter15/data.TD_RvNN.vol_5000.txt', 0),
            'twitter16': ('data/raw/bigcn/Twitter16/data.TD_RvNN.vol_5000.txt', 0),
            'weibo': ('data/raw/bigcn/Weibo/weibotree.txt.zip', 500)}


# --- preparation -----------------------------------------------------------------------------------------------

def bigcn_tree(rows, max_nodes=0):
    """Rows of one event ('parent\\tnode\\t...\\tvector') -> (parent [n], columns, values, row ptr, stats)."""
    st = collections.Counter()
    par, vec = {}, {}
    for r in rows:
        f = r.rstrip('\n').split('\t')
        c = int(f[1])
        par[c], vec[c] = (None if f[0] == 'None' else int(f[0])), f[-1]
    roots = [c for c, p in par.items() if p is None]
    assert len(roots) == 1, roots
    root = roots[0]
    children = collections.defaultdict(list)
    for c, p in par.items():
        if p is not None:
            children[p].append(c)
    order, seen, heap = [], set(), [root]
    while heap:  # from the root, the smallest index on the frontier
        u = heapq.heappop(heap)
        if u in seen:
            continue
        seen.add(u)
        order.append(u)
        for c in children[u]:
            heapq.heappush(heap, c)
    rest = sorted(c for c in par if c not in seen)  # parent not in the tree -> attach to the root
    st['unreachable_to_root'] += len(rest)
    order += rest
    if max_nodes and len(order) > max_nodes:
        st['truncated_trees'] += 1
        st['truncated_nodes'] += len(order) - max_nodes
        order = order[:max_nodes]
    idx = {c: i for i, c in enumerate(order)}
    parent = np.zeros(len(order), dtype=np.int64)
    for c in order[1:]:
        p = par[c]
        parent[idx[c]] = idx[p] if p in idx and idx[p] < idx[c] else 0
    st['parent_after_child'] += sum(1 for c in order if par[c] is not None and par[c] > c)
    cols, vals, ptr = [], [], [0]
    for c in order:
        for tok in vec[c].split():
            a, b = tok.split(':')
            cols.append(int(a))
            vals.append(float(b))
        ptr.append(len(cols))
    return parent, np.array(cols, dtype=np.int32), np.array(vals, dtype=np.float32), np.array(ptr), st


def read_bigcn(path, keep, max_nodes=0):
    """Bi-GCN tree file (.txt or single-file .zip; rows contiguous per event) -> {event: bigcn_tree}."""
    if path.endswith('.zip'):
        z = zipfile.ZipFile(path)
        f = io.TextIOWrapper(z.open(z.namelist()[0]), encoding='utf8')
    else:
        f = open(path, encoding='utf8')
    out, done, cur, rows = {}, set(), None, []
    with f:
        for line in f:
            eid, rest = line.split('\t', 1)
            if eid != cur:
                if cur in keep:
                    out[cur] = bigcn_tree(rows, max_nodes)
                assert eid not in done, f'{eid}: rows are not contiguous'
                done.add(eid)
                cur, rows = eid, []
            if eid in keep:
                rows.append(rest)
    if cur in keep:
        out[cur] = bigcn_tree(rows, max_nodes)
    return out


def prep(args):
    t0 = time.time()
    vol, max_nodes = DEFAULTS[args.dataset]
    vol = args.bigcn or vol
    max_nodes = args.max_nodes if args.max_nodes is not None else max_nodes
    if args.dataset == 'weibo':
        from src.data.twitter1516_probe import balanced_folds, claim_components
        from src.data.weibo_probe import build
        T = build(args.raw or 'data/raw/weibo/rumdect.zip', 0, 0.5, args.max_events)
        comp = claim_components(T['TF'], 0.5)
        assert (balanced_folds(comp)[0] == T['event']).all(), "claim folds differ from E11"
        task, group = 'rumour', comp
    else:
        from src.data.twitter1516_probe import build
        root = args.raw or 'data/raw/twitter1516/rumor_detection_acl2017'
        ev = f'data/raw/twitter1516/{args.dataset.capitalize()}_label_All.txt'
        T = build(root, args.dataset, 0, 0.5, ev)
        task, group = '4sinif', T['ev_id']
    print(f'E10 / E11 build done ({time.time() - t0:.0f} s)', flush=True)
    trees = read_bigcn(vol, set(T['ids']), max_nodes)
    keep = np.array([k for k, i in enumerate(T['ids']) if i in trees])
    ids = [T['ids'][k] for k in keep]
    st = collections.Counter()
    cols, vals, ptr, parents, n_nodes = [], [], [0], [], []
    for i in ids:
        parent, c, v, p, s = trees[i]
        st.update(s)
        parents.append(parent)
        n_nodes.append(len(parent))
        cols.append(c)
        vals.append(v)
        ptr.append(ptr[-1] + len(parent))
    rowptr = np.concatenate([[0], np.cumsum([len(c) for c in cols])])
    node_ptr = np.concatenate([trees[i][3][:-1] + rowptr[k] for k, i in enumerate(ids)] + [[rowptr[-1]]])
    cols, vals = np.concatenate(cols), np.concatenate(vals)
    X = sp.csr_matrix((vals, cols, node_ptr), shape=(ptr[-1], int(cols.max()) + 1))
    if X.shape[1] > args.vocab:  # Weibo vectors use the full vocabulary (~472k): the --vocab most frequent words by node frequency
        df = np.bincount(X.indices, minlength=X.shape[1])
        top = np.sort(np.argsort(-df, kind='stable')[:args.vocab])
        st['vocab_dropped_nnz'] = int(X.nnz - df[top].sum())
        X = X[:, top].tocsr()
    y = T['y4'][keep]
    if args.dataset == 'weibo':  # do the Bi-GCN label file and the raw data (rumdect Weibo.txt) agree?
        with open(os.path.join(os.path.dirname(vol), 'weibo_id_label.txt')) as f:
            lab = dict(line.split() for line in f)
        assert all(int(lab[i]) == y[k] for k, i in enumerate(ids)), 'Weibo labels do not match'
    pos = -np.ones(len(T['ids']), dtype=np.int64)
    pos[keep] = np.arange(len(keep))
    C = {'dataset': args.dataset, 'task': task, 'k': 4 if task == '4sinif' else 2, 'ids': ids, 'y': y,
         'meta': T['X']['meta'][keep].astype(np.float32), 'fold': T['event'][keep], 'group': np.asarray(group)[keep],
         'subsets': {s: pos[idx][pos[idx] >= 0] for s, idx in T['subsets'].items()},
         'X': X, 'ptr': np.array(ptr), 'parent': np.concatenate(parents), 'stats': st, 'max_nodes': max_nodes}
    n_nodes = np.array(n_nodes)
    buf = io.StringIO()
    print(f'{args.dataset}: {len(ids)} / {len(T["ids"])} events in the Bi-GCN file | {X.shape[0]} nodes, vocabulary {X.shape[1]}, '
          f'nnz {X.nnz} | median nodes {np.median(n_nodes):.0f}, max. {n_nodes.max()} | ' + ', '.join(f'{k} {v}' for k, v in sorted(st.items())),
          file=buf)
    print(f'labels: {np.bincount(y).tolist()} | task {task}', file=buf)
    print('subsets (raw tree): ' + ', '.join(f'{s} {len(v)}' for s, v in C['subsets'].items()), file=buf)
    for f in sorted(set(C['fold'])):
        m = C['fold'] == f
        print(f'  {f}: n {m.sum()} | groups {len(set(C["group"][m]))} | labels {np.bincount(y[m], minlength=C["k"]).tolist()}', file=buf)
    C['describe'] = buf.getvalue()
    print(C['describe'])
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(C, f, protocol=4)
    print(f'done: {(time.time() - t0) / 60:.1f} min | {args.out} ({os.path.getsize(args.out) / 2 ** 20:.0f} MB)')


# --- splits ------------------------------------------------------------------------------------------------------

def stratified_val(trva, y, rng, frac=0.15):
    va = []
    for c in np.unique(y[trva]):
        ii = trva[y[trva] == c].copy()
        rng.shuffle(ii)
        va.append(ii[:int(round(frac * len(ii)))])
    va = np.sort(np.concatenate(va))
    return np.setdiff1d(trva, va), va


def group_val(trva, group, rng, frac=0.15):
    g = np.unique(group[trva])
    rng.shuffle(g)
    sizes = collections.Counter(group[trva])
    take, n = [], 0
    for x in g:
        if n >= frac * len(trva):
            break
        take.append(x)
        n += sizes[x]
    m = np.isin(group[trva], take)
    return trva[~m], trva[m]


def specs(C, pools, protocols, seeds):
    y = C['y']
    for pool in pools:
        pidx = np.arange(len(y)) if pool == 'hepsi' else np.sort(C['subsets'][pool])
        for seed in seeds:
            rng = np.random.default_rng(seed)
            if 'random' in protocols:  # Bi-GCN load5foldDataT: every class is shuffled and split into 5
                fold = np.zeros(len(y), dtype=np.int64)
                for c in np.unique(y[pidx]):
                    ii = pidx[y[pidx] == c].copy()
                    rng.shuffle(ii)
                    for f, part in enumerate(np.array_split(ii, 5)):
                        fold[part] = f
                for f in range(5):
                    te = pidx[fold[pidx] == f]
                    yield pool, 'random', f'r{f}', seed, (*stratified_val(pidx[fold[pidx] != f], y, rng), te)
            if 'loeo' in protocols:
                for f in sorted(set(C['fold'][pidx])):
                    m = C['fold'][pidx] == f
                    if m.sum() < MIN_TEST:
                        continue
                    yield pool, 'loeo', f, seed, (*group_val(pidx[~m], C['group'], rng), pidx[m])


def eval_subsets(C, pool, te):
    if pool == 'hepsi':
        return {s: np.intersect1d(te, idx) for s, idx in C['subsets'].items()}
    return {'ze_hv': te, 'zd_hv': np.intersect1d(te, C['subsets'].get('z_der', []))}


# --- graphs and batches ------------------------------------------------------------------------------------------

def ranges(starts, lens):
    off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    return np.arange(lens.sum()) - np.repeat(off, lens) + np.repeat(starts, lens)


class Graphs:
    """One graph variant: global edges (child, parent), row permutation (perm), depth."""

    def __init__(self, C, variant, null_seed=0):
        rng = np.random.default_rng(null_seed)
        ptr, P = C['ptr'], C['parent']
        self.C, self.ptr, self.n = C, ptr, np.diff(ptr)
        self.row = np.arange(ptr[-1])
        par, depth = [], []
        for g in range(len(self.n)):
            a, n = ptr[g], self.n[g]
            p = P[a:a + n]
            if variant == 'dp':
                p = dp_null(n, p, None, rng)[0]
            elif variant == 'perm' and n > 2:
                self.row[a + 1:a + n] = a + 1 + rng.permutation(n - 1)
            par.append(p[1:] + a)
            depth.append(depth_of(p))
        self.depth = np.concatenate(depth)
        if variant == 'kenarsiz':
            self.eptr = np.zeros(len(ptr), dtype=np.int64)
            self.child = self.parent = np.zeros(0, dtype=np.int64)
        else:
            self.eptr = np.concatenate([[0], np.cumsum(self.n - 1)])
            self.child = ranges(ptr[:-1] + 1, self.n - 1)
            self.parent = np.concatenate(par)

    def batch(self, gs, device, root_rows=False):
        import torch
        n = self.n[gs]
        off = np.concatenate([[0], np.cumsum(n)[:-1]])
        node = ranges(self.ptr[gs], n)
        gid = np.repeat(np.arange(len(gs)), n)
        ne = self.eptr[gs + 1] - self.eptr[gs]
        e = ranges(self.eptr[gs], ne)
        shift = np.repeat(off - self.ptr[gs], ne)

        def sparse(m):
            m = m.tocoo()
            return torch.sparse_coo_tensor(np.vstack([m.row, m.col]), m.data, m.shape, dtype=torch.float).coalesce().to(device)

        t = lambda a, dt=torch.long: torch.as_tensor(a, dtype=dt, device=device)
        B = {'X': sparse(self.C['X'][self.row[node]]), 'child': t(self.child[e] + shift), 'parent': t(self.parent[e] + shift),
             'batch': t(gid), 'root': t(off), 'n': int(n.sum()), 'g': len(gs), 'y': t(self.C['y'][gs]),
             'meta': t(self.C['meta'][gs], torch.float),
             'extra': t(np.column_stack([np.isin(np.arange(n.sum()), off), np.log1p(self.depth[node])]), torch.float)}
        if root_rows:  # Bi-GCN: every node gets the raw vector of its tree's root
            B['Xr'] = sparse(self.C['X'][self.ptr[gs][gid]])
        return B


# --- models ------------------------------------------------------------------------------------------------------

def build_models(din, gx_dim, k):
    import torch
    import torch.nn.functional as F
    from torch import nn

    def gcn_prop(h, src, dst, n):
        # PyG GCNConv (add_self_loops, normalize): deg = in-degree of the target + 1, norm = d^-1/2[source] d^-1/2[target]
        deg = torch.ones(n, device=h.device).index_add_(0, dst, torch.ones(len(dst), device=h.device))
        dis = deg.pow(-0.5)
        out = h * (dis * dis)[:, None]
        return out.index_add_(0, dst, h[src] * (dis[src] * dis[dst])[:, None])

    def mean_pool(x, batch, g):
        s = torch.zeros(g, x.shape[1], device=x.device).index_add_(0, batch, x)
        return s / torch.bincount(batch, minlength=g).clamp(min=1)[:, None].float()

    def glorot(*shape):
        w = torch.empty(*shape)
        nn.init.xavier_uniform_(w)
        return nn.Parameter(w)

    class Branch(nn.Module):
        """Bi-GCN's TDrumorGCN / BUrumorGCN (edge direction given from outside)."""

        def __init__(self, hid=64, out=64):
            super().__init__()
            self.W1, self.b1 = glorot(din, hid), nn.Parameter(torch.zeros(hid))
            self.W2, self.b2 = glorot(hid + din, out), nn.Parameter(torch.zeros(out))  # GCNConv(hid + in, out)
            self.hid = hid

        def forward(self, B, src, dst):
            n = B['n']
            h1 = gcn_prop(torch.sparse.mm(B['X'], self.W1), src, dst, n) + self.b1
            a = F.dropout(F.relu(h1), training=self.training)
            xr = B['Xr']
            if self.training:  # dropout(cat(h, raw root)) -> the raw part is sparse, the same dropout on its values
                v = xr.values()
                xr = torch.sparse_coo_tensor(xr.indices(), v * (torch.rand_like(v) >= 0.5) * 2.0, xr.shape)
            z = a @ self.W2[:self.hid] + torch.sparse.mm(xr, self.W2[self.hid:])
            h = F.relu(gcn_prop(z, src, dst, n) + self.b2)
            h = torch.cat([h, h1[B['root'][B['batch']]]], 1)
            return mean_pool(h, B['batch'], B['g'])

    class BiGCN(nn.Module):
        def __init__(self, drop=0.2):
            super().__init__()
            self.TD, self.BU, self.drop = Branch(), Branch(), drop
            self.fc = nn.Linear((64 + 64) * 2, k)

        def forward(self, B):
            p, c = B['parent'], B['child']
            keep = lambda: (torch.rand(len(p), device=p.device) >= self.drop) if self.training else slice(None)
            m1, m2 = keep(), keep()
            return self.fc(torch.cat([self.TD(B, p[m1], c[m1]), self.BU(B, c[m2], p[m2])], 1))

    class SAGE(nn.Module):
        """PyG SAGEConv (mean): lin_l(mean neighbour) + lin_r(x); for sparse input the linear map is applied first."""

        def __init__(self, d, hid, sparse_in):
            super().__init__()
            self.l, self.r, self.sparse_in = nn.Linear(d, hid), nn.Linear(d, hid, bias=False), sparse_in

        def lin(self, layer, x):
            if not self.sparse_in:
                return F.linear(x, layer.weight, layer.bias)
            X, extra = x
            w = layer.weight.t()
            out = torch.sparse.mm(X, w[:din]) + extra @ w[din:]
            return out + layer.bias if layer.bias is not None else out

        def forward(self, x, src, dst, n):
            hl = self.lin(self.l, x) - self.l.bias
            agg = torch.zeros(n, hl.shape[1], device=hl.device).index_add_(0, dst, hl[src])
            deg = torch.zeros(n, device=hl.device).index_add_(0, dst, torch.ones(len(dst), device=hl.device))
            return agg / deg.clamp(min=1)[:, None] + self.l.bias + self.lin(self.r, x)

    class B08(nn.Module):
        """The PHEME ThreadGraphClassifier: 2x SAGEConv(64) -> mean+max -> concat meta -> Linear -> Linear."""

        def __init__(self, hid=64, dropout=0.3):
            super().__init__()
            self.c1, self.c2, self.dropout = SAGE(din + 2, hid, True), SAGE(hid, hid, False), dropout
            self.hidden, self.lin = nn.Linear(2 * hid + gx_dim, hid), nn.Linear(hid, k)

        def forward(self, B):
            src = torch.cat([B['child'], B['parent']])
            dst = torch.cat([B['parent'], B['child']])
            x = F.dropout(F.relu(self.c1((B['X'], B['extra']), src, dst, B['n'])), self.dropout, self.training)
            x = F.dropout(F.relu(self.c2(x, src, dst, B['n'])), self.dropout, self.training)
            idx = B['batch'][:, None].expand_as(x)
            mx = torch.zeros(B['g'], x.shape[1], device=x.device).scatter_reduce_(0, idx, x, 'amax', include_self=False)
            g = torch.cat([mean_pool(x, B['batch'], B['g']), mx, B['meta']], 1)
            return self.lin(F.dropout(F.relu(self.hidden(g)), self.dropout, self.training))

    class MLP(nn.Module):
        """The PHEME MLPBaseline (b')."""

        def __init__(self, hid=64, dropout=0.3):
            super().__init__()
            self.l1, self.l2, self.lin, self.dropout = nn.Linear(gx_dim, hid), nn.Linear(hid, hid), nn.Linear(hid, k), dropout

        def forward(self, B):
            h = F.dropout(F.relu(self.l1(B['meta'])), self.dropout, self.training)
            return self.lin(F.dropout(F.relu(self.l2(h)), self.dropout, self.training))

    return {'bigcn': BiGCN, 'b': B08, "b'": MLP}


# --- training -----------------------------------------------------------------------------------------------------

def train_eval(model_name, G, C, tr, va, te, seed, args, device, M):
    import torch
    import torch.nn.functional as F

    kind = model_name.split('_', 1)[0]
    k = C['k']
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if kind == 'bigcn':
        model = M['bigcn']().to(device)
        bu = list(model.BU.parameters())
        opt = torch.optim.Adam([{'params': [p for p in model.parameters() if all(p is not q for q in bu)]},
                                {'params': bu, 'lr': 5e-4 / 5}], lr=5e-4, weight_decay=1e-4)
        w = None
    else:
        model = M[kind]().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=5e-4)
        counts = np.maximum(np.bincount(C['y'][tr], minlength=k), 1)
        w = torch.tensor(counts.sum() / (k * counts), dtype=torch.float, device=device)
    rr = kind == 'bigcn'
    bs = args.batch
    chunks = lambda idx: [idx[i:i + bs] for i in range(0, len(idx), bs)]
    va_b = [G.batch(c, device, rr) for c in chunks(va)]

    def predict(batches):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(B) for B in batches])

    # Bi-GCN EarlyStopping (original code): TEST loss, patience 10 -> here (acc + macro-F1) / 2 on validation (see bigcn_orig_es)
    best, best_state, wait, ep = -1.0, None, 0, 0
    yv = C['y'][va]
    for ep in range(args.epochs):
        model.train()
        for c in chunks(rng.permutation(tr)):
            B = G.batch(np.sort(c), device, rr)
            opt.zero_grad()
            F.cross_entropy(model(B), B['y'], weight=w).backward()
            opt.step()
        pv = predict(va_b).argmax(1).cpu().numpy()
        score = ((pv == yv).mean() + f1m(yv, pv, k)) / 2
        if score > best:
            best, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(best_state)
    return torch.softmax(predict([G.batch(c, device, rr) for c in chunks(te)]), 1).cpu().numpy(), ep + 1


def load_cache(path, smoke=0):
    with open(path, 'rb') as f:
        C = pickle.load(f)
    if smoke:  # quick test: N random events
        keep = np.sort(np.random.default_rng(0).choice(len(C['y']), smoke, replace=False))
        rows = ranges(C['ptr'][keep], np.diff(C['ptr'])[keep])
        pos = -np.ones(len(C['y']), dtype=np.int64)
        pos[keep] = np.arange(len(keep))
        C.update(y=C['y'][keep], meta=C['meta'][keep], fold=C['fold'][keep], group=C['group'][keep], X=C['X'][rows],
                 parent=C['parent'][rows], ptr=np.concatenate([[0], np.cumsum(np.diff(C['ptr'])[keep])]),
                 subsets={s: pos[v][pos[v] >= 0] for s, v in C['subsets'].items()})
    return C


def train(args):
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    C = load_cache(args.cache, args.smoke)
    print(C['describe'])
    pools = [p for p in args.pools if p == 'hepsi' or p in C['subsets']]
    task, k = C['task'], C['k']
    config = {'dataset': C['dataset'], 'epochs': args.epochs, 'patience': args.patience, 'batch': args.batch,
              'null_seed': args.null_seed, 'smoke': args.smoke, 'n': len(C['y'])}
    if os.path.exists(args.out):
        with open(args.out, 'rb') as f:
            R = pickle.load(f)
        assert R['config'] == config, f"{args.out} was saved with different settings: {R['config']} != {config}"
        print(f"previous results: {len(R['done'])} runs")
    else:
        R = {'config': config, 'rows': [], 'done': set()}
    R.update(describe=C['describe'], gnn_models=MODELS, gnn_pairs=PAIRS, gnn_keys=KEYS,
             ga_subsets=('hepsi', 'derin') + (('z_esl', 'ze_hv') if 'z_esl' in pools else ()))

    def save():
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out + '.tmp', 'wb') as f:
            pickle.dump(R, f)
        os.replace(args.out + '.tmp', args.out)

    M = build_models(C['X'].shape[1], C['meta'].shape[1], k)
    graphs = {}
    S = list(specs(C, pools, args.protocols, range(args.seeds)))
    print(f'E12: device {device} | {len(S)} splits x {len(args.models)} models | pools {pools}', flush=True)
    y = C['y']
    for model_name in args.models:  # model loop outermost: an interrupted run has the priority models done
        v = 'emp' if model_name == "b'" else model_name.split('_', 1)[1]
        if v not in graphs:
            graphs[v] = Graphs(C, v, args.null_seed)
        for pool, P, grp, seed, (tr, va, te) in S:
            key = (pool, P, grp, seed, model_name)
            if key in R['done']:
                continue
            t1 = time.time()
            prob, eps = train_eval(model_name, graphs[v], C, tr, va, te, seed, args, device, M)
            pr = np.zeros((len(y), k))
            pr[te] = prob
            score = pr[:, 1] if k == 2 else 1.0 - pr[:, 0]
            msg = []
            for sub, m in eval_subsets(C, pool, te).items():
                if len(m) < MIN_TEST:
                    continue
                pred = pr[m].argmax(1)
                row = {'stage': 'gnn', 'task': task, 'subset': sub, 'P': P, 'grp': grp, 'seed': seed, 'model': model_name,
                       'acc': float((pred == y[m]).mean()), 'f1': f1m(y[m], pred, k),
                       'auc': auc_bin((y[m] != 0).astype(int), score[m]), 'n_te': len(m), 'epochs': eps}
                if k == 4:
                    r = m[y[m] != 0]
                    row['ver_f1'] = f1m(y[r] - 1, pr[r, 1:].argmax(1), 3) if len(r) >= MIN_TEST else float('nan')
                R['rows'].append(row)
                msg.append(f'{sub} acc {row["acc"]:.3f} F1 {row["f1"]:.3f}')
            R['done'].add(key)
            save()
            print(f'  [{model_name:14s} {pool}/{P}/{grp:8s} s{seed}] ' + ' | '.join(msg[:3])
                  + f' ({eps} ep, {time.time() - t1:.0f} s) | total {(time.time() - t0) / 60:.0f} min', flush=True)
    save()
    print(f'done: {(time.time() - t0) / 60:.1f} min | {args.out}')
    from src.models.pheme_deep_threads import report
    report(R, args.B)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep', help='raw data + Bi-GCN files -> cache (local, CPU)')
    p.add_argument('--dataset', required=True, choices=list(DEFAULTS))
    p.add_argument('--out', required=True)
    p.add_argument('--bigcn', help='Bi-GCN tree file (default data/raw/bigcn/...)')
    p.add_argument('--raw', help='Twitter: rumor_detection_acl2017 directory | Weibo: rumdect.zip')
    p.add_argument('--max-nodes', type=int, help='max. nodes per tree (default Weibo 500, Twitter unlimited)')
    p.add_argument('--max-events', type=int, default=0, help='Weibo quick test: N random events')
    p.add_argument('--vocab', type=int, default=5000, help='if the vocabulary is larger, the N most frequent words (Weibo)')
    t = sub.add_parser('train', help='cache -> training (GPU)')
    t.add_argument('cache')
    t.add_argument('--out', required=True)
    t.add_argument('--seeds', type=int, default=3)
    t.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    t.add_argument('--pools', nargs='+', default=['hepsi', 'z_esl'], choices=['hepsi', 'z_esl'])
    t.add_argument('--protocols', nargs='+', default=['random', 'loeo'], choices=['random', 'loeo'])
    t.add_argument('--epochs', type=int, default=200)
    t.add_argument('--patience', type=int, default=10)
    t.add_argument('--batch', type=int, default=128)
    t.add_argument('--null-seed', type=int, default=0)
    t.add_argument('--smoke', type=int, default=0, help='quick test: N random events')
    t.add_argument('--B', type=int, default=10000)
    args = ap.parse_args()
    prep(args) if args.cmd == 'prep' else train(args)


if __name__ == '__main__':
    main()

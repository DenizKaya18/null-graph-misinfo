"""GNN rewiring: training the MC-Fake propagation GNN (model b) on null graphs (E8).

Question: what does b (the propagation-tree GNN) learn from the real tree? E7 asked the same question with
hand-crafted features (HGB): the structure x time interaction is ~0. A natural objection: "the GNN may learn structure
that the features miss." Here the GNN, the training loop and the splits are the same; only the graph changes. If
real tree ~ null tree, the information the GNN uses is not structure but the multiset of node features (+ news_x).

Graph variants (per article; null trees seeded and drawn once; E7's ts_null / dp_null functions):
  emp        the real truncated tree (identical to the original b)
  ts         TS-Null: fixed topology, times in a random topological order -> the node dt feature is shuffled,
             depth and edges unchanged
  dp         DP-Null: fixed times, parents re-drawn with out-degrees preserved -> edges and the depth feature
             change (depth recomputed from the new tree); post type unchanged
  kenarsiz   (edgeless) no edges, node features from the real tree (including depth) -> only the contribution of
             message passing; SAGEConv without neighbours = per-node MLP, the model reduces to DeepSets

Models (copy of the original b, no GRL):
  b'          news_x MLP (reference)
  b_<graph>   GraphClassifier: 2x SAGEConv(64) -> mean+max pool -> concat with news_x -> Linear(64) -> 2 classes
  g_<graph>   the same GNN WITHOUT news_x (graph branch only; since b - b' <= 0, the graph branch's own signal)

E8b (why is g at chance? separate --out, e.g. results/13b_sizeaware.pkl):
  h_emp       E7's hand-crafted S+Z+J features (real tree) -> the same MLP, the same training loop. Does this loop
              also reach HGB's 0.67? (If not, g's problem is training, not the architecture.)
  gn_<graph>  g + a graph-level input log(number of posts) (standardised): mean/max pooling is size-independent,
              and the number of posts is E1's strongest relative signal. If gn_emp ~ h_emp, size was missing and the
              rewiring comparison (gn_emp vs gn_dp / gn_ts / gn_kenarsiz) is no longer chance vs chance.

Protocols: P1 / P2 (random) and P3 / P4 LOTO (5 topics). P5 = the trained P4 model on the prior-matched test subset
(the training / val sets of P5 are identical to P4's with the same seed; no separate training needed).
No PSIN. Trivial baselines (stratified, source, topic) in the same rows.

Result rows {P, group, split, seed, model, f1, auc} -> topic CIs with cluster_bootstrap.from_rows. The --out pickle
is written after every (split, seed, model) run; rerunning skips finished runs.

Usage (torch + torch_geometric + sklearn; Colab GPU):
    python -m src.models.mcfake_rewired_gnn data/processed/mcfake/graphs.pkl --out results/13_rewired.pkl
        [--seeds 5] [--epochs 200] [--models b' b_emp b_dp ...] [--protocols P1 P3 P4] [--smoke-news N]
    python -m src.models.mcfake_rewired_gnn --report results/13_rewired.pkl
"""

import argparse
import collections
import os
import pickle
import statistics as S
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch_geometric.nn import SAGEConv, global_max_pool, global_mean_pool

from src.data.mcfake_meta_probe import Splits
from src.data.mcfake_null_models import dp_null, features as e7_features, ts_null

VARIANTS = ["emp", "ts", "dp", "kenarsiz"]
# priority order: if a run is interrupted, the most informative models are finished first
ALL_MODELS = ["b'", "b_emp", "b_dp", "b_kenarsiz", "b_ts", "g_emp", "g_dp", "g_kenarsiz", "g_ts"]
E8B_MODELS = ["h_emp", "gn_emp", "gn_dp", "gn_ts", "gn_kenarsiz"]
PROTOCOLS = ["P1", "P2", "P3", "P4"]
TRIVIALS = ["stratified", "source", "topic"]
CACHE_VERSION = 1


# --- null graphs ----------------------------------------------------------------------------------

def build_variants(D, seed=0):
    """graphs.pkl -> {variant: (edge_src, edge_dst, edge_ptr, dt, depth)} (local indices, graphs.pkl format)."""
    G = D.G
    pp = np.frombuffer(G["post_ptr"], dtype=np.int64)
    ep = np.frombuffer(G["edge_ptr"], dtype=np.int64)
    dt = np.frombuffer(G["post_dt"], dtype=np.float32).astype(np.float64)
    depth = np.frombuffer(G["post_depth"], dtype=np.int32).astype(np.int64)
    src = np.frombuffer(G["edge_src"], dtype=np.int32).astype(np.int64)
    dst = np.frombuffer(G["edge_dst"], dtype=np.int32).astype(np.int64)
    assert (np.diff(ep) == np.diff(pp) - 1).all(), "every non-root node must have exactly one parent"
    rng = np.random.default_rng(seed)
    ts_dt, dp_src, dp_depth = dt.copy(), np.empty_like(src), depth.copy()
    for k in range(D.n):
        a, b, ea, eb = pp[k], pp[k + 1], ep[k], ep[k + 1]
        n = b - a
        t = dt[a:b]
        parent = np.zeros(n, dtype=np.int64)
        parent[dst[ea:eb]] = src[ea:eb]
        _, t2 = ts_null(n, parent, t, rng)
        ts_dt[a:b] = t2
        p2, _ = dp_null(n, parent, t, rng)
        # edge order = original dst order (edge order does not matter for the GNN; kept for the same format)
        dp_src[ea:eb] = p2[dst[ea:eb]]
        d2 = np.zeros(n, dtype=np.int64)
        for v in range(1, n):  # the parent always comes first
            d2[v] = d2[p2[v]] + 1
        dp_depth[a:b] = d2
    empty_ptr = np.zeros_like(ep)
    none = np.zeros(0, dtype=np.int64)
    return {"emp": (src, dst, ep, dt, depth), "ts": (src, dst, ep, ts_dt, depth),
            "dp": (dp_src, dst, ep, dt, dp_depth), "kenarsiz": (none, none, empty_ptr, dt, depth)}


def check_variants(V, D):
    src, dst, ep, dt, depth = V["emp"]
    assert np.array_equal(np.sort(V["ts"][3]), np.sort(dt)), "TS-Null must preserve the time multiset"
    pp = np.frombuffer(D.G["post_ptr"], dtype=np.int64)
    # are out-degrees preserved (per article, 200 random articles)
    for k in np.random.default_rng(0).choice(D.n, min(200, D.n), replace=False):
        ea, eb = ep[k], ep[k + 1]
        n = pp[k + 1] - pp[k]
        assert np.array_equal(np.bincount(src[ea:eb], minlength=n), np.bincount(V["dp"][0][ea:eb], minlength=n)), k
        assert (V["dp"][0][ea:eb] < dst[ea:eb]).all(), "DP-Null: the parent must precede the child"
    changed = (V["dp"][0] != src).mean()
    d_changed = (V["dp"][4] != depth).mean()
    print(f"DP-Null: parent changed for {changed:.1%} of edges, depth for {d_changed:.1%} of nodes | "
          f"TS-Null: time changed for {(V['ts'][3] != dt).mean():.1%} of nodes")


def load_variants(D, cache_path, seed=0):
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            c = pickle.load(f)
        if c.get("version") == CACHE_VERSION and c.get("n") == D.n and c.get("seed") == seed:
            print(f"null graphs from cache: {cache_path}")
            return c["V"]
    t0 = time.time()
    V = build_variants(D, seed)
    print(f"null graphs generated ({time.time() - t0:.0f} s)")
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path + ".tmp", "wb") as f:
            pickle.dump({"version": CACHE_VERSION, "n": D.n, "seed": seed, "V": V}, f, protocol=4)
        os.replace(cache_path + ".tmp", cache_path)
    return V


def standardize(X):
    """Label-free, over all articles; NaN -> 0 (= mean) + missingness flag (each pattern once)."""
    X = np.asarray(X, dtype=np.float64)
    miss = np.isnan(X)
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0)
    Z = np.where(miss, 0.0, (X - mu) / np.where(sd > 0, sd, 1.0))
    flags = miss[:, miss.any(0)]
    if flags.size:
        flags = flags[:, np.sort(np.unique(flags, axis=1, return_index=True)[1])]
    return np.column_stack([Z, flags]).astype(np.float32)


def load_hand(D, cache_path):
    """E7's S+Z+J features (real tree), standardised."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            c = pickle.load(f)
        if c.get("version") == CACHE_VERSION and c.get("n") == D.n:
            print(f"hand-crafted features from cache: {cache_path}")
            return c["X"]
    t0 = time.time()
    G = D.G
    pp = np.frombuffer(G["post_ptr"], dtype=np.int64)
    ep = np.frombuffer(G["edge_ptr"], dtype=np.int64)
    dt = np.frombuffer(G["post_dt"], dtype=np.float32).astype(np.float64)
    src = np.frombuffer(G["edge_src"], dtype=np.int32).astype(np.int64)
    dst = np.frombuffer(G["edge_dst"], dtype=np.int32).astype(np.int64)
    rows = []
    for k in range(D.n):
        n = pp[k + 1] - pp[k]
        parent = np.zeros(n, dtype=np.int64)
        parent[dst[ep[k]:ep[k + 1]]] = src[ep[k]:ep[k + 1]]
        s_, z_, j_ = e7_features(n, parent, dt[pp[k]:pp[k + 1]].copy())
        rows.append(list(s_) + list(z_) + list(j_))
    X = standardize(np.array(rows, dtype=np.float64))
    print(f"hand-crafted features generated: {X.shape} ({time.time() - t0:.0f} s)")
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path + ".tmp", "wb") as f:
            pickle.dump({"version": CACHE_VERSION, "n": D.n, "X": X}, f, protocol=4)
        os.replace(cache_path + ".tmp", cache_path)
    return X


# --- GPU graph store -----------------------------------------------------------------------------------

def _ranges(ptr, g, device):
    start = ptr[g]
    cnt = ptr[g + 1] - start
    pos = torch.repeat_interleave(torch.arange(len(g), device=device), cnt)
    off = torch.cumsum(cnt, 0) - cnt
    idx = start[pos] + torch.arange(len(pos), device=device) - off[pos]
    return idx, pos, off


class Store:
    """Tensors of one graph variant; batch(gid) produces the same fields as the original GraphBatch."""

    def __init__(self, D, variant, news_x, device, hand_x=None):
        src, dst, ep, dt, depth = variant
        G = D.G
        node_types = G["node_types"]
        ptype = np.frombuffer(G["post_type"], dtype=np.int8).astype(np.int64)
        x = np.zeros((len(ptype), len(node_types) + 2), dtype=np.float32)
        x[np.arange(len(ptype)), ptype] = 1.0
        x[:, len(node_types)] = np.log1p(np.maximum(dt, 0))
        x[:, len(node_types) + 1] = np.log1p(depth)
        self.node_dim = x.shape[1]
        self.device = device
        self.n_nodes = np.diff(np.frombuffer(G["post_ptr"], dtype=np.int64))
        self.x = torch.from_numpy(x).to(device)
        self.news_x = news_x
        self.hand_x = hand_x
        # size input (E8b): number of posts in the truncated tree (without the virtual root), the same for all variants
        self.size_x = torch.from_numpy(standardize(np.log1p(self.n_nodes - 1)[:, None])).to(device)
        self.post_ptr = torch.from_numpy(np.frombuffer(G["post_ptr"], dtype=np.int64).copy()).to(device)
        self.edge_ptr = torch.from_numpy(np.asarray(ep, dtype=np.int64).copy()).to(device)
        self.src = torch.from_numpy(np.asarray(src, dtype=np.int64)).to(device)
        self.dst = torch.from_numpy(np.asarray(dst, dtype=np.int64)).to(device)

    def batch(self, gid):
        g = torch.as_tensor(np.sort(gid), device=self.device)
        nidx, npos, noff = _ranges(self.post_ptr, g, self.device)
        eidx, epos, _ = _ranges(self.edge_ptr, g, self.device)
        s, d = self.src[eidx] + noff[epos], self.dst[eidx] + noff[epos]
        b = argparse.Namespace()
        b.x = self.x[nidx]
        b.edge_index = torch.stack([torch.cat([s, d]), torch.cat([d, s])])  # undirected
        b.batch = npos
        b.graph_x = self.news_x[g]
        b.size_x = self.size_x[g]
        if self.hand_x is not None:
            b.hand_x = self.hand_x[g]
        b.gid = g
        b.num_graphs = len(g)
        return b

    def chunks(self, idx, max_nodes):
        idx = np.sort(idx)
        if not max_nodes:
            return [self.batch(idx)]
        cid = (np.cumsum(self.n_nodes[idx]) - 1) // max_nodes
        return [self.batch(idx[cid == c]) for c in np.unique(cid)]


# --- models + training -------------------------------------------------------------------------------

class MLPBaseline(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.3, key="graph_x"):
        super().__init__()
        self.dropout = dropout
        self.key = key
        self.l1 = torch.nn.Linear(in_dim, hidden_dim)
        self.l2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.lin = torch.nn.Linear(hidden_dim, out_dim)

    def forward(self, b):
        h = F.dropout(F.relu(self.l1(getattr(b, self.key))), p=self.dropout, training=self.training)
        h = F.dropout(F.relu(self.l2(h)), p=self.dropout, training=self.training)
        return self.lin(h)


class GraphClassifier(torch.nn.Module):
    """The original GraphClassifier (lambda_grl = 0). gx_key: graph-level input concatenated to the pooled vector
    ("graph_x" = news_x -> b; None -> graph branch only, g; "size_x" -> log number of posts, gn)."""

    def __init__(self, node_dim, graph_dim, hidden_dim, out_dim, gx_key="graph_x", num_layers=2, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.gx_key = gx_key
        self.convs = torch.nn.ModuleList(
            [SAGEConv(node_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)])
        self.hidden = torch.nn.Linear(2 * hidden_dim + (graph_dim if gx_key else 0), hidden_dim)
        self.lin = torch.nn.Linear(hidden_dim, out_dim)

    def forward(self, b):
        x = b.x
        for conv in self.convs:
            x = F.dropout(F.relu(conv(x, b.edge_index)), p=self.dropout, training=self.training)
        parts = [global_mean_pool(x, b.batch, size=b.num_graphs), global_max_pool(x, b.batch, size=b.num_graphs)]
        if self.gx_key:
            parts.append(getattr(b, self.gx_key))
        h = F.dropout(F.relu(self.hidden(torch.cat(parts, dim=1))), p=self.dropout, training=self.training)
        return self.lin(h)


def scores(true, pred, score):
    f1 = f1_score(true, pred, labels=[0, 1], average="macro", zero_division=0)
    auc = roc_auc_score(true, score) if len(np.unique(true)) == 2 else float("nan")
    return f1, auc


@torch.no_grad()
def predict(model, chunks):
    model.eval()
    probs, gids = [], []
    for b in chunks:
        probs.append(torch.softmax(model(b), dim=1)[:, 1])
        gids.append(b.gid)
    return torch.cat(gids).cpu().numpy(), torch.cat(probs).cpu().numpy()


def train_once(seed, y, tr, chunks, factory, epochs, device):
    """The original train_eval_once: weighted CE, Adam(0.002, wd 5e-4), full batch (chunks accumulate gradients),
    best epoch by val macro-F1. Returns (test gid, test fake probability)."""
    tr_chunks, va_chunks, te_chunks = chunks
    torch.manual_seed(seed)
    model = factory()
    counts = np.maximum(np.bincount(y[tr], minlength=2), 1)
    class_w = counts.sum() / (2 * counts)
    w_total = float(class_w[y[tr]].sum())
    class_w = torch.tensor(class_w, dtype=torch.float, device=device)
    y_t = torch.from_numpy(y).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=5e-4)
    best, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        for b in tr_chunks:
            loss = F.cross_entropy(model(b), y_t[b.gid], weight=class_w, reduction="sum") / w_total
            loss.backward()
        opt.step()
        g, p = predict(model, va_chunks)
        v = f1_score(y[g], (p > 0.5).astype(np.int64), labels=[0, 1], average="macro", zero_division=0)
        if v > best:
            best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return predict(model, te_chunks)


# --- runs --------------------------------------------------------------------------------------------

def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    D = Splits(args.graphs_pkl)
    if args.smoke_news:  # quick test: subset, splits with the same rules but small
        keep = np.sort(np.random.default_rng(0).choice(D.n, args.smoke_news, replace=False))
        D.subsets = {k: np.intersect1d(v, keep) for k, v in D.subsets.items()}
    cache = args.null_cache or (os.path.splitext(args.out)[0] + f"_nullgraphs_s{args.null_seed}.pkl")
    V = load_variants(D, cache, args.null_seed)
    check_variants(V, D)
    news_x = torch.from_numpy(np.frombuffer(D.G["news_x"], dtype=np.float32).reshape(D.n, -1).copy()).to(device)
    hand_x = None
    if any(m.startswith("h_") for m in args.models):
        hand_x = torch.from_numpy(load_hand(D, os.path.splitext(cache)[0] + "_hand.pkl")).to(device)
    stores = {}

    def store(v):
        if v not in stores:
            stores[v] = Store(D, V[v], news_x, device, hand_x)
        return stores[v]

    nx_dim = news_x.shape[1]

    def factory(model_name):
        if model_name == "b'":
            return lambda: MLPBaseline(nx_dim, 64, 2).to(device)
        if model_name == "h_emp":
            return lambda: MLPBaseline(hand_x.shape[1], 64, 2, key="hand_x").to(device)
        kind, _ = model_name.split("_", 1)
        gx_key, gx_dim = {"b": ("graph_x", nx_dim), "g": (None, 0), "gn": ("size_x", 1)}[kind]
        return lambda: GraphClassifier(store("emp").node_dim, gx_dim, 64, 2, gx_key=gx_key).to(device)

    config = {"epochs": args.epochs, "null_seed": args.null_seed, "smoke_news": args.smoke_news,
              "max_posts": D.G["max_posts"]}
    if os.path.exists(args.out):
        with open(args.out, "rb") as f:
            R = pickle.load(f)
        assert R["config"] == config, f"{args.out} was saved with different settings: {R['config']} != {config}"
        print(f"previous results: {len(R['done'])} runs")
    else:
        R = {"config": config, "rows": [], "done": set()}

    def save():
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out + ".tmp", "wb") as f:
            pickle.dump(R, f)
        os.replace(args.out + ".tmp", args.out)

    specs = [s for s in D.specs() if s["P"] in args.protocols and s["group"] != "psin"]
    print(f"data + graphs ready ({time.time() - t0:.0f} s) | device {device} | {len(specs)} splits x "
          f"{args.seeds} seed x {len(args.models)} model")
    # trivial baselines (no training)
    for spec in specs:
        for seed in range(args.seeds):
            key = (spec["P"], spec["name"], seed, "trivial")
            if key in R["done"]:
                continue
            tr, _, te = D.get_split(spec, seed)
            tests = [(spec["P"], te)] + ([("P5", D.prior_match(tr, te, seed))] if spec["P"] == "P4" else [])
            for P, t in tests:
                tv = D.trivials(tr, t, seed)
                for m in TRIVIALS:
                    R["rows"].append({"P": P, "group": spec["group"], "split": spec["name"], "seed": seed,
                                      "model": m, "f1": tv[m][0], "auc": tv[m][1]})
            R["done"].add(key)
    save()

    for model_name in args.models:  # model loop outermost: an interrupted run has the priority models done
        variant = "emp" if model_name == "b'" else model_name.split("_", 1)[1]
        for spec in specs:
            for seed in range(args.seeds):
                key = (spec["P"], spec["name"], seed, model_name)
                if key in R["done"]:
                    continue
                tr, va, te = D.get_split(spec, seed)
                st = store(variant)
                t1 = time.time()
                chunks = tuple(st.chunks(i, args.max_nodes) for i in (tr, va, te))
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                g, p = train_once(seed, D.y, tr, chunks, factory(model_name), args.epochs, device)
                del chunks
                tests = [(spec["P"], te)] + ([("P5", D.prior_match(tr, te, seed))] if spec["P"] == "P4" else [])
                msg = []
                for P, t in tests:
                    m = np.isin(g, t)
                    f1, auc = scores(D.y[g[m]], (p[m] > 0.5).astype(np.int64), p[m])
                    R["rows"].append({"P": P, "group": spec["group"], "split": spec["name"], "seed": seed,
                                      "model": model_name, "f1": f1, "auc": auc})
                    msg.append(f"{P} F1 {f1:.3f} AUC {auc:.3f}")
                R["done"].add(key)
                save()
                mem = f" | GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""
                print(f"  [{model_name:10s} {spec['P']}/{spec['name']:18s} s{seed}] " + " | ".join(msg)
                      + f" ({time.time() - t1:.0f} s{mem}) | total {(time.time() - t0) / 60:.0f} min", flush=True)
    print(f"done: {(time.time() - t0) / 60:.1f} min | {args.out}")
    return R


# --- report ------------------------------------------------------------------------------------------

PAIRS = [("b_emp", "b'"), ("b_emp", "b_dp"), ("b_emp", "b_ts"), ("b_emp", "b_kenarsiz"),
         ("g_emp", "g_dp"), ("g_emp", "g_ts"), ("g_emp", "g_kenarsiz"), ("g_emp", "stratified"),
         ("h_emp", "stratified"), ("gn_emp", "stratified"), ("h_emp", "gn_emp"),
         ("gn_emp", "gn_dp"), ("gn_emp", "gn_ts"), ("gn_emp", "gn_kenarsiz")]


def report(R, B=10000):
    rows = R["rows"]
    models = [m for m in TRIVIALS + ALL_MODELS + E8B_MODELS if any(r["model"] == m for r in rows)]
    Ps = [P for P in ("P1", "P2", "P3", "P4", "P5") if any(r["P"] == P for r in rows)]

    def per_seed(P, m, key):
        acc = collections.defaultdict(list)
        for r in rows:
            if r["P"] == P and r["model"] == m:
                acc[r["seed"]].append(r[key])
        return {s: S.fmean(v) for s, v in acc.items()}  # LOTO: mean over folds

    for key, title in (("auc", "AUC"), ("f1", "macro-F1")):
        print(f"\n## {title} (mean over seeds +/- std; LOTO = mean over 5 folds)")
        print(f"{'':12s}" + "".join(f"{P:>15s}" for P in Ps))
        for m in models:
            cells = []
            for P in Ps:
                v = list(per_seed(P, m, key).values())
                cells.append(f"{S.fmean(v):>8.3f}+/-{(S.stdev(v) if len(v) > 1 else 0):.3f}" if v else f"{'-':>15s}")
            print(f"{m:12s}" + "".join(cells))
    print("\n## Paired differences, AUC (same seed; * = |mean| > 2 x seed std)")
    print(f"{'':26s}" + "".join(f"{P:>12s}" for P in Ps))
    for a, b in PAIRS:
        line = f"{a + ' - ' + b:26s}"
        for P in Ps:
            x, y = per_seed(P, a, "auc"), per_seed(P, b, "auc")
            d = [x[s] - y[s] for s in x if s in y]
            if not d:
                line += f"{'-':>12s}"
                continue
            mu, sd = S.fmean(d), (S.stdev(d) if len(d) > 1 else 0.0)
            line += f"{mu:>+11.3f}{'*' if len(d) > 1 and abs(mu) > 2 * sd else ' '}"
        print(line)

    from src.utils import cluster_bootstrap as cb
    for P in ("P3", "P4", "P5"):
        for metric in ("auc", "f1"):
            data, units = cb.from_rows(rows, lambda r: r["P"] == P and r["group"] == "loto", "split", "model", metric)
            if not units:
                continue
            data = {m: {u.replace("loto:", ""): v for u, v in d.items()} for m, d in data.items()}
            cb.table(data, [u.replace("loto:", "") for u in units], models,
                     ["b_emp", "g_emp", "gn_emp", "h_emp", "stratified"],
                     f"E8 rewiring - {P} LOTO {metric}", B=B)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs_pkl", nargs="?")
    ap.add_argument("--out", default="results/13_rewired.pkl", help="result pickle (resumable)")
    ap.add_argument("--report", metavar="PKL", help="report only: tables from saved results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS + E8B_MODELS,
                    help="E8b: " + " ".join(E8B_MODELS))
    ap.add_argument("--protocols", nargs="+", default=PROTOCOLS, choices=PROTOCOLS)
    ap.add_argument("--null-seed", type=int, default=0)
    ap.add_argument("--null-cache", default=None, help="null-graph cache (default: next to --out)")
    ap.add_argument("--max-nodes", type=int, default=1_000_000, help="MAX_NODES_PER_CHUNK of the original notebook")
    ap.add_argument("--smoke-news", type=int, default=0, help="quick test: N random articles")
    ap.add_argument("--B", type=int, default=10000, help="number of bootstrap replicates")
    args = ap.parse_args()
    if args.report:
        with open(args.report, "rb") as f:
            report(pickle.load(f), args.B)
        return
    assert args.graphs_pkl, "graphs.pkl path required"
    report(run(args), args.B)


if __name__ == "__main__":
    main()

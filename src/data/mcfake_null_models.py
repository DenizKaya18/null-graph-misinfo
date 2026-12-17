"""E7: structure-time classification on MC-Fake controlled with TS-Null / DP-Null (after the MSTD null models).

Question ("when does the graph help"): does the label signal of the propagation tree come from structure, from time,
or from their combination (which node was posted when, and where in the tree) - in distribution and on unseen
topics / topic+source? MSTD's null models only look at deviations in motif counts; here we extract features from
the null trees and measure them with the SAME classifier.

Tree: the truncated graph in graphs.pkl (first 500 posts, node 0 = virtual root, nodes sorted by time, the parent
always before the child). Root edges = the article's original tweets.

Feature groups:
  S (structure)  tree_stats measures (E1 graph metadata) + log max. out-degree
  Z (time)       multiset of post times: log lifetime, share within the first 10 min / 1 h / 24 h, log median / mean gap
  J (joint)      parent->child delay on non-root edges: log median, share <= 1 min / 10 min / 1 h / 1 day;
                 depth-time Spearman correlation; timed motifs with dw = 1 h (chain: two consecutive edges,
                 fork: two children of the same parent, all <= dw), per node

Null models (per article, seeded):
  TS-Null  topology fixed; the times are sorted and assigned along a random topological order of the tree (parent
           before child) -> Z and S are preserved exactly, only J is destroyed
  DP-Null  times (node order) fixed; parents are redrawn while every node keeps its out-degree (in order, proportional
           to the remaining capacity of earlier nodes) -> Z and degrees are preserved, the depth part of S and J are
           destroyed

Configurations (HGB, class_weight='balanced', the same probe as E1): Emp S+Z+J, statik (static) S+Z (the dw = inf
counterpart), TS-Null S+Z+J_ts, DP-Null S_dp+Z+J_dp, and the single groups S / Z / J. Splits: P1-P4 of the MC-Fake
experiments.

Usage:
    python -m src.data.mcfake_null_models data/processed/mcfake/graphs.pkl [--seeds 5]
"""

import argparse
import collections
import statistics as S
import time

import numpy as np

from src.data.graph_structure_stats import METRICS as GRAPH_METRICS, tree_stats
from src.data.mcfake_meta_probe import Splits, probe

DW = 3600.0
S_NAMES = list(GRAPH_METRICS) + ["log_max_outdeg"]
Z_NAMES = ["log_life", "frac_10m", "frac_1h", "frac_24h", "log_med_gap", "log_mean_gap"]
J_NAMES = ["log_med_delay", "d<=1m", "d<=10m", "d<=1h", "d<=1g", "spearman_depth_t", "chain_1h", "fork_1h"]


def rank(a):
    r = np.empty(len(a))
    r[np.argsort(a, kind="stable")] = np.arange(len(a))
    return r


def features(n, parent, t):
    """parent[v] (v = 1..n-1), t[v] (seconds; the root's t is not used) -> (S, Z, J)."""
    edges = [(int(parent[v]), v) for v in range(1, n)]
    st, children, _ = tree_stats(n, edges)
    s = [st[m] for m in GRAPH_METRICS] + [np.log1p(max((len(c) for c in children.values()), default=0))]
    nan = float("nan")
    if n < 2:
        return s, [nan] * len(Z_NAMES), [nan] * len(J_NAMES)
    tt = np.sort(t[1:])
    tt = tt - tt[0]
    gaps = np.diff(tt)
    z = [np.log1p(tt[-1]), (tt <= 600).mean(), (tt <= 3600).mean(), (tt <= 86400).mean(),
         np.log1p(np.median(gaps)) if len(gaps) else nan, np.log1p(gaps.mean()) if len(gaps) else nan]
    nr = [v for v in range(1, n) if parent[v] != 0]
    if not nr:
        return s, z, [nan] * len(J_NAMES)
    d = np.array([t[v] - t[parent[v]] for v in nr])
    depth = np.zeros(n)
    for v in range(1, n):  # the parent always comes first -> a single pass
        depth[v] = depth[parent[v]] + 1
    ok = {v: (t[v] - t[parent[v]] <= DW) for v in nr}
    chain = sum(1 for v in nr if ok[v] and parent[v] in ok and ok[parent[v]])
    fork = 0
    for u, ch in children.items():
        if u != 0:
            k = sum(ok[c] for c in ch)
            fork += k * (k - 1) // 2
    sp = np.corrcoef(rank(depth[1:]), rank(t[1:]))[0, 1] if n > 2 and depth[1:].std() > 0 else nan
    j = [np.log1p(np.median(d)), (d <= 60).mean(), (d <= 600).mean(), (d <= 3600).mean(), (d <= 86400).mean(),
         sp, chain / (n - 1), fork / (n - 1)]
    return s, z, j


def ts_null(n, parent, t, rng):
    """Topology fixed; the time multiset is assigned along a random topological order."""
    children = collections.defaultdict(list)
    for v in range(1, n):
        children[parent[v]].append(v)
    frontier, order = list(children[0]), []
    while frontier:
        i = rng.integers(len(frontier))
        frontier[i], frontier[-1] = frontier[-1], frontier[i]
        v = frontier.pop()
        order.append(v)
        frontier.extend(children[v])
    t2 = t.copy()
    t2[np.array(order)] = np.sort(t[1:])
    return parent, t2


def dp_null(n, parent, t, rng):
    """Time (node order) fixed, out-degrees preserved; the parent always comes earlier.
    One "slot" per remaining child capacity; every node takes one of the earlier slots with equal probability."""
    cap = np.bincount(parent[1:], minlength=n)
    p2 = np.zeros(n, dtype=np.int64)
    slots = [0] * int(cap[0])
    for v in range(1, n):  # since sum_{u<v} cap >= v (original tree), the slot list is never empty
        i = int(rng.random() * len(slots))
        p2[v] = slots[i]
        slots[i] = slots[-1]
        slots.pop()
        slots.extend([v] * int(cap[v]))
    return p2, t


def build(D, seed):
    G = D.G
    pp, ep = G["post_ptr"], G["edge_ptr"]
    dt = np.asarray(G["post_dt"], dtype=np.float64)
    src, dst = np.asarray(G["edge_src"]), np.asarray(G["edge_dst"])
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("emp", "ts", "dp")}
    n_bad = 0
    for k in range(D.n):
        n = pp[k + 1] - pp[k]
        t = dt[pp[k]:pp[k + 1]].copy()
        parent = np.zeros(n, dtype=np.int64)
        parent[dst[ep[k]:ep[k + 1]]] = src[ep[k]:ep[k + 1]]
        n_bad += int(np.any(parent[1:] >= np.arange(1, n)))
        out["emp"].append(features(n, parent, t))
        out["ts"].append(features(n, *ts_null(n, parent, t, rng)))
        out["dp"].append(features(n, *dp_null(n, parent, t, rng)))
    assert n_bad == 0, f"{n_bad} trees with a parent after its child"
    return {k: tuple(np.array([r[i] for r in v], dtype=np.float64) for i in range(3)) for k, v in out.items()}


def configs(F):
    (S_e, Z, J_e), (S_t, _, J_t), (S_d, _, J_d) = F["emp"], F["ts"], F["dp"]
    assert np.allclose(S_e, S_t, equal_nan=True), "TS-Null must not change the structure"
    assert np.allclose(Z, F["ts"][1], equal_nan=True) and np.allclose(Z, F["dp"][1], equal_nan=True), "Z must be preserved"
    return {"Emp S+Z+J": np.column_stack([S_e, Z, J_e]), "statik S+Z": np.column_stack([S_e, Z]),
            "TS-Null": np.column_stack([S_e, Z, J_t]), "DP-Null": np.column_stack([S_d, Z, J_d]),
            "S": S_e, "Z": Z, "J": J_e, "J_ts": J_t, "J_dp": J_d}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs_pkl")
    ap.add_argument("--seeds", type=int, default=5, help="HGB seed + split seed (null trees are drawn once, with --null-seed)")
    ap.add_argument("--null-seed", type=int, default=0)
    ap.add_argument("--out", help="write the rows to a pickle (null-seed comparison: src.utils.null_seed_compare)")
    args = ap.parse_args()
    t0 = time.time()
    D = Splits(args.graphs_pkl)
    F = build(D, seed=args.null_seed)
    X = configs(F)
    print(f"features + null trees ready ({time.time() - t0:.0f} s)")
    print("NaN share of J (articles without non-root edges): " + f"{np.isnan(F['emp'][2][:, 0]).mean():.1%}")

    rows = []
    for spec in D.specs():
        if spec["P"] == "P5" or spec["group"] == "psin":
            continue
        for seed in range(args.seeds):
            tr, _, te = D.get_split(spec, seed)
            for name, M in X.items():
                (f1, auc), _ = probe(M, D.y, tr, te, seed)
                rows.append({"P": spec["P"], "split": spec["name"], "seed": seed, "model": name, "f1": f1, "auc": auc})
        print(f"  {spec['P']}/{spec['name']:16s} done ({time.time() - t0:.0f} s)")

    def agg(P, m, key):
        per_seed = collections.defaultdict(list)
        for r in rows:
            if r["P"] == P and r["model"] == m:
                per_seed[r["seed"]].append(r[key])
        v = [S.fmean(x) for x in per_seed.values()]
        return S.fmean(v), (S.stdev(v) if len(v) > 1 else 0.0), v

    for key, title in (("auc", "AUC"), ("f1", "macro-F1")):
        print(f"\n## {title} (mean over seeds; LOTO = mean over 5 folds)")
        print(f"{'':6s}" + "".join(f"{m:>12s}" for m in X))
        for P in ("P1", "P2", "P3", "P4"):
            print(f"{P:6s}" + "".join(f"{agg(P, m, key)[0]:>12.3f}" for m in X))
    print("\n## AUC differences (paired seeds; * = |mean| > 2 x seed std)")
    pairs = [("Emp S+Z+J", "statik S+Z"), ("Emp S+Z+J", "TS-Null"), ("Emp S+Z+J", "DP-Null"), ("J", "J_ts"), ("J", "J_dp")]
    print(f"{'':6s}" + "".join(f"{a + ' - ' + b:>26s}" for a, b in pairs))
    for P in ("P1", "P2", "P3", "P4"):
        line = f"{P:6s}"
        for a, b in pairs:
            d = [x - y for x, y in zip(agg(P, a, "auc")[2], agg(P, b, "auc")[2])]
            mu, sd = S.fmean(d), (S.stdev(d) if len(d) > 1 else 0.0)
            line += f"{mu:>+25.3f}{'*' if abs(mu) > 2 * sd else ' '}"
        print(line)
    if args.out:
        import pickle
        with open(args.out, "wb") as f:
            pickle.dump({"config": {"null_seed": args.null_seed, "seeds": args.seeds}, "rows": rows}, f)
    print(f"\ntime: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

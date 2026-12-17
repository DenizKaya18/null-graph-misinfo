"""MC-Fake: per-article propagation graph + news_x cache.

The CSV (589 MB) is not moved to Colab; this script runs locally and writes three small pickles that are uploaded to
Drive. Standard library only (no numpy/torch needed); arrays are `array.array` and are opened zero-copy in the
notebooks with `np.frombuffer(arr, dtype=...)`.

Usage:
    python -m src.data.mcfake_graphs <MC_Fake_dataset.csv> <out_dir> [--max-posts 500]
    python -m src.data.mcfake_graphs <out_dir> --check [news_id ...]

Graph:
  - Node 0 = virtual article root (type 3). The other nodes are the article's posts, sorted by Snowflake time,
    the first `max_posts` of them.
  - Edge parent -> child (`A-B-uA-uB`: A retweets / replies to B, B is the parent).
    A post whose parent is not among the posts, has no resolvable time or was truncated is attached to its nearest
    existing ancestor, otherwise to the root (the counterpart of the deleted-tweet rule of the PHEME parser).
  - Node features are written raw (one-hot / log in the notebooks):
    type, time since the first post (s), depth in the truncated graph, user ID (0 = unknown).
  - Absolute time appears nowhere; publish_date/url/source/data_name/news_id are not inputs.

news_x (10 dimensions) over ALL posts of the article with a resolvable time (the graph uses the first max_posts):
  0-3 log1p number of tweets / retweets / replies / users, 4 log1p max. depth,
  5 retweet share (n_rt+1)/(n_rt+n_rp+2), 6 log1p lifetime (s), 7 share of posts in the first hour,
  8 log1p median gap between consecutive posts (s), 9 share of posts in the first 24 hours.

Outputs:
  graphs.pkl       article metadata + news_x + flat (CSR) graph arrays (`*_ptr` = per-article offsets)
  user_events.pkl  (user, article, kind, delay) for every retweet/reply edge - user activity features
                   (number of articles, rt/reply share, median delay) are aggregated from it with numpy;
                   the threshold (>= 3 articles) is chosen in the notebook.
  texts.pkl        news_id -> (title, text)
"""

import argparse
import array
import collections
import csv
import math
import os
import pickle
import statistics
import time
from collections import deque

from src.data.mcfake_snowflake import TOPIC, _ids, snowflake_to_ms

CACHE_VERSION = 1
NODE_TYPES = ["tweet", "retweet", "reply", "root"]
ROOT = 3
NEWS_X_NAMES = [
    "log_n_tweet", "log_n_retweet", "log_n_reply", "log_n_user", "log_max_depth",
    "retweet_share", "log_lifespan_s", "frac_1h", "log_median_gap_s", "frac_24h",
]
# sources that contain both fake and real articles = the leakage-controlled MIXED subset
MIXED_SOURCES = {"politifact", "gossipcop", "HealthRelease", "HealthStory", "FakeCovid", "FA-KES"}
MAX_HOPS = 10_000


def _rows(csv_path):
    csv.field_size_limit(2**31 - 1)
    with open(csv_path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _norm_title(t):
    return " ".join(t.lower().split())


def conflicting_titles(csv_path):
    """Titles (lower-cased, whitespace-normalised) that occur with both a real and a fake label
    (6 titles, 12 rows)."""
    labels = collections.defaultdict(set)
    for r in _rows(csv_path):
        t = _norm_title(r["title"])
        if t:
            labels[t].add(r["labels"])
    return {t for t, ls in labels.items() if len(ls) > 1}


def _relations(r):
    """(child, parent, child_user, parent_user, kind) - kind 1 retweet, 2 reply."""
    for col, kind in (("retweet_relations", 1), ("reply_relations", 2)):
        for e in (r[col] or "").split(","):
            p = e.strip().split("-")
            if len(p) == 4:
                yield int(p[0]), int(p[1]), int(p[2]), int(p[3]), kind


def _depths(n, edges):
    """BFS depth from root 0; edges = [(parent, child)] local indices."""
    children = [[] for _ in range(n)]
    for p, c in edges:
        children[p].append(c)
    depth = [-1] * n
    depth[0] = 0
    q = deque([0])
    while q:
        u = q.popleft()
        for v in children[u]:
            if depth[v] < 0:
                depth[v] = depth[u] + 1
                q.append(v)
    return depth


def build_news(r, max_posts):
    """One CSV row -> (graph dict, news_x, user events, statistics). None if there is no time."""
    st = collections.Counter()
    # post type: if the same ID occurs in several lists, the first occurrence (tweet > retweet > reply) wins
    ptype = {}
    for kind, col in enumerate(("tweet_ids", "retweet_ids", "reply_ids")):
        for i in _ids(r[col]):
            if i in ptype:
                st["dup_id"] += 1
            else:
                ptype[i] = kind
    times = {}
    for i in ptype:
        t = snowflake_to_ms(i)
        if t is None:
            st["pre_snowflake"] += 1
        else:
            times[i] = t / 1000.0
    if not times:
        return None

    parent, user, events = {}, {}, []
    for a, b, ua, ub, kind in _relations(r):
        user.setdefault(a, ua)
        user.setdefault(b, ub)
        if a in parent:
            st["multi_parent" if parent[a] != b else "dup_relation"] += 1
            continue
        parent[a] = b
        if a in times and b in times:
            events.append((ua, kind, times[a] - times[b]))

    order = sorted(times, key=lambda i: (times[i], i))
    t0 = times[order[0]]

    def graph(posts):
        idx = {p: k + 1 for k, p in enumerate(posts)}
        edges, reattached, orphans = [], 0, 0
        for p in posts:
            anc, hops = parent.get(p), 0
            while anc is not None and anc not in idx and hops < MAX_HOPS:
                anc, hops = parent.get(anc), hops + 1
            if anc is None or anc not in idx or anc == p:
                if p in parent:
                    reattached += 1
                elif ptype[p] != 0:
                    orphans += 1  # retweet/reply whose parent is unknown
                edges.append((0, idx[p]))
            else:
                if anc != parent[p]:
                    reattached += 1
                edges.append((idx[anc], idx[p]))
        depth = _depths(len(posts) + 1, edges)
        return idx, edges, depth, reattached, orphans

    # news_x: all posts with a resolvable time
    _, _, depth_full, _, _ = graph(order)
    if min(depth_full) < 0:
        st["cycle_news"] += 1
    n_type = collections.Counter(ptype[p] for p in order)
    n_rt, n_rp = n_type[1], n_type[2]
    rel_t = [times[p] - t0 for p in order]
    life = rel_t[-1]
    gaps = [b - a for a, b in zip(rel_t, rel_t[1:])]
    news_x = [
        math.log1p(n_type[0]), math.log1p(n_rt), math.log1p(n_rp),
        math.log1p(len(set(_ids(r["user_ids"])))), math.log1p(max(depth_full)),
        (n_rt + 1) / (n_rt + n_rp + 2), math.log1p(life),
        sum(1 for t in rel_t if t <= 3600) / len(rel_t),
        math.log1p(statistics.median(gaps)) if gaps else 0.0,
        sum(1 for t in rel_t if t <= 86400) / len(rel_t),
    ]

    # graph: the first max_posts posts
    kept = order[:max_posts] if max_posts else order
    idx, edges, depth, reattached, orphans = graph(kept)
    st["reattached"] += reattached
    st["orphans"] += orphans
    st["truncated_news"] += len(order) > len(kept)
    st["cycle_nodes"] += sum(1 for d in depth if d < 0)
    g = {
        "post_id": [0] + kept,
        "post_type": [ROOT] + [ptype[p] for p in kept],
        "post_dt": [0.0] + [times[p] - t0 for p in kept],
        "post_depth": [0] + [max(d, 0) for d in depth[1:]],
        "post_user": [0] + [user.get(p, 0) for p in kept],
        "edges": edges,
        "n_posts_full": len(order),
    }
    st["posts_full"] += len(order)
    st["posts_kept"] += len(kept)
    st["posts_with_user"] += sum(1 for p in kept if p in user)
    return g, news_x, events, st


def build(csv_path, out_dir, max_posts):
    t_start = time.time()
    bad_titles = conflicting_titles(csv_path)
    print(f"titles with conflicting labels: {len(bad_titles)}  ({time.time() - t_start:.0f} s)")

    A = lambda code: array.array(code)
    meta = collections.defaultdict(list)
    news_x = A("f")
    post_ptr, edge_ptr, users_ptr = A("q"), A("q"), A("q")
    post_ptr.append(0), edge_ptr.append(0), users_ptr.append(0)
    post_id, post_type, post_dt, post_depth, post_user = A("q"), A("b"), A("f"), A("i"), A("q")
    edge_src, edge_dst = A("i"), A("i")
    news_users = A("q")
    ev_user, ev_news, ev_kind, ev_delay = A("q"), A("i"), A("b"), A("f")
    texts, dropped = {}, {}
    tot = collections.Counter()

    for r in _rows(csv_path):
        nid = r["news_id"]
        if _norm_title(r["title"]) in bad_titles:
            dropped[nid] = "conflicting_title"
            continue
        res = build_news(r, max_posts)
        if res is None:
            dropped[nid] = "no_snowflake_time"
            continue
        g, x, events, st = res
        tot.update(st)
        k = len(meta["news_id"])

        meta["news_id"].append(nid)
        meta["label"].append(int(r["labels"]))
        meta["data_name"].append(r["data_name"])
        meta["topic"].append(TOPIC[r["data_name"]])
        meta["n_posts_full"].append(g["n_posts_full"])
        news_x.extend(x)

        post_id.extend(g["post_id"])
        post_type.extend(g["post_type"])
        post_dt.extend(g["post_dt"])
        post_depth.extend(g["post_depth"])
        post_user.extend(g["post_user"])
        post_ptr.append(len(post_id))
        for p, c in g["edges"]:
            edge_src.append(p)
            edge_dst.append(c)
        edge_ptr.append(len(edge_src))
        news_users.extend(_ids(r["user_ids"]))
        users_ptr.append(len(news_users))
        for u, kind, d in events:
            ev_user.append(u)
            ev_news.append(k)
            ev_kind.append(kind)
            ev_delay.append(d)
        texts[nid] = (r["title"], r["text"])
        if (k + 1) % 5000 == 0:
            print(f"  {k + 1} articles  ({time.time() - t_start:.0f} s)")

    n = len(meta["news_id"])
    os.makedirs(out_dir, exist_ok=True)
    graphs = {
        "version": CACHE_VERSION, "max_posts": max_posts,
        "node_types": NODE_TYPES, "news_x_names": NEWS_X_NAMES, "mixed_sources": sorted(MIXED_SOURCES),
        "num_news": n, **{k: v for k, v in meta.items()}, "news_x": news_x,
        "post_ptr": post_ptr, "post_id": post_id, "post_type": post_type, "post_dt": post_dt,
        "post_depth": post_depth, "post_user": post_user,
        "edge_ptr": edge_ptr, "edge_src": edge_src, "edge_dst": edge_dst,
        "users_ptr": users_ptr, "news_users": news_users,
        "dropped": dropped, "stats": dict(tot),
    }
    with open(os.path.join(out_dir, "graphs.pkl"), "wb") as f:
        pickle.dump(graphs, f, protocol=pickle.HIGHEST_PROTOCOL)
    del graphs
    with open(os.path.join(out_dir, "user_events.pkl"), "wb") as f:
        pickle.dump({"version": CACHE_VERSION, "kinds": NODE_TYPES[:3], "user": ev_user, "news": ev_news,
                     "kind": ev_kind, "delay_s": ev_delay}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(os.path.join(out_dir, "texts.pkl"), "wb") as f:
        pickle.dump(texts, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"\narticles: {n}  dropped: {len(dropped)} {dict(collections.Counter(dropped.values()))}")
    print(f"posts: {tot['posts_full']} (with time)  in graphs: {tot['posts_kept']}  "
          f"truncated articles (> {max_posts} posts): {tot['truncated_news']}")
    print(f"duplicate IDs: {tot['dup_id']}  duplicate edges: {tot['dup_relation']}  pre-Snowflake: {tot['pre_snowflake']}  "
          f"conflicting parents: {tot['multi_parent']}")
    print(f"parentless retweets/replies in graphs (to root): {tot['orphans']}  "
          f"reattached to nearest ancestor / root: {tot['reattached']}  "
          f"cycles: {tot['cycle_news']} articles / {tot['cycle_nodes']} nodes")
    print(f"posts with a known user (in graphs): {tot['posts_with_user'] / max(tot['posts_kept'], 1):.1%}")
    print(f"user events: {len(ev_user)}  time: {time.time() - t_start:.0f} s")
    for name in ("graphs.pkl", "user_events.pkl", "texts.pkl"):
        print(f"  {name}: {os.path.getsize(os.path.join(out_dir, name)) / 2**20:.1f} MB")


def check(out_dir, news_ids):
    """Cache consistency check + graph dump of selected articles."""
    with open(os.path.join(out_dir, "graphs.pkl"), "rb") as f:
        G = pickle.load(f)
    n = G["num_news"]
    pp, ep = G["post_ptr"], G["edge_ptr"]
    errors = collections.Counter()
    for k in range(n):
        a, b = pp[k], pp[k + 1]
        ea, eb = ep[k], ep[k + 1]
        nn = b - a
        if eb - ea != nn - 1:
            errors["edge_count"] += 1  # every non-root node must have exactly one parent
        dst = sorted(G["edge_dst"][ea:eb])
        if dst != list(range(1, nn)):
            errors["not_tree"] += 1
        dts = G["post_dt"][a + 1:b]
        if any(y < x for x, y in zip(dts, dts[1:])) or (dts and dts[0] != 0.0):
            errors["time_order"] += 1
        if G["post_type"][a] != ROOT or any(t == ROOT for t in G["post_type"][a + 1:b]):
            errors["root"] += 1
        for p, c in zip(G["edge_src"][ea:eb], G["edge_dst"][ea:eb]):
            if G["post_depth"][a + c] != G["post_depth"][a + p] + 1:
                errors["depth"] += 1
                break
    print(f"{n} articles, {len(G['post_id'])} nodes, {len(G['edge_src'])} edges; errors: {dict(errors) or 'none'}")
    lab = collections.Counter((G["topic"][k], G["label"][k]) for k in range(n))
    print("topic: articles / fake%  (FULL)")
    for tp in sorted({t for t, _ in lab}):
        tot = lab[(tp, 0)] + lab[(tp, 1)]
        print(f"  {tp:13s} {tot:6d} / {lab[(tp, 1)] / tot:.1%}")
    mixed = [k for k in range(n) if G["data_name"][k] in MIXED_SOURCES]
    print(f"MIXED: {len(mixed)} articles, fake {sum(G['label'][k] for k in mixed) / len(mixed):.1%}")

    pos = {nid: k for k, nid in enumerate(G["news_id"])}
    for nid in news_ids or G["news_id"][:3]:
        k = pos[nid]
        a, b = pp[k], pp[k + 1]
        ea, eb = ep[k], ep[k + 1]
        print(f"\n== {nid}  ({G['data_name'][k]}, label={G['label'][k]}, "
              f"posts full={G['n_posts_full'][k]}, in graph={b - a - 1})")
        print("  news_x:", ", ".join(f"{nm}={v:.3f}" for nm, v in zip(NEWS_X_NAMES, G["news_x"][10 * k:10 * k + 10])))
        types = collections.Counter(NODE_TYPES[t] for t in G["post_type"][a + 1:b])
        depths = collections.Counter(G["post_depth"][a + 1:b])
        print(f"  types: {dict(types)}  depth: {dict(sorted(depths.items()))}")
        children = collections.defaultdict(list)
        for p, c in zip(G["edge_src"][ea:eb], G["edge_dst"][ea:eb]):
            children[p].append(c)

        def show(u, ind, budget=[12]):
            if budget[0] <= 0:
                return
            budget[0] -= 1
            print(f"  {'  ' * ind}[{u}] {NODE_TYPES[G['post_type'][a + u]]:7s} "
                  f"t+{G['post_dt'][a + u]:.0f}s  id={G['post_id'][a + u]}  user={G['post_user'][a + u]}")
            for v in children[u][:4]:
                show(v, ind + 1, budget)
        show(0, 0, [12])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="build: <csv> <out_dir>; --check: <out_dir> [news_id ...]")
    ap.add_argument("--max-posts", type=int, default=500, help="first N posts per article that enter the graph (0 = unlimited)")
    ap.add_argument("--check", action="store_true", help="check the cache and dump example graphs")
    args = ap.parse_intermixed_args()
    if args.check:
        check(args.paths[0], args.paths[1:])
    else:
        csv_path, out_dir = args.paths
        build(csv_path, out_dir, args.max_posts)


if __name__ == "__main__":
    main()

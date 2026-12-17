"""MC-Fake: haber basina yayilim grafi + news_x onbellegi (plan 09, Asama 1 ve 2).

CSV (589 MB) Colab'a tasinmiyor; bu script yerelde calisip uc kucuk pickle yaziyor,
onlar Drive'a yukleniyor. Sadece stdlib (yerel venv'de numpy/torch yok); diziler
`array.array`, notebook'ta `np.frombuffer(arr, dtype=...)` ile sifir-kopya aciliyor.

Kullanim:
    python -m src.data.mcfake_graphs <MC_Fake_dataset.csv> <cikti_klasoru> [--max-posts 500]
    python -m src.data.mcfake_graphs <cikti_klasoru> --check [news_id ...]

Graf (notes/plan_09_mcfake.md -> "Onerilen tasarim"):
  - Dugum 0 = sanal haber koku (tip 3). Diger dugumler haberin postlari, Snowflake
    zamanina gore sirali, ilk `max_posts` tanesi (karar 2).
  - Kenar ebeveyn -> cocuk (`A-B-uA-uB`: A, B'yi retweet/reply ediyor, B ebeveyn).
    Ebeveyni postlarda olmayan, zamani cozulemeyen ya da kesilen post en yakin
    mevcut ataya, o da yoksa koke baglanir (08'deki silinmis-tweet kuralinin karsiligi).
  - Dugum ozellikleri ham olarak yaziliyor (one-hot/log notebook'ta):
    tip, ilk posttan gecen sure (sn), kesilmis graftaki derinlik, kullanici ID (0 = bilinmiyor).
  - Mutlak zaman hicbir yerde yok; publish_date/url/source/data_name/news_id girdi degil.

news_x (10 boyut) haberin TUM zamani cozulebilen postlari uzerinden (graf ise ilk max_posts):
  0-3 log1p tweet / retweet / reply / kullanici sayisi, 4 log1p maks. derinlik,
  5 retweet payi (n_rt+1)/(n_rt+n_rp+2), 6 log1p omur (sn), 7 ilk 1 saatteki post orani,
  8 log1p medyan ardisik post araligi (sn), 9 ilk 24 saatteki post orani.

Ciktilar:
  graphs.pkl       haber meta + news_x + duz (CSR) graf dizileri (`*_ptr` haber basina ofset)
  user_events.pkl  her retweet/reply kenari icin (kullanici, haber, tur, gecikme) - Asama 2
                   kullanici etkinlik ozellikleri (haber sayisi, rt/reply orani, medyan gecikme)
                   Colab'da numpy ile buradan toplaniyor; esik (>=3 haber) notebook'ta secilir.
  texts.pkl        news_id -> (title, text) - Asama 2 entity/LDA icin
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
# Hem fake hem real iceren kaynaklar = sizinti kontrollu MIXED alt kumesi (plan 09)
MIXED_SOURCES = {"politifact", "gossipcop", "HealthRelease", "HealthStory", "FakeCovid", "FA-KES"}
MAX_HOPS = 10_000


def _rows(csv_path):
    csv.field_size_limit(2**31 - 1)
    with open(csv_path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _norm_title(t):
    return " ".join(t.lower().split())


def conflicting_titles(csv_path):
    """Ayni (kucuk harf, bosluk normalize) basligi hem real hem fake etiketli olan basliklar
    (dataset_mcfake.md: 6 baslik, 12 satir)."""
    labels = collections.defaultdict(set)
    for r in _rows(csv_path):
        t = _norm_title(r["title"])
        if t:
            labels[t].add(r["labels"])
    return {t for t, ls in labels.items() if len(ls) > 1}


def _relations(r):
    """(cocuk, ebeveyn, cocuk_kullanici, ebeveyn_kullanici, tur) - tur 1 retweet, 2 reply."""
    for col, kind in (("retweet_relations", 1), ("reply_relations", 2)):
        for e in (r[col] or "").split(","):
            p = e.strip().split("-")
            if len(p) == 4:
                yield int(p[0]), int(p[1]), int(p[2]), int(p[3]), kind


def _depths(n, edges):
    """Kok 0'dan BFS derinligi; edges = [(ebeveyn, cocuk)] yerel indeks."""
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
    """Tek CSV satiri -> (graf dict, news_x, kullanici olaylari, istatistik). Zaman yoksa None."""
    st = collections.Counter()
    # post tipi: ayni ID birden fazla listede gecerse ilk gecis (tweet > retweet > reply) kazanir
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
                    orphans += 1  # ebeveyni hic bilinmeyen retweet/reply
                edges.append((0, idx[p]))
            else:
                if anc != parent[p]:
                    reattached += 1
                edges.append((idx[anc], idx[p]))
        depth = _depths(len(posts) + 1, edges)
        return idx, edges, depth, reattached, orphans

    # news_x: tum zamani cozulebilen postlar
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

    # graf: ilk max_posts post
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
    print(f"celiskili etiketli baslik: {len(bad_titles)}  ({time.time() - t_start:.0f} sn)")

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
            print(f"  {k + 1} haber  ({time.time() - t_start:.0f} sn)")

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

    print(f"\nhaber: {n}  atilan: {len(dropped)} {dict(collections.Counter(dropped.values()))}")
    print(f"post: {tot['posts_full']} (zamanli)  grafta: {tot['posts_kept']}  "
          f"kesilen haber (> {max_posts} post): {tot['truncated_news']}")
    print(f"tekrar ID: {tot['dup_id']}  tekrar kenar: {tot['dup_relation']}  Snowflake oncesi: {tot['pre_snowflake']}  "
          f"farkli ebeveyn: {tot['multi_parent']}")
    print(f"grafta ebeveynsiz retweet/reply (koke): {tot['orphans']}  "
          f"en yakin ataya / koke yeniden baglanan: {tot['reattached']}  "
          f"dongu: {tot['cycle_news']} haber / {tot['cycle_nodes']} dugum")
    print(f"kullanicisi bilinen post (grafta): {tot['posts_with_user'] / max(tot['posts_kept'], 1):.1%}")
    print(f"kullanici olayi: {len(ev_user)}  sure: {time.time() - t_start:.0f} sn")
    for name in ("graphs.pkl", "user_events.pkl", "texts.pkl"):
        print(f"  {name}: {os.path.getsize(os.path.join(out_dir, name)) / 2**20:.1f} MB")


def check(out_dir, news_ids):
    """Onbellek tutarlilik denetimi + secilen haberlerin graf dokumu."""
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
            errors["edge_count"] += 1  # her kok-disi dugumun tam bir ebeveyni olmali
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
    print(f"{n} haber, {len(G['post_id'])} dugum, {len(G['edge_src'])} kenar; hatalar: {dict(errors) or 'yok'}")
    lab = collections.Counter((G["topic"][k], G["label"][k]) for k in range(n))
    print("topic: haber / fake%  (FULL)")
    for tp in sorted({t for t, _ in lab}):
        tot = lab[(tp, 0)] + lab[(tp, 1)]
        print(f"  {tp:13s} {tot:6d} / {lab[(tp, 1)] / tot:.1%}")
    mixed = [k for k in range(n) if G["data_name"][k] in MIXED_SOURCES]
    print(f"MIXED: {len(mixed)} haber, fake {sum(G['label'][k] for k in mixed) / len(mixed):.1%}")

    pos = {nid: k for k, nid in enumerate(G["news_id"])}
    for nid in news_ids or G["news_id"][:3]:
        k = pos[nid]
        a, b = pp[k], pp[k + 1]
        ea, eb = ep[k], ep[k + 1]
        print(f"\n== {nid}  ({G['data_name'][k]}, label={G['label'][k]}, "
              f"post tam={G['n_posts_full'][k]}, grafta={b - a - 1})")
        print("  news_x:", ", ".join(f"{nm}={v:.3f}" for nm, v in zip(NEWS_X_NAMES, G["news_x"][10 * k:10 * k + 10])))
        types = collections.Counter(NODE_TYPES[t] for t in G["post_type"][a + 1:b])
        depths = collections.Counter(G["post_depth"][a + 1:b])
        print(f"  tipler: {dict(types)}  derinlik: {dict(sorted(depths.items()))}")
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
    ap.add_argument("--max-posts", type=int, default=500, help="haber basina grafa giren ilk N post (0 = sinirsiz)")
    ap.add_argument("--check", action="store_true", help="onbellegi denetle ve ornek graflari dok")
    args = ap.parse_intermixed_args()
    if args.check:
        check(args.paths[0], args.paths[1:])
    else:
        csv_path, out_dir = args.paths
        build(csv_path, out_dir, args.max_posts)


if __name__ == "__main__":
    main()

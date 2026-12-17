"""E7: MC-Fake'te TS-Null / DP-Null kontrollu yapi-zaman siniflandirmasi (notes/52 MSTD sablonu;
notes/path_a_sizinti_eksenleri.md -> E7, eksen F / Path C).

Soru (Path C, "graf ne zaman yardim ediyor"): yayilim agacinin etiket sinyali yapidan mi, zamandan mi,
yoksa ikisinin birlikteliginden (hangi dugum ne zaman, agacin neresinde) mi geliyor - dagilim icinde
ve gorulmemis konu / konu+kaynakta? MSTD null modelleri sadece motif sayisinin sapmasina bakiyor; burada
null agaclardan ozellik cikarip AYNI siniflandiriciyla olcuyoruz.

Agac: graphs.pkl'deki kesilmis graf (ilk 500 post, dugum 0 = sanal kok, dugumler zamana gore sirali,
ebeveyn her zaman cocuktan once). Kok kenarlari = haberin orijinal tweet'leri.

Ozellik gruplari:
  S (yapi)    tree_stats olculeri (E1 graf_meta) + log maks. cikis derecesi
  Z (zaman)   post zamanlarinin cok-kumesi: log omur, ilk 10 dk / 1 sa / 24 sa orani, log medyan / ort. ardisik aralik
  J (ortak)   kok-disi kenarlarda ebeveyn->cocuk gecikmesi: log medyan, <= 1 dk / 10 dk / 1 sa / 1 gun orani;
              derinlik-zaman Spearman korelasyonu; Δw = 1 sa ile zamanli motifler (zincir: iki ardisik kenar,
              catal: ayni ebeveynin iki cocugu, hepsi <= Δw), dugum basina

Null modeller (haber basina, seed'li):
  TS-Null  topoloji sabit; zamanlar agacin rastgele bir topolojik sirasina (ebeveyn cocuktan once) siralanip
           atanir -> Z birebir korunur, S birebir korunur, sadece J bozulur
  DP-Null  zamanlar (dugum sirasi) sabit; her dugumun cikis derecesi korunarak ebeveynler yeniden secilir
           (sirayla, onceki dugumlerden kalan kapasiteye orantili) -> Z ve derece korunur, S'nin derinlik
           kismi ve J bozulur

Konfigurasyonlar (HGB, class_weight='balanced', E1 ile ayni prob): Emp S+Z+J, statik S+Z (Δw = ∞ karsiligi),
TS-Null S+Z+J_ts, DP-Null S_dp+Z+J_dp, ve tek gruplar S / Z / J. Split'ler 09'un P1-P4'u.

Kullanim:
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
    """parent[v] (v = 1..n-1), t[v] (sn, kokun t'si kullanilmiyor) -> (S, Z, J)."""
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
    for v in range(1, n):  # ebeveyn her zaman once -> tek gecis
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
    """Topoloji sabit, zaman cok-kumesi rastgele bir topolojik siraya atanir."""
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
    """Zaman (dugum sirasi) sabit, cikis derecesi korunur; ebeveyn her zaman daha once.
    Kalan cocuk kapasitesi kadar "slot"; her dugum onceki slotlardan birini esit olasilikla alir."""
    cap = np.bincount(parent[1:], minlength=n)
    p2 = np.zeros(n, dtype=np.int64)
    slots = [0] * int(cap[0])
    for v in range(1, n):  # sum_{u<v} cap >= v oldugu icin (orijinal agac) slot hep bos degil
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
    assert n_bad == 0, f"{n_bad} agacta ebeveyn cocuktan sonra"
    return {k: tuple(np.array([r[i] for r in v], dtype=np.float64) for i in range(3)) for k, v in out.items()}


def configs(F):
    (S_e, Z, J_e), (S_t, _, J_t), (S_d, _, J_d) = F["emp"], F["ts"], F["dp"]
    assert np.allclose(S_e, S_t, equal_nan=True), "TS-Null yapiyi degistirmemeli"
    assert np.allclose(Z, F["ts"][1], equal_nan=True) and np.allclose(Z, F["dp"][1], equal_nan=True), "Z korunmali"
    return {"Emp S+Z+J": np.column_stack([S_e, Z, J_e]), "statik S+Z": np.column_stack([S_e, Z]),
            "TS-Null": np.column_stack([S_e, Z, J_t]), "DP-Null": np.column_stack([S_d, Z, J_d]),
            "S": S_e, "Z": Z, "J": J_e, "J_ts": J_t, "J_dp": J_d}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs_pkl")
    ap.add_argument("--seeds", type=int, default=5, help="HGB seed + split seed (null agaclar --null-seed ile bir kez)")
    ap.add_argument("--null-seed", type=int, default=0)
    ap.add_argument("--out", help="satirlari pickle'a yaz (null seed karsilastirmasi: src.utils.null_seed_compare)")
    args = ap.parse_args()
    t0 = time.time()
    D = Splits(args.graphs_pkl)
    F = build(D, seed=args.null_seed)
    X = configs(F)
    print(f"ozellikler + null agaclar hazir ({time.time() - t0:.0f} sn)")
    print("NaN orani J (kok-disi kenari olmayan haber): " + f"{np.isnan(F['emp'][2][:, 0]).mean():.1%}")

    rows = []
    for spec in D.specs():
        if spec["P"] == "P5" or spec["group"] == "psin":
            continue
        for seed in range(args.seeds):
            tr, _, te = D.get_split(spec, seed)
            for name, M in X.items():
                (f1, auc), _ = probe(M, D.y, tr, te, seed)
                rows.append({"P": spec["P"], "split": spec["name"], "seed": seed, "model": name, "f1": f1, "auc": auc})
        print(f"  {spec['P']}/{spec['name']:16s} tamam ({time.time() - t0:.0f} sn)")

    def agg(P, m, key):
        per_seed = collections.defaultdict(list)
        for r in rows:
            if r["P"] == P and r["model"] == m:
                per_seed[r["seed"]].append(r[key])
        v = [S.fmean(x) for x in per_seed.values()]
        return S.fmean(v), (S.stdev(v) if len(v) > 1 else 0.0), v

    for key, title in (("auc", "AUC"), ("f1", "macro-F1")):
        print(f"\n## {title} (seed ortalamasi; LOTO = 5 fold ortalamasi)")
        print(f"{'':6s}" + "".join(f"{m:>12s}" for m in X))
        for P in ("P1", "P2", "P3", "P4"):
            print(f"{P:6s}" + "".join(f"{agg(P, m, key)[0]:>12.3f}" for m in X))
    print("\n## AUC farklari (paired seed; * = |ort| > 2 x seed std)")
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
    print(f"\nsure: {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()

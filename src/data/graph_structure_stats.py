"""Yayilim graflarinin yapisal istatistikleri (Karn & Jensen 2025, notes/38 karsilastirmasi).

Soru: bizim graflarimiz da UPFD gibi sig/ego benzeri mi? Ego benzeriyse "yayilim yapisi
katkisiz" (H3) bulgusunun aciklamasi "yapi bilgisiz" degil "yapi yok" olur ve yeniden
baglama deneyinin tasarimi degisir.

Graf basina (modelin gordugu, kesilmis graf uzerinde):
  n                 dugum sayisi (kok dahil)
  root_deg_norm     deg(kok) / (n - 1)  (Karn & Jensen'in "normalized root degree")
  frac_depth1       kok-disi dugumlerin derinligi 1 olanlarin orani
  max_depth, mean_depth
  virality          yapisal viralite (Goel ve ark. 2016) = dugum ciftleri arasi ort. uzaklik;
                    agacta kenar basina 2*s*(n-s) / (n*(n-1)) toplami, O(n)
  frac_branch       en az bir cocugu olan kok-disi dugum orani (ara hub/dallanma)

MC-Fake'te kok SANAL (haberin kendisi); kaynak tweet'ler ve ebeveyni bulunamayan postlar
koke bagli. Bu yuzden ayrica "kok-alti" yerine "en buyuk kaskad" (kokun en buyuk alt agaci)
icin de ayni olculer verilir: o, UPFD'deki tek-kaynak ego-grafinin en yakin karsiligi.

Etiketle iliski: her olcunun fake'i ayirma AUC'si (Mann-Whitney), MIXED alt kumesinde
(sizintisiz) ve boyut kontrollu (n'ye gore 5 esit-frekansli kova icinde ortalama AUC).

Kullanim:
    python -m src.data.graph_structure_stats data/processed/mcfake/graphs.pkl
"""

import collections
import pickle
import statistics
import sys

METRICS = ["n", "root_deg_norm", "frac_depth1", "max_depth", "mean_depth", "virality", "frac_branch"]


def tree_stats(n, edges):
    """edges: (ebeveyn, cocuk) listesi, kok = 0, agac (her kok-disi dugumun tek ebeveyni)."""
    children = collections.defaultdict(list)
    for p, c in edges:
        children[p].append(c)
    depth = [0] * n
    order = [0]
    for u in order:
        for v in children[u]:
            depth[v] = depth[u] + 1
            order.append(v)
    size = [1] * n
    for u in reversed(order):
        for v in children[u]:
            size[u] += size[v]
    out = {"n": n}
    if n < 2:
        out.update(root_deg_norm=float("nan"), frac_depth1=float("nan"), max_depth=0,
                   mean_depth=0.0, virality=0.0, frac_branch=0.0)
        return out, children, size
    nonroot = range(1, n)
    out["root_deg_norm"] = len(children[0]) / (n - 1)
    out["frac_depth1"] = sum(1 for v in nonroot if depth[v] == 1) / (n - 1)
    out["max_depth"] = max(depth)
    out["mean_depth"] = sum(depth[v] for v in nonroot) / (n - 1)
    out["virality"] = sum(2 * size[c] * (n - size[c]) for _, c in edges) / (n * (n - 1))
    out["frac_branch"] = sum(1 for v in nonroot if children[v]) / (n - 1)
    return out, children, size


def largest_cascade(n, edges, children, size):
    """Kokun en buyuk alt agaci -> (n', edges') yeniden numaralanmis, kok = o alt agacin koku."""
    if not children[0]:
        return 1, []
    top = max(children[0], key=lambda c: size[c])
    idx = {top: 0}
    sub = []
    stack = [top]
    while stack:
        u = stack.pop()
        for v in children[u]:
            idx[v] = len(idx)
            sub.append((idx[u], idx[v]))
            stack.append(v)
    return len(idx), sub


def auc(pos, neg):
    """Mann-Whitney AUC (beraberlik 0.5), pos = fake skorlari."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2  # 1-tabanli ortalama sira
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def q(vals, p):
    v = sorted(x for x in vals if x == x)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def summarize(rows, title):
    print(f"\n## {title}  (graf: {len(rows)})")
    print(f"{'olcu':<14}{'ort':>9}{'medyan':>9}{'p10':>9}{'p90':>9}")
    for m in METRICS:
        vals = [r[m] for r in rows if r[m] == r[m]]
        print(f"{m:<14}{statistics.fmean(vals):>9.3f}{q(vals, .5):>9.3f}{q(vals, .1):>9.3f}{q(vals, .9):>9.3f}")


def label_auc(rows, labels, title, bins=5):
    print(f"\n## {title}: fake'i ayirma AUC'si (ham | n'ye gore {bins} kova icinde ort.)")
    order = sorted(range(len(rows)), key=lambda i: rows[i]["n"])
    kova = [order[k * len(order) // bins:(k + 1) * len(order) // bins] for k in range(bins)]
    for m in METRICS:
        pos = [rows[i][m] for i in range(len(rows)) if labels[i] == 1 and rows[i][m] == rows[i][m]]
        neg = [rows[i][m] for i in range(len(rows)) if labels[i] == 0 and rows[i][m] == rows[i][m]]
        raw = auc(pos, neg)
        within = []
        for b in kova:
            p = [rows[i][m] for i in b if labels[i] == 1 and rows[i][m] == rows[i][m]]
            ng = [rows[i][m] for i in b if labels[i] == 0 and rows[i][m] == rows[i][m]]
            if p and ng:
                within.append(auc(p, ng))
        w = statistics.fmean(within) if within else float("nan")
        print(f"{m:<14}{raw:>8.3f} |{w:>7.3f}" + ("" if m != "n" else "   (n kova icinde ~sabit)"))


def main(path):
    with open(path, "rb") as f:
        G = pickle.load(f)
    pp, ep = G["post_ptr"], G["edge_ptr"]
    src, dst = G["edge_src"], G["edge_dst"]
    mixed = set(G["mixed_sources"])
    full_rows, casc_rows = [], []
    for k in range(G["num_news"]):
        n = pp[k + 1] - pp[k]
        edges = list(zip(src[ep[k]:ep[k + 1]], dst[ep[k]:ep[k + 1]]))
        st, ch, sz = tree_stats(n, edges)
        full_rows.append(st)
        cn, ce = largest_cascade(n, edges, ch, sz)
        casc_rows.append(tree_stats(cn, ce)[0])
    lab = G["label"]
    is_mixed = [d in mixed for d in G["data_name"]]
    trunc = sum(1 for k in range(G["num_news"]) if G["n_posts_full"][k] > G["max_posts"])
    print(f"MC-Fake: {G['num_news']} haber, MIXED {sum(is_mixed)}; "
          f"{G['max_posts']} post ile kesilen: {trunc} ({trunc / G['num_news']:.1%})")

    sel = lambda rows, f: [r for r, ok in zip(rows, f) if ok]
    summarize(full_rows, "Tam graf (sanal kok + tum postlar) - FULL")
    summarize(casc_rows, "En buyuk kaskad (tek kaynak tweet alti agaci) - FULL")
    for name, rows in (("Tam graf", full_rows), ("En buyuk kaskad", casc_rows)):
        for lbl, v in (("real", 0), ("fake", 1)):
            summarize(sel(rows, [m and l == v for m, l in zip(is_mixed, lab)]), f"{name} - MIXED {lbl}")
    mlab = [l for l, m in zip(lab, is_mixed) if m]
    label_auc(sel(full_rows, is_mixed), mlab, "Tam graf - MIXED")
    label_auc(sel(casc_rows, is_mixed), mlab, "En buyuk kaskad - MIXED")

    print("\n## Topic bazinda (tam graf, FULL): medyan root_deg_norm / frac_depth1 / max_depth / n")
    for t in sorted(set(G["topic"])):
        rows = [r for r, tt in zip(full_rows, G["topic"]) if tt == t]
        print(f"{t:<12}{len(rows):>7}  {q([r['root_deg_norm'] for r in rows], .5):.3f}  "
              f"{q([r['frac_depth1'] for r in rows], .5):.3f}  {q([r['max_depth'] for r in rows], .5):>3}  "
              f"{q([r['n'] for r in rows], .5):>4}")


if __name__ == "__main__":
    main(sys.argv[1])

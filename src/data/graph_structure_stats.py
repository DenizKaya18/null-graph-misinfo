"""Structural statistics of propagation graphs (comparison with Karn & Jensen, 2025).

Question: are our graphs shallow / ego-like, as on UPFD? If they are ego-like, a finding that "propagation
structure adds nothing" would mean "there is no structure" rather than "structure carries no information", and the
design of the rewiring experiment changes.

Per graph (on the truncated graph that the model sees):
  n                 number of nodes (including the root)
  root_deg_norm     deg(root) / (n - 1)  (Karn & Jensen's "normalized root degree")
  frac_depth1       share of non-root nodes at depth 1
  max_depth, mean_depth
  virality          structural virality (Goel et al., 2016) = mean distance between node pairs;
                    in a tree the sum over edges of 2*s*(n-s) / (n*(n-1)), O(n)
  frac_branch       share of non-root nodes with at least one child (intermediate hubs / branching)

On MC-Fake the root is VIRTUAL (the article itself); source tweets and posts without a known parent are attached to
the root. The same measures are therefore also given for the "largest cascade" (the root's largest subtree), the
closest counterpart of a single-source ego graph on UPFD.

Relation to the label: AUC of each measure for separating fake articles (Mann-Whitney), on the MIXED subset
(no source leakage) and size-controlled (mean AUC within 5 equal-frequency bins of n).

Usage:
    python -m src.data.graph_structure_stats data/processed/mcfake/graphs.pkl
"""

import collections
import pickle
import statistics
import sys

METRICS = ["n", "root_deg_norm", "frac_depth1", "max_depth", "mean_depth", "virality", "frac_branch"]


def tree_stats(n, edges):
    """edges: list of (parent, child), root = 0, a tree (every non-root node has one parent)."""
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
    """The root's largest subtree -> (n', edges') renumbered, root = the root of that subtree."""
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
    """Mann-Whitney AUC (ties count 0.5), pos = scores of fake items."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2  # 1-based mean rank
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def q(vals, p):
    v = sorted(x for x in vals if x == x)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def summarize(rows, title):
    print(f"\n## {title}  (graphs: {len(rows)})")
    print(f"{'measure':<14}{'mean':>9}{'median':>9}{'p10':>9}{'p90':>9}")
    for m in METRICS:
        vals = [r[m] for r in rows if r[m] == r[m]]
        print(f"{m:<14}{statistics.fmean(vals):>9.3f}{q(vals, .5):>9.3f}{q(vals, .1):>9.3f}{q(vals, .9):>9.3f}")


def label_auc(rows, labels, title, bins=5):
    print(f"\n## {title}: AUC for separating fake articles (raw | mean within {bins} bins of n)")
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
        print(f"{m:<14}{raw:>8.3f} |{w:>7.3f}" + ("" if m != "n" else "   (n ~constant within bins)"))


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
    print(f"MC-Fake: {G['num_news']} articles, MIXED {sum(is_mixed)}; "
          f"truncated at {G['max_posts']} posts: {trunc} ({trunc / G['num_news']:.1%})")

    sel = lambda rows, f: [r for r, ok in zip(rows, f) if ok]
    summarize(full_rows, "Full graph (virtual root + all posts) - FULL")
    summarize(casc_rows, "Largest cascade (subtree of one source tweet) - FULL")
    for name, rows in (("Full graph", full_rows), ("Largest cascade", casc_rows)):
        for lbl, v in (("real", 0), ("fake", 1)):
            summarize(sel(rows, [m and l == v for m, l in zip(is_mixed, lab)]), f"{name} - MIXED {lbl}")
    mlab = [l for l, m in zip(lab, is_mixed) if m]
    label_auc(sel(full_rows, is_mixed), mlab, "Full graph - MIXED")
    label_auc(sel(casc_rows, is_mixed), mlab, "Largest cascade - MIXED")

    print("\n## Per topic (full graph, FULL): median root_deg_norm / frac_depth1 / max_depth / n")
    for t in sorted(set(G["topic"])):
        rows = [r for r, tt in zip(full_rows, G["topic"]) if tt == t]
        print(f"{t:<12}{len(rows):>7}  {q([r['root_deg_norm'] for r in rows], .5):.3f}  "
              f"{q([r['frac_depth1'] for r in rows], .5):.3f}  {q([r['max_depth'] for r in rows], .5):>3}  "
              f"{q([r['n'] for r in rows], .5):>4}")


if __name__ == "__main__":
    main(sys.argv[1])

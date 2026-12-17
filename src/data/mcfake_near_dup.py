"""E2: share of near-identical train-test content on MC-Fake + text kNN probe.

Mu et al. (2023): under random splits, 16-30% of test posts have a near-identical post in training.
Here the same measurement for MC-Fake articles, on the splits of the MC-Fake experiments:

  baslik_ayni   share of test articles whose normalised title (lower case, whitespace) occurs verbatim in training
  cos>=0.9/0.8  share of test articles whose nearest training neighbour by TF-IDF cosine of title + text
                (first 3000 characters) is above this threshold
  etiket_uyum   among test articles with cos >= 0.9, share whose nearest neighbour has the same label
  kNN F1/AUC    k=10, similarity-weighted fake share balanced by the class prior (threshold 0.5).
                A simple "text shortcut" probe, comparable to a sentence-embedding text model.
  kNN AUC (cos<0.8)  the same probe, only on test articles without a near duplicate in training.

The TF-IDF vocabulary is built on all articles (unlabelled, transductive; IDF weights only).

Usage:
    python -m src.data.mcfake_near_dup data/processed/mcfake/graphs.pkl data/processed/mcfake/texts.pkl [--seeds 5]
"""

import argparse
import collections
import pickle
import statistics as S
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score

from src.data.mcfake_meta_probe import Splits

K = 10
CHUNK = 1000


def nearest(X, tr, te, k=K):
    """The k nearest training neighbours of every test article: (similarity, training index), descending."""
    Xtr = X[tr].T.tocsc()
    sims = np.empty((len(te), k), dtype=np.float32)
    nbr = np.empty((len(te), k), dtype=np.int64)
    for a in range(0, len(te), CHUNK):
        M = (X[te[a:a + CHUNK]] @ Xtr).toarray()
        part = np.argpartition(-M, k, axis=1)[:, :k]
        ps = np.take_along_axis(M, part, axis=1)
        order = np.argsort(-ps, axis=1)
        sims[a:a + CHUNK] = np.take_along_axis(ps, order, axis=1)
        nbr[a:a + CHUNK] = tr[np.take_along_axis(part, order, axis=1)]
    return sims, nbr


def evaluate(D, X, titles, tr, te):
    y = D.y
    sims, nbr = nearest(X, tr, te)
    pi = y[tr].mean()
    w = np.maximum(sims, 0)
    wf = (w * (y[nbr] == 1)).sum(1) / pi
    wr = (w * (y[nbr] == 0)).sum(1) / (1 - pi)
    score = np.where(wf + wr > 0, wf / np.maximum(wf + wr, 1e-12), 0.5)
    yt = y[te]
    top = sims[:, 0]
    dup9, dup8 = top >= 0.9, top >= 0.8
    tr_titles = {titles[i] for i in tr}
    auc = lambda m: roc_auc_score(yt[m], score[m]) if len(np.unique(yt[m])) == 2 else float("nan")
    return {
        "baslik_ayni": float(np.mean([titles[i] in tr_titles for i in te])),
        "cos>=0.9": float(dup9.mean()),
        "cos>=0.8": float(dup8.mean()),
        "etiket_uyum": float((y[nbr[dup9, 0]] == yt[dup9]).mean()) if dup9.any() else float("nan"),
        "kNN_F1": f1_score(yt, (score > 0.5).astype(int), labels=[0, 1], average="macro", zero_division=0),
        "kNN_AUC": auc(np.ones(len(te), dtype=bool)),
        "kNN_AUC_cos<0.8": auc(~dup8),
        "test_fake": float(yt.mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs_pkl")
    ap.add_argument("texts_pkl")
    ap.add_argument("--seeds", type=int, default=5, help="number of random-split seeds (1 for topic splits)")
    args = ap.parse_args()
    t0 = time.time()
    D = Splits(args.graphs_pkl)
    with open(args.texts_pkl, "rb") as f:
        T = pickle.load(f)
    docs = [(T[nid][0] + "\n" + T[nid][1][:3000]) for nid in D.news_id]
    titles = [" ".join(T[nid][0].lower().split()) for nid in D.news_id]
    X = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english",
                        dtype=np.float32).fit_transform(docs)
    print(f"TF-IDF: {X.shape}, {X.nnz} nnz ({time.time() - t0:.0f} s)")

    rows = []
    for spec in D.specs():
        if spec["P"] == "P5":
            continue
        for seed in range(args.seeds if spec["group"] == "random" else 1):
            tr, _, te = D.get_split(spec, seed)
            rows.append({"P": spec["P"], "group": spec["group"], "split": spec["name"], "seed": seed,
                         **evaluate(D, X, titles, tr, te)})
        print(f"  {spec['P']}/{spec['name']:16s} done ({time.time() - t0:.0f} s)")

    keys = ["baslik_ayni", "cos>=0.9", "cos>=0.8", "etiket_uyum", "kNN_F1", "kNN_AUC", "kNN_AUC_cos<0.8"]
    print(f"\n## Summary (mean over seeds; LOTO/PSIN = mean over splits)\n{'':12s}" + "".join(f"{k:>16s}" for k in keys))
    for P, g in (("P1", "random"), ("P2", "random"), ("P3", "loto"), ("P4", "loto"), ("P3", "psin"), ("P4", "psin")):
        sel = [r for r in rows if r["P"] == P and r["group"] == g]
        line = f"{P + ' ' + g:12s}"
        for k in keys:
            per_seed = collections.defaultdict(list)
            for r in sel:
                if r[k] == r[k]:
                    per_seed[r["seed"]].append(r[k])
            v = [S.fmean(x) for x in per_seed.values()]
            line += f"{S.fmean(v) if v else float('nan'):>11.3f}" + (f" sd{S.stdev(v):.2f}" if len(v) > 1 else "      ")
        print(line)
    print(f"\n## Per LOTO fold\n{'':22s}{'test fake':>10s}" + "".join(f"{k:>16s}" for k in keys))
    for P in ("P3", "P4"):
        for r in [r for r in rows if r["P"] == P and r["group"] == "loto"]:
            print(f"{P + ' ' + r['split']:22s}{r['test_fake']:>10.1%}" + "".join(f"{r[k]:>16.3f}" for k in keys))
    print(f"\ntime: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

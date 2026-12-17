"""E4: train-test user overlap on MC-Fake + user-neighbourhood label probe.

Question: an earlier transductive hybrid model gained on FULL leave-one-topic-out (P3), and we attributed this
to "the user neighbourhood carries the source", without testing it directly. Here there is no training: how well
does the fake share of a test article's users in the TRAINING articles predict the label on its own?

  kapsama_any   coverage: share of test articles with at least one user who also occurs in a training article
  kapsama_hub   same, but only users that occur in >= 3 articles of the subset (hub users)
  gorulen_pay   mean share of a test article's hub users that were seen in training
  neighbour AUC score = sum_u fake_train(u) / sum_u n_train(u), u = the test article's hub users
                (an uncovered article -> training fake share). All test articles + covered test articles only.
  neighbour AUC (MIXED-source test)  on P1/P3: only on test articles from MIXED sources.
                If the signal comes from separating the `Real*` sources, it drops here.

Usage:
    python -m src.data.mcfake_user_overlap data/processed/mcfake/graphs.pkl [--seeds 5] [--min-news 3]
"""

import argparse
import collections
import statistics as S
import time

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score

from src.data.mcfake_meta_probe import Splits


def news_user_matrix(D):
    """Binary article x user CSR matrix (FULL)."""
    up = np.frombuffer(D.G["users_ptr"], dtype=np.int64)
    users = np.frombuffer(D.G["news_users"], dtype=np.int64)
    uid, col = np.unique(users, return_inverse=True)
    row = np.repeat(np.arange(D.n), np.diff(up))
    A = sp.csr_matrix((np.ones(len(col), dtype=np.float32), (row, col)), shape=(D.n, len(uid)))
    A.data[:] = 1.0  # a user repeated within the same article -> 1
    A.sum_duplicates()
    A.data[:] = 1.0
    return A


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else float("nan")


def evaluate(D, A, hub_mask, tr, te):
    y = D.y
    A_tr, A_te = A[tr], A[te]
    n_tr_u = np.asarray(A_tr.sum(axis=0)).ravel()            # training articles per user
    fake_tr_u = np.asarray(A_tr.T @ y[tr].astype(np.float32)).ravel()
    seen = n_tr_u > 0
    A_te_hub = A_te[:, hub_mask]
    hub_cnt = np.asarray(A_te_hub.sum(axis=1)).ravel()
    seen_hub = np.asarray(A_te_hub @ seen[hub_mask].astype(np.float32)).ravel()
    seen_any = np.asarray(A_te @ seen.astype(np.float32)).ravel()
    num = np.asarray(A_te_hub @ fake_tr_u[hub_mask]).ravel()
    den = np.asarray(A_te_hub @ n_tr_u[hub_mask]).ravel()
    covered = den > 0
    score = np.where(covered, num / np.maximum(den, 1), y[tr].mean())
    yt = y[te]
    mixed_te = np.isin(D.source[te], [D.sources.index(s) for s in D.G["mixed_sources"]])
    return {
        "kapsama_any": float((seen_any > 0).mean()),
        "kapsama_hub": float(covered.mean()),
        "gorulen_pay": float(np.mean(np.where(hub_cnt > 0, seen_hub / np.maximum(hub_cnt, 1), 0.0))),
        "auc": auc(yt, score),
        "auc_kapsanan": auc(yt[covered], score[covered]) if covered.sum() > 1 else float("nan"),
        "auc_mixed_te": auc(yt[mixed_te], score[mixed_te]) if mixed_te.sum() > 1 else float("nan"),
        "test_fake": float(yt.mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs_pkl")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--min-news", type=int, default=3, help="hub-user threshold (number of articles; default 3)")
    args = ap.parse_args()
    t0 = time.time()
    D = Splits(args.graphs_pkl)
    A = news_user_matrix(D)
    print(f"{D.n} articles, {A.shape[1]} users, {A.nnz} article-user pairs ({time.time() - t0:.0f} s)")
    hub = {name: np.asarray(A[sub].sum(axis=0)).ravel() >= args.min_news for name, sub in D.subsets.items()}
    print("hub users (>= %d articles): " % args.min_news + ", ".join(f"{k} {v.sum()}" for k, v in hub.items()))

    rows = []
    for spec in D.specs():
        if spec["P"] == "P5":
            continue  # same training as P4; subsampling the test set does not change coverage
        for seed in range(args.seeds):
            tr, _, te = D.get_split(spec, seed)
            rows.append({"P": spec["P"], "group": spec["group"], "split": spec["name"], "seed": seed,
                         **evaluate(D, A, hub[spec["subset"]], tr, te)})

    keys = ["kapsama_any", "kapsama_hub", "gorulen_pay", "auc", "auc_kapsanan", "auc_mixed_te"]
    print(f"\n## Summary (mean over seeds; LOTO/PSIN = mean over splits)\n{'':12s}" + "".join(f"{k:>14s}" for k in keys))
    for P, g in (("P1", "random"), ("P2", "random"), ("P3", "loto"), ("P4", "loto"), ("P3", "psin"), ("P4", "psin")):
        sel = [r for r in rows if r["P"] == P and r["group"] == g]
        line = f"{P + ' ' + g:12s}"
        for k in keys:
            per_seed = collections.defaultdict(list)
            for r in sel:
                if r[k] == r[k]:
                    per_seed[r["seed"]].append(r[k])
            v = [S.fmean(x) for x in per_seed.values()]
            line += f"{S.fmean(v) if v else float('nan'):>10.3f}" + (f" sd{S.stdev(v):.2f}" if len(v) > 1 else "      ")
        print(line)
    print(f"\n## Per LOTO fold (mean over seeds)\n{'':22s}{'test fake':>10s}" + "".join(f"{k:>14s}" for k in keys))
    for P in ("P3", "P4"):
        for split in sorted({r["split"] for r in rows if r["P"] == P and r["group"] == "loto"}):
            sel = [r for r in rows if r["P"] == P and r["split"] == split]
            line = f"{P + ' ' + split:22s}{S.fmean(r['test_fake'] for r in sel):>10.1%}"
            for k in keys:
                v = [r[k] for r in sel if r[k] == r[k]]
                line += f"{S.fmean(v) if v else float('nan'):>14.3f}"
            print(line)
    print(f"\ntime: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

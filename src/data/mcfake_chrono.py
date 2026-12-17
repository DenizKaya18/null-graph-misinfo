"""E5: chronological splits on MC-Fake.

Time = Snowflake time of the first post (as in E1). Time is NOT a model input; it only defines the split
(the zaman_mutlak (absolute time) probe is reported for comparison). Train / val / test = first 70% / next 15% /
last 15% in time.

  C1 FULL global       all articles sorted by time
  C2 MIXED global      same, MIXED subset
  C3 FULL within-source  the last 15% of each source collection is the test set ("unseen period"; source and
                       topic are present in training, so this is the separable time axis)
  C4 MIXED within-source

In the global split the test period changes the source / topic distribution (on FULL the test set is almost
entirely Covid): the report gives the source and topic distribution of the test set. Probes are training-free
or light (as in E1 / E2 / E4): trivial baselines, relative-metadata HGB, absolute-time HGB, TF-IDF kNN, user
neighbourhood. Reference: P1 / P2 (random).

Usage:
    python -m src.data.mcfake_chrono data/processed/mcfake/graphs.pkl data/processed/mcfake/texts.pkl [--seeds 5]
"""

import argparse
import collections
import pickle
import statistics as S
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data import mcfake_near_dup as E2
from src.data import mcfake_user_overlap as E4
from src.data.mcfake_meta_probe import Data, TRAIN_FRAC, VAL_FRAC, probe

MODELS = ["majority", "topic", "source", "stratified", "goreli_hepsi", "zaman_mutlak", "metin_kNN", "kullanici"]


def chrono(t, idx):
    o = idx[np.argsort(t[idx], kind="stable")]
    a, b = int(len(o) * TRAIN_FRAC), int(len(o) * (TRAIN_FRAC + VAL_FRAC))
    return o[:a], o[a:b], o[b:]


def specs(D, t):
    out = {}
    for P, sub in (("C1", "FULL"), ("C2", "MIXED")):
        out[P] = (sub, chrono(t, D.subsets[sub]))
    for P, sub in (("C3", "FULL"), ("C4", "MIXED")):
        parts = ([], [], [])
        idx = D.subsets[sub]
        for s in np.unique(D.source[idx]):
            for p, x in zip(parts, chrono(t, idx[D.source[idx] == s])):
                p.append(x)
        out[P] = (sub, tuple(np.sort(np.concatenate(p)) for p in parts))
    for P, sub in (("P1", "FULL"), ("P2", "MIXED")):  # reference: the random split of the MC-Fake experiments, seed 0
        out[P] = (sub, D.split_random(D.subsets[sub], 0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs_pkl")
    ap.add_argument("texts_pkl")
    ap.add_argument("--seeds", type=int, default=5, help="number of HGB / stratified seeds (splits are deterministic)")
    args = ap.parse_args()
    t0 = time.time()
    D = Data(args.graphs_pkl)
    t = D.X["zaman_mutlak"][:, 0]
    with open(args.texts_pkl, "rb") as f:
        T = pickle.load(f)
    docs = [(T[nid][0] + "\n" + T[nid][1][:3000]) for nid in D.news_id]
    titles = [" ".join(T[nid][0].lower().split()) for nid in D.news_id]
    X_txt = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english",
                            dtype=np.float32).fit_transform(docs)
    A = E4.news_user_matrix(D)
    hub = {name: np.asarray(A[sub].sum(axis=0)).ravel() >= 3 for name, sub in D.subsets.items()}
    print(f"ready ({time.time() - t0:.0f} s)")

    rows = []
    for P, (sub, (tr, va, te)) in specs(D, t).items():
        src_te = collections.Counter(np.array(D.sources)[D.source[te]])
        top_te = collections.Counter(np.array(D.topics)[D.topic[te]])
        print(f"\n{P} ({sub}): train {len(tr)}, test {len(te)}, fake share train / test {D.y[tr].mean():.3f} / {D.y[te].mean():.3f}, "
              f"test day range {t[te].min():.0f}-{t[te].max():.0f} (train {t[tr].min():.0f}-{t[tr].max():.0f})")
        print("  test topics: " + ", ".join(f"{k} {v / len(te):.1%}" for k, v in top_te.most_common()))
        print("  test sources: " + ", ".join(f"{k} {v / len(te):.1%}" for k, v in src_te.most_common()))
        print(f"  test source seen in training: {np.isin(D.source[te], D.source[tr]).mean():.1%}")
        base = {"P": P, "test_fake": float(D.y[te].mean())}
        for seed in range(args.seeds):
            for m, (f1, auc) in D.trivials(tr, te, seed).items():
                rows.append({**base, "seed": seed, "model": m, "f1": f1, "auc": auc})
            for fs in ("goreli_hepsi", "zaman_mutlak"):
                (f1, auc), _ = probe(D.X[fs], D.y, tr, te, seed)
                rows.append({**base, "seed": seed, "model": fs, "f1": f1, "auc": auc})
        r = E2.evaluate(D, X_txt, titles, tr, te)
        rows.append({**base, "seed": 0, "model": "metin_kNN", "f1": r["kNN_F1"], "auc": r["kNN_AUC"],
                     "cos>=0.9": r["cos>=0.9"]})
        r = E4.evaluate(D, A, hub[sub], tr, te)
        rows.append({**base, "seed": 0, "model": "kullanici", "f1": float("nan"), "auc": r["auc"],
                     "kapsama_hub": r["kapsama_hub"], "gorulen_pay": r["gorulen_pay"]})
        print(f"  near duplicates (cos>=0.9) {rows[-2]['cos>=0.9']:.1%} | hub-user coverage {r['kapsama_hub']:.1%}, "
              f"seen share {r['gorulen_pay']:.1%} ({time.time() - t0:.0f} s)")

    def agg(P, m, key):
        v = [r[key] for r in rows if r["P"] == P and r["model"] == m]
        return S.fmean(v) if v else float("nan")

    for key, title in (("f1", "macro-F1"), ("auc", "AUC")):
        print(f"\n## {title} (HGB / stratified: mean over {args.seeds} seeds; kNN / user neighbourhood deterministic)")
        print(f"{'':6s}" + "".join(f"{m:>14s}" for m in MODELS))
        for P in ("P1", "C1", "C3", "P2", "C2", "C4"):
            print(f"{P:6s}" + "".join(f"{agg(P, m, key):>14.3f}" for m in MODELS))
    print(f"\ntime: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

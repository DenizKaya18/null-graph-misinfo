"""E6: prior (label shift) estimation and correction on MC-Fake.

Finding of E1: the fake share predicted by the relative-metadata probe does not track the test prior (P4 Politics
true 69% -> predicted 56%, Health 33% -> 58%). Question: does estimating the prior from the unlabelled test set and
shifting the decision threshold (Saerens et al., 2002 EM; the FADE / BBSE family) work on unseen topics?
The label-shift assumption (p(x|y) fixed) is already violated under a topic shift; this is what we want to measure.

Models (both trained unweighted -> posteriors at the training prior; Platt calibration on val):
  meta   HGB on E1's goreli_hepsi (all relative metadata) features (all text-free information our models see)
  metin  (text) TF-IDF (title + text[:3000], as in E2) + logistic regression; a cheap proxy for a text model

Prior estimates (without test labels):
  CC   classify-and-count at threshold 0.5      PCC  mean posterior
  ACC  CC corrected with val TPR/FPR (the binary case of BBSE)
  EM   Saerens EM (posterior <-> prior iteration)

Decision rules (2-class macro-F1, labels=[0,1]):
  ham (raw)          p > 0.5 (training prior)      dengeli (balanced)  p > pi_tr (prior corrected to 0.5 = class_weight)
  EM / ACC           posterior corrected to the estimated test prior > 0.5
  kehanet (oracle)   posterior corrected to the TRUE test prior > 0.5 (upper bound; uses test labels)
AUC is unaffected by the correction (monotone transform); reported once.

Usage:
    python -m src.data.mcfake_prior_shift data/processed/mcfake/graphs.pkl data/processed/mcfake/texts.pkl [--seeds 5]
"""

import argparse
import collections
import pickle
import statistics as S
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from src.data.mcfake_meta_probe import Data

EPS = 1e-6
ESTIMATORS = ["CC", "PCC", "ACC", "EM"]
RULES = ["ham", "dengeli", "ACC", "EM", "kehanet"]


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def shift(p, pi_from, pi_to):
    """Move a posterior from the training prior to pi_to (Saerens et al., 2002, eq. 2.4)."""
    pi_to = float(np.clip(pi_to, EPS, 1 - EPS))
    a = p * pi_to / pi_from
    b = (1 - p) * (1 - pi_to) / (1 - pi_from)
    return a / (a + b)


def em_prior(p, pi_tr, n_iter=1000, tol=1e-8):
    pi = pi_tr
    for _ in range(n_iter):
        new = shift(p, pi_tr, pi).mean()
        if abs(new - pi) < tol:
            break
        pi = new
    return float(pi)


def fit_predict(kind, X, y, tr, va, te, seed):
    """Unweighted model + Platt calibration on val -> (val probability, test probability)."""
    if kind == "meta":
        clf = HistGradientBoostingClassifier(random_state=seed).fit(X[tr], y[tr])
    else:
        clf = LogisticRegression(C=4.0, max_iter=2000).fit(X[tr], y[tr])
    raw_va, raw_te = clf.predict_proba(X[va])[:, 1], clf.predict_proba(X[te])[:, 1]
    platt = LogisticRegression(C=1e4).fit(logit(raw_va)[:, None], y[va])
    return platt.predict_proba(logit(raw_va)[:, None])[:, 1], platt.predict_proba(logit(raw_te)[:, None])[:, 1]


def evaluate(y, tr, va, te, p_va, p_te):
    pi_tr = y[tr].mean()  # Platt was fitted on val; val and train share a distribution (stratified / same topics)
    yt = y[te]
    tpr = (p_va[y[va] == 1] > 0.5).mean()
    fpr = (p_va[y[va] == 0] > 0.5).mean()
    cc = (p_te > 0.5).mean()
    est = {"CC": cc, "PCC": p_te.mean(),
           "ACC": float(np.clip((cc - fpr) / max(tpr - fpr, EPS), 0, 1)), "EM": em_prior(p_te, pi_tr)}
    f1 = lambda pred: f1_score(yt, pred.astype(np.int64), labels=[0, 1], average="macro", zero_division=0)
    preds = {"ham": p_te > 0.5, "dengeli": p_te > pi_tr,
             "ACC": shift(p_te, pi_tr, est["ACC"]) > 0.5, "EM": shift(p_te, pi_tr, est["EM"]) > 0.5,
             "kehanet": shift(p_te, pi_tr, yt.mean()) > 0.5}
    r = {"train_fake": float(pi_tr), "test_fake": float(yt.mean()),
         "auc": roc_auc_score(yt, p_te) if len(np.unique(yt)) == 2 else float("nan")}
    for k, v in est.items():
        r[f"pi_{k}"] = float(v)
    for k, v in preds.items():
        r[f"f1_{k}"] = f1(v)
        r[f"pf_{k}"] = float(v.mean())
    return r


def run(D, feats, n_seeds):
    rows = []
    t0 = time.time()
    for spec in D.specs():
        for seed in range(n_seeds):
            tr, va, te = D.get_split(spec, seed)
            for kind, X in feats.items():
                p_va, p_te = fit_predict(kind, X, D.y, tr, va, te, seed)
                rows.append({"P": spec["P"], "group": spec["group"], "split": spec["name"], "seed": seed,
                             "model": kind, **evaluate(D.y, tr, va, te, p_va, p_te)})
        print(f"  {spec['P']}/{spec['name']:16s} done ({time.time() - t0:.0f} s)")
    return rows


def agg(rows, P, g, model, key):
    per_seed = collections.defaultdict(list)
    for r in rows:
        if r["P"] == P and r["group"] == g and r["model"] == model and r[key] == r[key]:
            per_seed[r["seed"]].append(r[key])
    v = [S.fmean(x) for x in per_seed.values()]
    return (S.fmean(v), S.stdev(v) if len(v) > 1 else 0.0) if v else (float("nan"), 0.0)


def mae(rows, P, g, model, est):
    """|estimate - truth| per split -> mean over seeds."""
    per_seed = collections.defaultdict(list)
    for r in rows:
        if r["P"] == P and r["group"] == g and r["model"] == model:
            per_seed[r["seed"]].append(abs(r[f"pi_{est}"] - r["test_fake"]))
    return S.fmean(S.fmean(x) for x in per_seed.values())


def report(rows, models):
    plan = [("P1", "random"), ("P2", "random"), ("P3", "loto"), ("P4", "loto"), ("P5", "loto"),
            ("P3", "psin"), ("P4", "psin"), ("P5", "psin")]
    for m in models:
        print(f"\n## [{m}] prior estimation: mean |estimate - truth| (per split; 'train' = use pi_tr as the estimate)")
        print(f"{'':10s}{'AUC':>8s}{'train':>9s}" + "".join(f"{e:>9s}" for e in ESTIMATORS))
        for P, g in plan:
            per_seed = collections.defaultdict(list)
            for r in rows:
                if r["P"] == P and r["group"] == g and r["model"] == m:
                    per_seed[r["seed"]].append(abs(r["train_fake"] - r["test_fake"]))
            base = S.fmean(S.fmean(x) for x in per_seed.values())
            print(f"{P + ' ' + g:10s}{agg(rows, P, g, m, 'auc')[0]:>8.3f}{base:>9.3f}"
                  + "".join(f"{mae(rows, P, g, m, e):>9.3f}" for e in ESTIMATORS))
        print(f"\n## [{m}] macro-F1 per decision rule (mean over seeds; * = paired difference from dengeli (balanced) > 2 x seed std)")
        print(f"{'':10s}" + "".join(f"{k:>12s}" for k in RULES))
        for P, g in plan:
            line = f"{P + ' ' + g:10s}"
            ref = collections.defaultdict(list)
            for r in rows:
                if r["P"] == P and r["group"] == g and r["model"] == m:
                    ref[r["seed"]].append(r)
            for k in RULES:
                d = [S.fmean(x[f"f1_{k}"] - x["f1_dengeli"] for x in v) for v in ref.values()]
                star = "*" if k != "dengeli" and len(d) > 1 and abs(S.fmean(d)) > 2 * S.stdev(d) else " "
                line += f"{agg(rows, P, g, m, f'f1_{k}')[0]:>11.3f}{star}"
            print(line)

    print("\n## Per LOTO fold (mean over seeds): true | train | EM estimate | ACC estimate  ||  F1 balanced / EM / oracle")
    for P in ("P3", "P4", "P5"):
        for m in models:
            print(f"{P} [{m}]:")
            for split in sorted({r["split"] for r in rows if r["P"] == P and r["group"] == "loto"}):
                sel = [r for r in rows if r["P"] == P and r["split"] == split and r["model"] == m]
                f = lambda k: S.fmean(r[k] for r in sel)
                print(f"  {split:20s} {f('test_fake'):6.1%} | {f('train_fake'):6.1%} | {f('pi_EM'):6.1%} | {f('pi_ACC'):6.1%}"
                      f"  ||  {f('f1_dengeli'):.3f} / {f('f1_EM'):.3f} / {f('f1_kehanet'):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs_pkl")
    ap.add_argument("texts_pkl")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--models", default="meta,metin")
    ap.add_argument("--out", default=None, help="raw result rows (pickle)")
    args = ap.parse_args()
    t0 = time.time()
    D = Data(args.graphs_pkl)
    models = args.models.split(",")
    feats = {}
    if "meta" in models:
        feats["meta"] = D.X["goreli_hepsi"]
    if "metin" in models:
        with open(args.texts_pkl, "rb") as f:
            T = pickle.load(f)
        docs = [(T[nid][0] + "\n" + T[nid][1][:3000]) for nid in D.news_id]
        feats["metin"] = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english",
                                         dtype=np.float32).fit_transform(docs).tocsr()
        print(f"TF-IDF: {feats['metin'].shape} ({time.time() - t0:.0f} s)")
    rows = run(D, feats, args.seeds)
    if args.out:
        with open(args.out, "wb") as f:
            pickle.dump(rows, f)
    report(rows, list(feats))
    print(f"\ntime: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

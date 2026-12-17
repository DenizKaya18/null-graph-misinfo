"""E4: MC-Fake'te egitim-test kullanici ortusmesi + kullanici komsulugu etiket probu
(notes/path_a_sizinti_eksenleri.md -> E4, eksen B ve G).

Soru: 11'de transduktif Hibritin FULL LOTO'daki (P3) kazancini "kullanici komsulugu kaynagi tasiyor"
diye acikladik (H9), ama dogrudan test etmedik. Burada egitim yok: test haberinin kullanicilarinin
EGITIM haberlerindeki fake orani tek basina etiketi ne kadar tahmin ediyor?

  kapsama_any   en az bir kullanicisi bir egitim haberinde de gecen test haberi orani
  kapsama_hub   ayni, ama sadece alt kumede >= 3 haberde gecen kullanicilar (11'deki kullanici dugumleri)
  gorulen_pay   test haberinin hub kullanicilarindan egitimde gorulenlerin ortalama payi
  komsu AUC     skor = sum_u fake_egitim(u) / sum_u n_egitim(u), u = test haberinin hub kullanicilari
                (kapsanmayan haber -> egitim fake orani). Tum test + sadece kapsanan test haberleri.
  komsu AUC (MIXED kaynakli test)  P1/P3'te: test kumesinin sadece MIXED kaynakli haberleri uzerinde.
                Sinyal `Real*` kaynaklari ayirmaktan geliyorsa burada duser.

Kullanim:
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
    """Haber x kullanici ikili CSR matris (FULL)."""
    up = np.frombuffer(D.G["users_ptr"], dtype=np.int64)
    users = np.frombuffer(D.G["news_users"], dtype=np.int64)
    uid, col = np.unique(users, return_inverse=True)
    row = np.repeat(np.arange(D.n), np.diff(up))
    A = sp.csr_matrix((np.ones(len(col), dtype=np.float32), (row, col)), shape=(D.n, len(uid)))
    A.data[:] = 1.0  # ayni haberde tekrar eden kullanici -> 1
    A.sum_duplicates()
    A.data[:] = 1.0
    return A


def auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else float("nan")


def evaluate(D, A, hub_mask, tr, te):
    y = D.y
    A_tr, A_te = A[tr], A[te]
    n_tr_u = np.asarray(A_tr.sum(axis=0)).ravel()            # kullanici basina egitim haberi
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
    ap.add_argument("--min-news", type=int, default=3, help="hub kullanici esigi (11: 3)")
    args = ap.parse_args()
    t0 = time.time()
    D = Splits(args.graphs_pkl)
    A = news_user_matrix(D)
    print(f"{D.n} haber, {A.shape[1]} kullanici, {A.nnz} haber-kullanici ({time.time() - t0:.0f} sn)")
    hub = {name: np.asarray(A[sub].sum(axis=0)).ravel() >= args.min_news for name, sub in D.subsets.items()}
    print("hub kullanici (>= %d haber): " % args.min_news + ", ".join(f"{k} {v.sum()}" for k, v in hub.items()))

    rows = []
    for spec in D.specs():
        if spec["P"] == "P5":
            continue  # P4 ile ayni egitim; test alt ornegi kapsamayi degistirmez
        for seed in range(args.seeds):
            tr, _, te = D.get_split(spec, seed)
            rows.append({"P": spec["P"], "group": spec["group"], "split": spec["name"], "seed": seed,
                         **evaluate(D, A, hub[spec["subset"]], tr, te)})

    keys = ["kapsama_any", "kapsama_hub", "gorulen_pay", "auc", "auc_kapsanan", "auc_mixed_te"]
    print(f"\n## Ozet (seed ortalamasi, LOTO/PSIN = split ortalamasi)\n{'':12s}" + "".join(f"{k:>14s}" for k in keys))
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
    print(f"\n## LOTO fold bazinda (seed ortalamasi)\n{'':22s}{'test fake':>10s}" + "".join(f"{k:>14s}" for k in keys))
    for P in ("P3", "P4"):
        for split in sorted({r["split"] for r in rows if r["P"] == P and r["group"] == "loto"}):
            sel = [r for r in rows if r["P"] == P and r["split"] == split]
            line = f"{P + ' ' + split:22s}{S.fmean(r['test_fake'] for r in sel):>10.1%}"
            for k in keys:
                v = [r[k] for r in sel if r[k] == r[k]]
                line += f"{S.fmean(v) if v else float('nan'):>14.3f}"
            print(line)
    print(f"\nsure: {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()

"""E1: MC-Fake'te meta veri probu (notes/path_a_sizinti_eksenleri.md -> E1).

Soru: Etiketi, modelin hic "icerik" gormeden, sadece meta veriden ne kadar tahmin edebiliyoruz -
dagilim icinde (P1/P2) ve gorulmemis konu / konu+kaynakta (P3-P5)? Guide (notes/47) ve Wu & Hooi
(notes/46) bu problari sadece dagilim icinde calistiriyor; burada 09'un split'leriyle birebir ayni
protokollerde.

Ozellik kumeleri (hepsi graphs.pkl'den, metin / kaynak / URL yok):
  zaman_mutlak  ilk postun mutlak Snowflake zamani (gun). Pelrine 2021'in tweet ID probunun karsiligi.
                Modellerimizin girdisi DEGIL (kural: sadece goreli zaman); sizinti tabani olarak.
  etkilesim     log1p tum post sayisi + log1p omur (sn). Wu & Hooi'nin "etkilesim sayisi + zaman araligi" probu.
  graf_meta     kesilmis grafin yapisal olculeri (graph_structure_stats.tree_stats): n, kok derecesi,
                derinlik-1 orani, maks./ort. derinlik, viralite, dallanma orani.
  news_x        b''nin girdisi olan 10 boyutlu yayilim ozeti (referans: ayni bilgi, MLP yerine HGB).
  goreli_hepsi  etkilesim + graf_meta + news_x = modellerimizin gorebildigi tum metinsiz bilgi.
  hepsi+zaman   goreli_hepsi + zaman_mutlak.

Prob: HistGradientBoostingClassifier (09'un sizinti probuyla ayni sinif), class_weight='balanced'
(modellerin agirlikli CE'sinin karsiligi), varsayilan hiperparametreler, ayar yok, sadece egitim
kumesiyle egitilir (val kullanilmiyor). Esik 0.5 -> 2-sinif macro-F1 (labels=[0,1]) + AUC.
Trivial'lar ve split'ler 09 Bolum 4 ile birebir ayni (ayni seed'ler, ayni alt ornekleme).

Kullanim (sklearn + numpy gerekir; yerel scratch venv ya da Colab):
    python -m src.data.mcfake_meta_probe data/processed/mcfake/graphs.pkl [--seeds 5] [--out sonuc.pkl]
"""

import argparse
import pickle
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

from src.data.graph_structure_stats import METRICS as GRAPH_METRICS, tree_stats
from src.data.mcfake_snowflake import snowflake_to_ms

TRAIN_FRAC, VAL_FRAC = 0.7, 0.15
PSIN_SPLITS = {  # 09 ile ayni
    "psin1": (["Politics", "Entertainment", "Syria"], ["Health", "Covid"]),
    "psin2": (["Health", "Covid"], ["Politics", "Entertainment", "Syria"]),
    "psin3": (["Politics", "Entertainment", "Health"], ["Covid", "Syria"]),
}
FEATURE_SETS = ["zaman_mutlak", "etkilesim", "graf_meta", "news_x", "goreli_hepsi", "hepsi+zaman"]
TRIVIALS = ["majority", "topic", "source", "stratified"]

# 09 sonuclari (ogrenmenotlarim.md -> "[Faz 7 hazirlik] 09"; LOTO ortalamasi), karsilastirma icin
REF_BPRIME = {"P1": (0.544, 0.627), "P2": (0.553, 0.596), "P3": (0.517, 0.598),
              "P4": (0.508, 0.561), "P5": (0.527, 0.565)}


class Splits:
    """graphs.pkl meta verisi + 09'un split'leri ve trivial'lari (E2 / E4 de bunu kullaniyor)."""

    def __init__(self, path):
        with open(path, "rb") as f:
            G = pickle.load(f)
        assert G["version"] == 1, G["version"]
        self.G = G
        self.n = G["num_news"]
        self.news_id = G["news_id"]
        self.y = np.array(G["label"], dtype=np.int64)
        self.topics = sorted(set(G["topic"]))
        self.sources = sorted(set(G["data_name"]))
        self.topic = np.array([self.topics.index(t) for t in G["topic"]])
        self.source = np.array([self.sources.index(s) for s in G["data_name"]])
        is_mixed = np.isin(np.array(G["data_name"]), G["mixed_sources"])
        self.subsets = {"FULL": np.arange(self.n), "MIXED": np.where(is_mixed)[0]}
        assert len(self.subsets["FULL"]) == 28241 and len(self.subsets["MIXED"]) == 14528

    # --- 09 Bolum 4'un birebir kopyasi (y_np -> self.y, topic_np -> self.topic) ---
    def split_random(self, sub, seed):
        rng = np.random.default_rng(seed)
        parts = ([], [], [])
        for c in (0, 1):
            idx = sub[self.y[sub] == c].copy()
            rng.shuffle(idx)
            n_tr, n_va = int(len(idx) * TRAIN_FRAC), int(len(idx) * VAL_FRAC)
            for p, s in zip(parts, (idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:])):
                p.append(s)
        return tuple(np.sort(np.concatenate(p)) for p in parts)

    def split_topics(self, sub, test_topics, seed):
        rng = np.random.default_rng(seed)
        in_test = np.isin(self.topic[sub], [self.topics.index(t) for t in test_topics])
        trva = sub[~in_test].copy()
        rng.shuffle(trva)
        n_va = int(len(trva) * VAL_FRAC)
        return np.sort(trva[n_va:]), np.sort(trva[:n_va]), sub[in_test]

    def prior_match(self, tr, te, seed):
        rng = np.random.default_rng(10_000 + seed)
        pi = self.y[tr].mean()
        keep = []
        for t in np.unique(self.topic[te]):
            idx = te[self.topic[te] == t]
            fake, real = idx[self.y[idx] == 1], idx[self.y[idx] == 0]
            if len(fake) / len(idx) > pi:
                fake = rng.choice(fake, min(len(fake), int(round(pi / (1 - pi) * len(real)))), replace=False)
            else:
                real = rng.choice(real, min(len(real), int(round((1 - pi) / pi * len(fake)))), replace=False)
            keep += [fake, real]
        return np.sort(np.concatenate(keep))

    def specs(self):
        out = [{"P": "P1", "subset": "FULL", "group": "random", "name": "random", "test_topics": None},
               {"P": "P2", "subset": "MIXED", "group": "random", "name": "random", "test_topics": None}]
        for P, sub in (("P3", "FULL"), ("P4", "MIXED"), ("P5", "MIXED")):
            out += [{"P": P, "subset": sub, "group": "loto", "name": f"loto:{t}", "test_topics": [t]}
                    for t in self.topics]
            out += [{"P": P, "subset": sub, "group": "psin", "name": n, "test_topics": te}
                    for n, (_, te) in PSIN_SPLITS.items()]
        return out

    def get_split(self, spec, seed):
        sub = self.subsets[spec["subset"]]
        if spec["test_topics"] is None:
            tr, va, te = self.split_random(sub, seed)
        else:
            tr, va, te = self.split_topics(sub, spec["test_topics"], seed)
        if spec["P"] == "P5":
            te = self.prior_match(tr, te, seed)
        return tr, va, te

    def group_rule(self, group, tr, te):
        pred = np.full(len(te), np.bincount(self.y[tr], minlength=2).argmax())
        score = np.full(len(te), self.y[tr].mean())
        for g in np.unique(group[te]):
            m_tr, m_te = group[tr] == g, group[te] == g
            if m_tr.any():
                pred[m_te] = np.bincount(self.y[tr][m_tr], minlength=2).argmax()
                score[m_te] = self.y[tr][m_tr].mean()
        return scores(self.y[te], pred, score)

    def trivials(self, tr, te, seed):
        rng = np.random.default_rng(20_000 + seed)
        s = rng.random(len(te))
        return {"majority": self.group_rule(np.zeros(self.n, dtype=np.int64), tr, te),
                "topic": self.group_rule(self.topic, tr, te), "source": self.group_rule(self.source, tr, te),
                "stratified": scores(self.y[te], (s < self.y[tr].mean()).astype(np.int64), s)}


class Data(Splits):
    def __init__(self, path):
        t0 = time.time()
        super().__init__(path)
        G = self.G
        pp, ep = G["post_ptr"], G["edge_ptr"]
        news_x = np.frombuffer(G["news_x"], dtype=np.float32).reshape(self.n, -1).astype(np.float64)
        # dugum 0 = sanal kok; dugum 1 = zamana gore ilk post
        t_first = np.array([snowflake_to_ms(G["post_id"][pp[k] + 1]) for k in range(self.n)], dtype=np.float64)
        t_first = (t_first - t_first.min()) / 86_400_000.0
        graph = np.empty((self.n, len(GRAPH_METRICS)))
        src, dst = G["edge_src"], G["edge_dst"]
        for k in range(self.n):
            st, _, _ = tree_stats(pp[k + 1] - pp[k], list(zip(src[ep[k]:ep[k + 1]], dst[ep[k]:ep[k + 1]])))
            graph[k] = [st[m] for m in GRAPH_METRICS]  # n < 2 -> NaN; HGB NaN'i dogal isliyor
        inter = np.column_stack([np.log1p(np.array(G["n_posts_full"], dtype=np.float64)), news_x[:, 6]])
        rel = np.column_stack([inter, graph, news_x])
        self.X = {"zaman_mutlak": t_first[:, None], "etkilesim": inter, "graf_meta": graph, "news_x": news_x,
                  "goreli_hepsi": rel, "hepsi+zaman": np.column_stack([rel, t_first])}
        print(f"veri: {self.n} haber, ozellikler hazir ({time.time() - t0:.0f} sn)")


def scores(true, pred, score):
    f1 = f1_score(true, pred, labels=[0, 1], average="macro", zero_division=0)
    auc = roc_auc_score(true, score) if len(np.unique(true)) == 2 else float("nan")
    return f1, auc


def probe(X, y, tr, te, seed):
    clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
    clf.fit(X[tr], y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    return scores(y[te], (p > 0.5).astype(np.int64), p), float((p > 0.5).mean())


def run(D, n_seeds):
    rows = []
    t0 = time.time()
    for spec in D.specs():
        for seed in range(n_seeds):
            tr, _, te = D.get_split(spec, seed)
            base = {"P": spec["P"], "group": spec["group"], "split": spec["name"], "seed": seed,
                    "test_fake": float(D.y[te].mean()), "train_fake": float(D.y[tr].mean())}
            for t, (f1, auc) in D.trivials(tr, te, seed).items():
                rows.append({**base, "model": t, "f1": f1, "auc": auc, "pred_fake": float("nan")})
            for fs in FEATURE_SETS:
                (f1, auc), pf = probe(D.X[fs], D.y, tr, te, seed)
                rows.append({**base, "model": fs, "f1": f1, "auc": auc, "pred_fake": pf})
        print(f"  {spec['P']}/{spec['name']:16s} tamam ({time.time() - t0:.0f} sn)")
    return rows


def report(rows):
    import collections
    import statistics as S

    def agg(P, group, model, key):
        """Seed basina split ortalamasi -> (seed ortalamasi, seed std)."""
        per_seed = collections.defaultdict(list)
        for r in rows:
            if r["P"] == P and r["group"] == group and r["model"] == model:
                per_seed[r["seed"]].append(r[key])
        vals = [S.fmean(v) for v in per_seed.values()]
        return S.fmean(vals), (S.stdev(vals) if len(vals) > 1 else 0.0), vals

    models = TRIVIALS + FEATURE_SETS
    plan = [("P1", "random"), ("P2", "random"), ("P3", "loto"), ("P4", "loto"), ("P5", "loto"),
            ("P3", "psin"), ("P4", "psin"), ("P5", "psin")]
    for key, title in (("f1", "macro-F1"), ("auc", "AUC")):
        print(f"\n## {title} (seed ortalamasi; LOTO/PSIN = split ortalamasi)")
        print(f"{'':10s}" + "".join(f"{m:>13s}" for m in models) + f"{'b_(09)':>9s}")
        for P, g in plan:
            line = f"{P + ' ' + g:10s}"
            for m in models:
                line += f"{agg(P, g, m, key)[0]:>13.3f}"
            ref = REF_BPRIME[P][0 if key == "f1" else 1] if g in ("random", "loto") else float("nan")
            print(line + f"{ref:>9.3f}")

    print("\n## Prob - stratified (macro-F1) ve AUC - 0.5; * = |ort| > 2 x seed std (paired)")
    print(f"{'':10s}" + "".join(f"{m:>16s}" for m in FEATURE_SETS))
    for P, g in plan:
        _, _, strat = agg(P, g, "stratified", "f1")
        line_f, line_a = f"{P + ' ' + g:10s}", f"{'  AUC':10s}"
        for m in FEATURE_SETS:
            _, _, v = agg(P, g, m, "f1")
            d = [a - b for a, b in zip(v, strat)]
            mu, sd = S.fmean(d), (S.stdev(d) if len(d) > 1 else 0.0)
            line_f += f"{mu:>+15.3f}{'*' if abs(mu) > 2 * sd else ' '}"
            _, _, va = agg(P, g, m, "auc")
            mu, sd = S.fmean(va) - 0.5, (S.stdev(va) if len(va) > 1 else 0.0)
            line_a += f"{mu:>+15.3f}{'*' if abs(mu) > 2 * sd else ' '}"
        print(line_f)
        print(line_a)

    print("\n## LOTO fold bazinda (seed ortalamasi): test fake% | tahmin fake% | F1 / AUC  (goreli_hepsi, zaman_mutlak)")
    for P in ("P3", "P4", "P5"):
        print(f"{P}:")
        for split in sorted({r["split"] for r in rows if r["P"] == P and r["group"] == "loto"}):
            sel = lambda m: [r for r in rows if r["P"] == P and r["split"] == split and r["model"] == m]
            gr, tm = sel("goreli_hepsi"), sel("zaman_mutlak")
            st = sel("stratified")
            print(f"  {split:20s} {S.fmean(r['test_fake'] for r in gr):6.1%} | {S.fmean(r['pred_fake'] for r in gr):6.1%}"
                  f" | goreli {S.fmean(r['f1'] for r in gr):.3f} / {S.fmean(r['auc'] for r in gr):.3f}"
                  f" | zaman {S.fmean(r['f1'] for r in tm):.3f} / {S.fmean(r['auc'] for r in tm):.3f}"
                  f" | strat F1 {S.fmean(r['f1'] for r in st):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graphs_pkl")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=None, help="ham sonuc satirlari (pickle)")
    args = ap.parse_args()
    D = Data(args.graphs_pkl)
    rows = run(D, args.seeds)
    if args.out:
        with open(args.out, "wb") as f:
            pickle.dump(rows, f)
    report(rows)


if __name__ == "__main__":
    main()

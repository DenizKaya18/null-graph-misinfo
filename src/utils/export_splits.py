"""Split ID'lerinin disa aktarimi (tekrarlanabilirlik, danisman sorusu 7): makaledeki her deneyin egitim / dogrulama /
test kumelerini orijinal kimliklerle (haber ID, kaynak tweet ID, Weibo olay ID) dosyaya yazar.

Yeni bolme mantigi YOK: deneylerin kendi split fonksiyonlari ayni seed'lerle cagrilir, boylece dosyadaki split'ler
modellerin gordugu split'lerin aynisidir.
  mcfake         mcfake_meta_probe.Splits.specs / get_split (E1, E4, E6, E7, E8; P1-P5, 5 seed) + mcfake_chrono (C1-C4)
  pheme_hgb      pheme_deep_threads.hgb_splits (E9 HGB; gorev x alt kume; random 70/30 5 seed + LOEO)
  pheme_gnn      pheme_deep_threads.gnn_specs (E9 GNN, E13 dil modelleri; random 70/15/15 + LOEO, 5 seed; ft ilk 3 seed)
  twitter15/16   twitter1516_probe.build + hgb_splits (E10 HGB, ham agaclar)
  weibo          weibo_probe.build + hgb_splits (E11 HGB, ham agaclar, yalniz rumour)
  bigcn_*        bigcn_event_split.specs (E12, E14 Bi-GCN; havuz x random 5 kat / olay-iddia katmanlari, 3 seed)

Cikti (--out, varsayilan splits/): her aile icin <aile>.csv.gz (genis bicim: satir = ornek, sutun = split; hucre
tr / va / te, bos = o split'te kullanilmiyor) + manifest.json (split basina boyutlar, rol basina SHA-256, grup
ortusme sayilari) + README.md (elle yazilir).

Kontroller (her split'te): tr / va / te ortusmez; grup bilgisi olan ailelerde testteki ve dogrulamadaki orneklerin
grubu egitimde kac kez goruluyor (manifest: te_grp_in_tr, va_grp_in_tr). Ikinci cagri ayni ciktiyi vermeli
(--twice: deterministiklik). --check-rows: HGB satirlarindaki n_te ile karsilastirma (E10 / E11 sonuc dosyalari).

Kullanim (yerel; PHEME Colab'da, parsed_threads.pkl Drive'da):
    python -m src.utils.export_splits mcfake --graphs data/processed/mcfake/graphs.pkl
    python -m src.utils.export_splits twitter15 [--check-rows data/processed/e10/e10_t15.pkl]
    python -m src.utils.export_splits weibo [--check-rows data/processed/e11/e11_weibo.pkl]
    python -m src.utils.export_splits bigcn_t15 --cache data/processed/e12/t15.pkl
    python -m src.utils.export_splits pheme --threads <Drive>/data/parsed_threads.pkl
"""

import argparse
import gzip
import hashlib
import json
import os
import pickle
import time

import numpy as np

ROLES = (('tr', 'train'), ('va', 'val'), ('te', 'test'))


def sha(ids):
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()


class Table:
    """Bir ailenin genis split tablosu: sabit sutunlar (etiket, grup, alt kume) + split sutunlari."""

    def __init__(self, name, ids, fixed):
        self.name = name
        self.ids = np.array([str(i) for i in ids])
        assert len(set(self.ids)) == len(self.ids), f'{name}: tekrarlanan ID'
        self.fixed = {k: np.asarray(v) for k, v in fixed.items()}
        assert all(len(v) == len(self.ids) for v in self.fixed.values())
        self.cols, self.meta = {}, {}

    def add(self, key, tr, va, te, groups=None):
        assert key not in self.cols, f'{self.name}: {key} iki kez'
        tr, va, te = (np.asarray(x, dtype=np.int64) for x in (tr, va, te))
        parts = {'tr': tr, 'va': va, 'te': te}
        for r, x in parts.items():
            assert len(np.unique(x)) == len(x), f'{key}: {r} icinde tekrar'
        for a, b in (('tr', 'va'), ('tr', 'te'), ('va', 'te')):
            assert not np.intersect1d(parts[a], parts[b]).size, f'{key}: {a} ve {b} ortusuyor'
        col = np.full(len(self.ids), '', dtype='<U2')
        for r, x in parts.items():
            col[x] = r
        self.cols[key] = col
        m = {f'n_{r}': int(len(x)) for r, x in parts.items()}
        m.update({f'sha256_{name}': sha(self.ids[parts[r]]) for r, name in ROLES if len(parts[r])})
        if groups is not None:
            g_tr = set(groups[tr].tolist())
            m['te_grp_in_tr'] = int(sum(g in g_tr for g in groups[te].tolist()))
            m['va_grp_in_tr'] = int(sum(g in g_tr for g in groups[va].tolist()))
        self.meta[key] = m

    def digest(self):
        h = hashlib.sha256()
        for k in sorted(self.cols):
            h.update(k.encode())
            h.update('\x00'.join(self.cols[k].tolist()).encode())
        return h.hexdigest()

    def write(self, out):
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, f'{self.name}.csv.gz')
        keys = list(self.cols)
        with gzip.open(path, 'wt', encoding='utf8', newline='') as f:
            f.write(','.join(['id'] + list(self.fixed) + keys) + '\n')
            for i in range(len(self.ids)):
                row = [self.ids[i]] + [str(v[i]) for v in self.fixed.values()] + [self.cols[k][i] for k in keys]
                f.write(','.join(row) + '\n')
        man_path = os.path.join(out, 'manifest.json')
        man = json.load(open(man_path, encoding='utf8')) if os.path.exists(man_path) else {}
        man[self.name] = {'n_items': len(self.ids), 'fixed_columns': list(self.fixed), 'n_splits': len(keys),
                          'table_sha256': self.digest(), 'splits': self.meta}
        with open(man_path, 'w', encoding='utf8') as f:
            json.dump(dict(sorted(man.items())), f, indent=1, ensure_ascii=False)
        print(f'{self.name}: {len(self.ids)} ornek x {len(keys)} split -> {path} ({os.path.getsize(path) / 2 ** 10:.0f} KB)')
        return path


def subset_flags(subsets, n):
    out = {}
    for s, idx in subsets.items():
        f = np.zeros(n, dtype=np.int8)
        f[np.asarray(idx, dtype=np.int64)] = 1
        out[f'in_{s}'] = f
    return out


def hgb_table(name, T, ids, tasks, seeds, fixed):
    """E9 / E10 / E11 HGB split'leri: gorev x alt kume x (random seed'ler + LOEO katmanlari)."""
    from src.models.pheme_deep_threads import hgb_splits, task_labels

    tab = Table(name, ids, fixed)
    for task in tasks:
        y, _, ok = task_labels(T, task)
        for sub, sidx in T['subsets'].items():
            idx = np.intersect1d(sidx, ok)
            for P, grp, seed, tr, te in hgb_splits(idx, y, T['event'], seeds):
                tab.add(f'{task}|{sub}|{P}|{grp}|s{seed}', tr, [], te, groups=T['event'])
    return tab


# --- aileler ------------------------------------------------------------------------------------------------

def fam_mcfake(args):
    from src.data.mcfake_chrono import specs as chrono_specs
    from src.data.mcfake_meta_probe import Data

    D = Data(args.graphs)
    topic = np.array(D.topics)[D.topic]
    mixed = np.zeros(D.n, dtype=np.int8)
    mixed[D.subsets['MIXED']] = 1
    tab = Table('mcfake', D.news_id, {'label': D.y, 'topic': topic, 'source': np.array(D.sources)[D.source],
                                      'in_MIXED': mixed})
    for spec in D.specs():
        for seed in range(args.seeds):
            tr, va, te = D.get_split(spec, seed)
            tab.add(f"{spec['P']}|{spec['name']}|s{seed}", tr, va, te, groups=topic)
    for P, (sub, (tr, va, te)) in chrono_specs(D, D.X['zaman_mutlak'][:, 0]).items():
        if P.startswith('C'):  # P1 / P2 = random seed 0, zaten var
            tab.add(f'{P}|chrono|{sub}', tr, va, te, groups=topic)
    return [tab]


def fam_pheme(args):
    from src.models.pheme_deep_threads import HGB_TASKS, build, gnn_specs, tweet_id

    with open(args.threads, 'rb') as f:
        threads, _ = pickle.load(f)
    T = build(threads, 0)
    ids = [tweet_id(th['source_tweet']) for th in threads]
    fixed = {'label4': T['y4'], 'event': T['event'], **subset_flags(T['subsets'], len(ids))}
    gnn = Table('pheme_gnn', ids, fixed)
    for P, grp, seed, (tr, va, te) in gnn_specs(T, range(args.seeds)):
        gnn.add(f'{P}|{grp}|s{seed}', tr, va, te, groups=T['event'])
    return [hgb_table('pheme_hgb', T, ids, HGB_TASKS, range(args.seeds), fixed), gnn]


def fam_twitter(args):
    from src.data.twitter1516_probe import build
    from src.models.pheme_deep_threads import HGB_TASKS

    ds = args.family
    root = args.raw or 'data/raw/twitter1516/rumor_detection_acl2017'
    T = build(root, ds, 0, 0.5, f'data/raw/twitter1516/{ds.capitalize()}_label_All.txt')
    fixed = {'label4': T['y4'], 'event_id': T['ev_id'], 'fold': T['event'], **subset_flags(T['subsets'], len(T['ids']))}
    return [hgb_table(ds, T, T['ids'], HGB_TASKS, range(args.seeds), fixed)]


def fam_weibo(args):
    from src.data.weibo_probe import build

    T = build(args.raw or 'data/raw/weibo/rumdect.zip', 0, 0.5, 0)
    fixed = {'label': T['y4'], 'fold': T['event'], **subset_flags(T['subsets'], len(T['ids']))}
    return [hgb_table('weibo', T, T['ids'], ['rumour'], range(args.seeds), fixed)]


def fam_bigcn(args):
    from src.models.bigcn_event_split import specs

    with open(args.cache, 'rb') as f:
        C = pickle.load(f)
    pools = ['hepsi'] + (['z_esl'] if 'z_esl' in C['subsets'] else [])
    fixed = {'label': C['y'], 'fold': C['fold'], 'group': C['group'], **subset_flags(C['subsets'], len(C['ids']))}
    tab = Table(args.family, C['ids'], fixed)
    for pool, P, grp, seed, (tr, va, te) in specs(C, pools, ['random', 'loeo'], range(args.bigcn_seeds)):
        tab.add(f'{pool}|{P}|{grp}|s{seed}', tr, va, te, groups=C['group'])
    return [tab]


FAMILIES = {'mcfake': fam_mcfake, 'pheme': fam_pheme, 'twitter15': fam_twitter, 'twitter16': fam_twitter,
            'weibo': fam_weibo, 'bigcn_t15': fam_bigcn, 'bigcn_t16': fam_bigcn, 'bigcn_weibo': fam_bigcn}


def check_rows(tab, path):
    """HGB sonuc satirlarindaki n_te (gorev, alt kume, P, grup, seed) ile disa aktarilan test boyutu ayni mi?"""
    with open(path, 'rb') as f:
        R = pickle.load(f)
    seen, bad = {}, []
    for r in R['rows']:
        if r.get('stage') != 'hgb' or 'n_te' not in r:
            continue
        key = f"{r['task']}|{r['subset']}|{r['P']}|{r['grp']}|s{r['seed']}"
        seen[key] = r['n_te']
    for key, n in seen.items():
        m = tab.meta.get(key)
        if m is None or m['n_te'] != n:
            bad.append((key, n, m and m['n_te']))
    missing = [k for k in tab.meta if k not in seen]
    print(f'  n_te kontrolu ({os.path.basename(path)}): {len(seen)} split, uyusmayan {len(bad)}, '
          f'sonuc dosyasinda olmayan {len(missing)}')
    for b in bad[:10]:
        print('   ', b)
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('family', choices=list(FAMILIES))
    ap.add_argument('--out', default='splits')
    ap.add_argument('--graphs', default='data/processed/mcfake/graphs.pkl', help='mcfake')
    ap.add_argument('--threads', help='pheme: parsed_threads.pkl')
    ap.add_argument('--raw', help='twitter / weibo ham veri yolu (varsayilan data/raw/...)')
    ap.add_argument('--cache', help='bigcn_*: E12 onbellegi (data/processed/e12/<t15|t16|weibo>.pkl)')
    ap.add_argument('--seeds', type=int, default=5, help='MC-Fake / PHEME / HGB split seed sayisi')
    ap.add_argument('--bigcn-seeds', type=int, default=3)
    ap.add_argument('--check-rows', help='HGB sonuc dosyasi (n_te kontrolu)')
    ap.add_argument('--twice', action='store_true', help='iki kez uret, ayni mi (deterministiklik)')
    args = ap.parse_args()
    if args.family.startswith('bigcn_') and not args.cache:
        args.cache = f"data/processed/e12/{args.family.split('_', 1)[1]}.pkl"
    t0 = time.time()
    tabs = FAMILIES[args.family](args)
    if args.twice:
        again = FAMILIES[args.family](args)
        for a, b in zip(tabs, again):
            assert a.digest() == b.digest(), f'{a.name}: ikinci uretim farkli'
        print('  deterministiklik: iki uretim ayni')
    ok = True
    for tab in tabs:
        if args.check_rows:
            ok &= check_rows(tab, args.check_rows)
        tab.write(args.out)
        leak = {k: m for k, m in tab.meta.items() if m.get('te_grp_in_tr')}
        loeo = [k for k in tab.meta if any(p == 'loeo' or p.startswith(('loto:', 'psin')) for p in k.split('|'))]
        print(f'  grup ortusmesi: held-out split {len(loeo)}, testte egitim grubu goren {sum(k in leak for k in loeo)}; '
              f'dogrulamasi egitimle grup paylasan held-out split {sum(tab.meta[k].get("va_grp_in_tr", 0) > 0 for k in loeo)}')
    print(f'bitti: {(time.time() - t0) / 60:.1f} dk')
    if not ok:
        raise SystemExit('n_te uyusmazligi')


if __name__ == '__main__':
    main()

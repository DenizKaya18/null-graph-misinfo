"""Null graf dogrulamasi (danisman sorusu 1, 30 Kasim 2026): deneylerde kullanilan null agaclarin AYNISINI yeniden
uretir (ayni build sirasi, ayni rng cagri sirasi, null seed 0 / 1 / 2) ve her veri seti icin olcer:

  1. Korunan ozellikler gercekten korunuyor mu (ihlal sayilari; hepsi 0 olmali)
       DP-Null : dugum sayisi, her dugumun cikis derecesi (birebir, dugum basina), dugum zamanlari, ebeveyn < cocuk
                 (zaman / dugum sirasinda once), tek kok ve donguszluk, kok derecesi
       TS-Null : topoloji (ebeveyn dizisi) birebir, zaman cok-kumesi birebir, ebeveynin zamani <= cocugun zamani
       perm    : topoloji birebir, kok vektoru sabit, kok-disi vektorlerin cok-kumesi birebir
  2. Ne kadar degisiyor
       DP-Null : ebeveyni degisen dugum orani (kenar degisim orani; her dugumun tek ebeveyni oldugu icin kenar
                 Jaccard'i ile ayni bilgi), maks. / ort. derinlik gercek -> null
       TS-Null : zamani degisen dugum orani
       perm    : vektoru degisen kok-disi dugum orani
  3. Etkin randomizasyon: null agac gercek agacla ETIKETLI IZOMORF mu (etiket = dugum zamani; Bi-GCN'de dugum
     vektoru). Yildiz agacta DP-Null hicbir sey degistiremez; TS-Null ve perm yapraklarin zaman / vektorlerini
     karistirir ama izomorf bir agac uretir -> bu agaclarda null = gercek. Oran boyut ve yildizlik kirilimlariyla.

Veri setleri (yerel):  mcfake (E7 / E8, graphs.pkl), t15 / t16 (E10 ham agaclar), weibo (E11 ham agaclar),
bigcn_t15 / bigcn_t16 / bigcn_weibo (E12 onbellekleri). PHEME (E9 / E13) Drive'daki parsed_threads.pkl ile (Colab):
    python -m src.data.null_validation --pheme <Drive>/data/parsed_threads.pkl --only pheme

Kullanim:
    python -m src.data.null_validation [--only mcfake t15 ...] [--null-seeds 0 1 2] [--out data/processed/null_validation.pkl]
"""

import argparse
import collections
import json
import os
import pickle
import time
import zipfile

import numpy as np

from src.data.mcfake_null_models import dp_null, ts_null

SIZE_BINS = [(2, 10, '2-9'), (10, 50, '10-49'), (50, 10 ** 9, '>=50')]


def depth_of(parent):
    d = np.zeros(len(parent), dtype=np.int64)
    for v in range(1, len(parent)):
        d[v] = d[parent[v]] + 1
    return d


def canon(parent, label, intern):
    """Etiketli koklu agacin kanonik kimligi (AHU; ebeveyn < cocuk oldugu icin tek geriye gecis). Karsilastirilan
    agaclar AYNI intern sozlugunu paylasmali (kimlikler sozluge gore)."""
    n = len(parent)
    kids = [[] for _ in range(n)]
    for v in range(1, n):
        kids[parent[v]].append(v)
    c = [0] * n
    for v in range(n - 1, -1, -1):
        key = (label[v], tuple(sorted(c[k] for k in kids[v])))
        c[v] = intern.setdefault(key, len(intern))
    return c[0]


class Acc:
    """Bir veri seti x null x null seed icin sayaclar."""

    def __init__(self):
        self.c = collections.Counter()
        self.depth = []  # (gercek maks, null maks, gercek ort, null ort)
        self.by = collections.defaultdict(collections.Counter)  # kirilim -> sayac

    def add_tree(self, keys, changed, units, iso):
        for k in keys:
            b = self.by[k]
            b['trees'] += 1
            b['changed'] += changed
            b['units'] += units
            b['iso'] += iso
            b['unchanged_trees'] += (changed == 0)


def tree_keys(n, parent):
    star = bool(n > 1 and (parent[1:] == 0).all())
    size = next(lab for a, b, lab in SIZE_BINS if a <= n < b) if n >= 2 else '1'
    return ['all', 'star' if star else 'non-star', f'n {size}'], star


def check_dp(A, n, parent, t, p2):
    c = A.c
    c['dp_viol_outdeg'] += int(not np.array_equal(np.bincount(parent[1:], minlength=n), np.bincount(p2[1:], minlength=n)))
    c['dp_viol_order'] += int(not (p2[1:] < np.arange(1, n)).all()) if n > 1 else 0
    c['dp_viol_root'] += int(p2[0] != parent[0])
    if t is not None and n > 1:
        # zamanlar dugumde sabit: null agacta ebeveyn zamani > cocuk zamani olan kenar (gercek agactakinden fazla mi?)
        c['dp_time_inv_null'] += int((t[p2[1:]] > t[1:]).sum())
        c['dp_time_inv_emp'] += int((t[parent[1:]] > t[1:]).sum())


def run_tree(R, ns, n, parent, t, label_t, p2=None, t2=None, row=None, feat_label=None):
    """Bir agac icin dp / ts / perm olcumleri. label_t: izomorfi etiketi (zaman ya da vektor kimligi)."""
    keys, star = tree_keys(n, parent)
    if n < 2:
        return
    I = {}
    if p2 is not None:
        A = R['dp'][ns]
        check_dp(A, n, parent, t, p2)
        ch = int((p2[1:] != parent[1:]).sum())
        iso = int(canon(p2, label_t, I) == canon(parent, label_t, I))
        A.add_tree(keys, ch, n - 1, iso)
        d0, d1 = depth_of(parent), depth_of(p2)
        A.depth.append((d0.max(), d1.max(), d0[1:].mean(), d1[1:].mean()))
    if t2 is not None:
        A = R['ts'][ns]
        A.c['ts_viol_multiset'] += int(not np.array_equal(np.sort(t2[1:]), np.sort(t[1:])))
        A.c['ts_viol_order'] += int((t2[parent[1:]] > t2[1:]).sum())
        A.c['ts_time_inv_emp'] += int((t[parent[1:]] > t[1:]).sum())
        ch = int((t2[1:] != t[1:]).sum())
        iso = int(canon(parent, list(t2), I) == canon(parent, list(t), I))
        A.add_tree(keys, ch, n - 1, iso)
    if row is not None:
        A = R['perm'][ns]
        lab2 = [feat_label[r] for r in row]
        A.c['perm_viol_root'] += int(lab2[0] != feat_label[0])
        A.c['perm_viol_multiset'] += int(sorted(lab2[1:]) != sorted(feat_label[1:]))
        ch = int(sum(a != b for a, b in zip(lab2[1:], feat_label[1:])))
        iso = int(canon(parent, lab2, I) == canon(parent, feat_label, I))
        A.add_tree(keys, ch, n - 1, iso)


def new_result():
    return {v: collections.defaultdict(Acc) for v in ('dp', 'ts', 'perm')}


def describe_trees(R, n, parent):
    c = R.setdefault('trees', collections.Counter())
    c['trees'] += 1
    c['nodes'] += n
    if n > 1:
        c['nonroot_parent'] += int((parent[1:] != 0).sum())
        c['nonroot_nodes'] += n - 1
        c['star'] += int((parent[1:] == 0).all())
    else:
        c['single_node'] += 1
    R.setdefault('sizes', []).append(n)
    R.setdefault('max_depth', []).append(int(depth_of(parent).max()) if n > 1 else 0)


# --- veri setleri: deneylerdeki build sirasinin birebir tekrari ----------------------------------------------------

def ds_mcfake(null_seeds, path='data/processed/mcfake/graphs.pkl', limit=0):
    """E7 build ve E8 build_variants: haber sirasiyla, her agacta once ts_null sonra dp_null (ayni rng)."""
    with open(path, 'rb') as f:
        G = pickle.load(f)
    pp, ep = np.asarray(G['post_ptr'], dtype=np.int64), np.asarray(G['edge_ptr'], dtype=np.int64)
    dt = np.asarray(G['post_dt'], dtype=np.float64)
    src, dst = np.asarray(G['edge_src'], dtype=np.int64), np.asarray(G['edge_dst'], dtype=np.int64)
    R = new_result()
    N = G['num_news'] if not limit else limit
    for ns in null_seeds:
        rng = np.random.default_rng(ns)
        for k in range(N):
            n = int(pp[k + 1] - pp[k])
            t = dt[pp[k]:pp[k + 1]].copy()
            parent = np.zeros(n, dtype=np.int64)
            parent[dst[ep[k]:ep[k + 1]]] = src[ep[k]:ep[k + 1]]
            _, t2 = ts_null(n, parent, t, rng)
            p2, _ = dp_null(n, parent, t, rng)
            if ns == null_seeds[0]:
                describe_trees(R, n, parent)
            run_tree(R, ns, n, parent, t, list(t), p2=p2, t2=t2)
    return R


def ds_twitter(dataset, null_seeds, root='data/raw/twitter1516/rumor_detection_acl2017'):
    """E10 build: id sirasiyla, her agacta ts_null (n > 1) sonra dp_null."""
    from src.data.twitter1516_probe import read_tree
    base = os.path.join(root, dataset)
    with open(os.path.join(base, 'label.txt')) as f:
        ids = sorted(line.strip().split(':')[1] for line in f if line.strip())
    trees = [read_tree(os.path.join(base, 'tree', i + '.txt'))[:2] for i in ids]
    return _timed(trees, null_seeds)


def ds_weibo(null_seeds, zip_path='data/raw/weibo/rumdect.zip'):
    """E11 build: id sirasiyla (kesme yok), her agacta ts_null (n > 1) sonra dp_null."""
    from src.data.weibo_probe import tree_of
    z = zipfile.ZipFile(zip_path)
    ids = sorted(line.split('\t')[0].split(':')[1] for line in z.read('Weibo.txt').decode('utf8').splitlines())
    trees = [tree_of(json.loads(z.read(f'Weibo/{i}.json')))[:2] for i in ids]
    return _timed(trees, null_seeds)


def ds_pheme(null_seeds, path):
    """E9 build: thread sirasiyla, her agacta ts_null (n > 1) sonra dp_null."""
    from src.models.pheme_deep_threads import tree_of
    with open(path, 'rb') as f:
        threads, _ = pickle.load(f)  # 08 onbellegi: (threads, ...) - pheme_deep_threads.main ile ayni
    trees = [tree_of(th)[:2] for th in threads]
    return _timed(trees, null_seeds)


def _timed(trees, null_seeds):
    R = new_result()
    for ns in null_seeds:
        rng = np.random.default_rng(ns)
        for parent, t in trees:
            n = len(parent)
            t2 = ts_null(n, parent, t, rng)[1] if n > 1 else t
            p2, _ = dp_null(n, parent, t, rng)
            if ns == null_seeds[0]:
                describe_trees(R, n, parent)
            run_tree(R, ns, n, parent, t, list(t), p2=p2, t2=t2)
    return R


def ds_bigcn(cache, null_seeds):
    """E12 Graphs: varyant basina ayri rng(null_seed); dp -> agac sirasiyla dp_null; perm -> n > 2 ise permutation.
    Izomorfi etiketi = dugum TF vektoru (ayni vektorlu dugumler ayirt edilemez)."""
    with open(cache, 'rb') as f:
        C = pickle.load(f)
    ptr, P, X = C['ptr'], C['parent'], C['X'].tocsr()
    rowkey = {}
    lab = np.empty(X.shape[0], dtype=np.int64)
    for i in range(X.shape[0]):
        a, b = X.indptr[i], X.indptr[i + 1]
        lab[i] = rowkey.setdefault((X.indices[a:b].tobytes(), X.data[a:b].tobytes()), len(rowkey))
    R = new_result()
    G = len(ptr) - 1
    for ns in null_seeds:
        rng_dp, rng_pm = np.random.default_rng(ns), np.random.default_rng(ns)
        for g in range(G):
            a, n = ptr[g], ptr[g + 1] - ptr[g]
            p = P[a:a + n]
            p2 = dp_null(n, p, None, rng_dp)[0]
            row = np.arange(n)
            if n > 2:
                row[1:] = 1 + rng_pm.permutation(n - 1)
            fl = list(lab[a:a + n])
            if ns == null_seeds[0]:
                describe_trees(R, n, p)
            # dp: zaman yok, etiket = vektor; perm: topoloji sabit, vektorler karisir
            run_tree(R, ns, n, p, None, fl, p2=p2)
            run_tree(R, ns, n, p, None, None, row=row, feat_label=fl)
    R['n_distinct_vectors'] = len(rowkey)
    R['n_nodes_total'] = X.shape[0]
    return R


# --- ozet --------------------------------------------------------------------------------------------------------

def summarise(name, R, null_seeds):
    out = {'dataset': name}
    tc = R['trees']
    sz, md = np.array(R['sizes']), np.array(R['max_depth'])
    out['trees'] = {'n': tc['trees'], 'median_size': float(np.median(sz)), 'single_node': tc['single_node'],
                    'star_share': tc['star'] / tc['trees'], 'nonroot_parent_share': tc['nonroot_parent'] / max(tc['nonroot_nodes'], 1),
                    'median_max_depth': float(np.median(md)), 'deep_share': float(((sz >= 20) & (md >= 3)).mean())}
    for v in ('dp', 'ts', 'perm'):
        if not R[v]:
            continue
        per = {}
        for ns in null_seeds:
            A = R[v][ns]
            per[ns] = {k: {'trees': b['trees'], 'change_rate': b['changed'] / max(b['units'], 1),
                           'unchanged_trees': b['unchanged_trees'] / max(b['trees'], 1),
                           'isomorphic_trees': b['iso'] / max(b['trees'], 1)} for k, b in A.by.items()}
            per[ns]['_viol'] = {k: c for k, c in A.c.items()}
            if A.depth:
                d = np.array(A.depth, dtype=float)
                per[ns]['_depth'] = {'max_emp': d[:, 0].mean(), 'max_null': d[:, 1].mean(),
                                     'mean_emp': d[:, 2].mean(), 'mean_null': d[:, 3].mean()}
        out[v] = per
    return out


def print_summary(S, null_seeds):
    t = S['trees']
    print(f"\n=== {S['dataset']} | agac {t['n']} | medyan boyut {t['median_size']:.0f} | tek dugum {t['single_node']} | "
          f"yildiz {t['star_share']:.1%} | kok-disi ebeveyn {t['nonroot_parent_share']:.1%} | medyan maks. derinlik "
          f"{t['median_max_depth']:.0f} | derin (n>=20, d>=3) {t['deep_share']:.1%}")
    for v, title in (('dp', 'DP-Null: ebeveyni degisen dugum'), ('ts', 'TS-Null: zamani degisen dugum'),
                     ('perm', 'perm: vektoru degisen dugum')):
        if v not in S:
            continue
        print(f"  {title}  (null seed {'/'.join(map(str, null_seeds))}; n >= 2 agaclar)")
        keys = [k for k in ('all', 'non-star', 'star', 'n 2-9', 'n 10-49', 'n >=50') if k in S[v][null_seeds[0]]]
        print(f"    {'kirilim':10s}{'agac':>8s}{'degisim':>16s}{'hic degismeyen':>18s}{'izomorf (etkisiz)':>20s}")
        for k in keys:
            rows = [S[v][ns][k] for ns in null_seeds]
            f = lambda key: ' / '.join(f"{r[key]:.1%}" if len(null_seeds) < 3 else f"{r[key] * 100:.1f}" for r in rows)
            print(f"    {k:10s}{rows[0]['trees']:>8d}  {f('change_rate'):>14s}  {f('unchanged_trees'):>16s}  {f('isomorphic_trees'):>18s}")
        viol = collections.Counter()
        for ns in null_seeds:
            viol.update(S[v][ns]['_viol'])
        print('    ihlal / sayac: ' + ', '.join(f'{k} {c}' for k, c in sorted(viol.items())))
        if '_depth' in S[v][null_seeds[0]]:
            d = S[v][null_seeds[0]]['_depth']
            print(f"    derinlik (null seed {null_seeds[0]}): maks. {d['max_emp']:.2f} -> {d['max_null']:.2f}, "
                  f"ort. {d['mean_emp']:.2f} -> {d['mean_null']:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', nargs='*', default=['mcfake', 't15', 't16', 'weibo', 'bigcn_t15', 'bigcn_t16', 'bigcn_weibo'])
    ap.add_argument('--null-seeds', nargs='*', type=int, default=[0, 1, 2])
    ap.add_argument('--pheme', help='parsed_threads.pkl (Drive)')
    ap.add_argument('--limit', type=int, default=0, help='MC-Fake duman testi: ilk N haber')
    ap.add_argument('--out', default='data/processed/null_validation.pkl')
    args = ap.parse_args()
    np.seterr(invalid='ignore')
    loaders = {
        'mcfake': lambda: ds_mcfake(args.null_seeds, limit=args.limit),
        't15': lambda: ds_twitter('twitter15', args.null_seeds),
        't16': lambda: ds_twitter('twitter16', args.null_seeds),
        'weibo': lambda: ds_weibo(args.null_seeds),
        'bigcn_t15': lambda: ds_bigcn('data/processed/e12/t15.pkl', args.null_seeds),
        'bigcn_t16': lambda: ds_bigcn('data/processed/e12/t16.pkl', args.null_seeds),
        'bigcn_weibo': lambda: ds_bigcn('data/processed/e12/weibo.pkl', args.null_seeds),
        'pheme': lambda: ds_pheme(args.null_seeds, args.pheme),
    }
    old = {}
    if os.path.exists(args.out):
        with open(args.out, 'rb') as f:
            old = pickle.load(f)
    for name in args.only:
        t0 = time.time()
        R = loaders[name]()
        S = summarise(name, R, args.null_seeds)
        if 'n_distinct_vectors' in R:
            S['trees']['distinct_vectors'] = R['n_distinct_vectors'] / R['n_nodes_total']
        print_summary(S, args.null_seeds)
        print(f'  ({time.time() - t0:.0f} sn)', flush=True)
        old[name] = S
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'wb') as f:
            pickle.dump(old, f)


if __name__ == '__main__':
    main()

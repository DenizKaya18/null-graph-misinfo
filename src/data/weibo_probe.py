"""E11: Weibo (Ma ve ark. 2016 ham repost agaclari) - farkli platformda yapi x zaman null testi + zaman karistiricisi
(danisman 22 Ekim madde 3, "ucuncu veri kumesi"; notes/dataset_weibo.md, notes/path_a_sizinti_eksenleri.md -> E11).

Veri: rumdect.zip (Dropbox, 607 MB, API gerekmez; BiGCN README'sindeki baglanti). Weibo.txt 'eid:<id> label:<0/1>
<post id'leri>' (1 = rumour, Sina topluluk yonetim merkezinin "sahte bilgi" raporlari; 0 = non-rumour), Weibo/<eid>.json
= gonderi listesi, ilki kaynak; alanlar mid, parent (ebeveyn mid'i, kaynak icin 'None'), t (unix sn), uid, kullanici
profili, text (repost metni, //@ zinciri temizlenmis). Kenar = REPOST (PHEME'deki reply degil). Ebeveyni bulunamayan
gonderi kaynaga baglanir; sira: kokten sinirdaki en erken gonderi (E9 / E10 ile ayni).

Ornekleme (800 olay): kok-disi ebeveynli repost %35.2, ebeveynden once zamanli 0; maks. derinlik medyani rumour 6 /
non-rumour 3. ZAMAN KARISTIRICISI: non-rumour kaynak zamani medyani 2015-11, rumour 2013-01 -> siniflar farkli
donemlerden toplanmis; yapi farki platformun zaman icindeki degisimini de tasiyor olabilir.

Gorev: rumour (ikili; 4sinif / veracity yok). Ozellikler:
  meta        log gonderi, log farkli uid, kaynak hesap profili (log takipci / takip / gonderi, onayli), E9'un 4 zamansal
              ozelligi (news_x karsiligi)
  S / Z / J   E7'nin yapi / zaman cok-kumesi / yapi x zaman gruplari; statik S+Z; TS-Null; DP-Null; Z tek basina
  zaman_mutlak  kaynak gonderi zamani (Pelrine 2021 probu)
  metin       kaynak metni karakter 1-3 gram TF-IDF -> kNN (metin_kNN, Cince icin kelime bolme gerekmez)
  kaynak_hesap_cogunlugu
Alt kumeler: hepsi / orta / derin (E9 tanimlari) + z_esl (zaman-eslesik: iki sinifin da bulundugu her takvim ayinda
iki siniftan esit sayida olay, seed 0 -> ay icinde zaman etiketi tasiyamaz) + z_der (z_esl ve derin).
Protokoller: random (etikete gore tabakali 70 / 30, 5 seed) ve 'loeo' = iddia kumesi katmanlari (kaynak metni
TF-IDF kosinus >= --cos ile birlesen bilesenler, 5 katman; ayni soylentinin tekrar paylasimlari ayni katmanda).

Kullanim (yerel, CPU):
    python -m src.data.weibo_probe <rumdect.zip> --out results/e11_weibo.pkl [--max-events N]
    python -m src.models.pheme_deep_threads --report results/e11_weibo.pkl
"""

import argparse
import collections
import heapq
import json
import os
import pickle
import time
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.mcfake_null_models import dp_null, features as tree_features, ts_null
from src.data.twitter1516_probe import claim_folds
from src.models.pheme_deep_threads import (SUBSETS, auc_bin, depth_of, describe, f1m, hgb_splits, run_hgb,
                                           temporal_features)

MODELS = ['meta', 'Emp S+Z+J', 'statik S+Z', 'TS-Null', 'DP-Null', 'S', 'Z', 'J', 'meta+SZJ', 'meta+DP-Null',
          'zaman_mutlak']
# null seed tekrarlari (--only-null): null agaca bagli modeller + Emp (kontrol: null seed'den bagimsiz olmali)
NULL_MODELS = ['Emp S+Z+J', 'TS-Null', 'DP-Null', 'meta+SZJ', 'meta+DP-Null']
SUB_ORDER = ['hepsi', 'orta', 'derin', 'z_esl', 'z_der']


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def tree_of(posts):
    """Gonderi listesi (ilki kaynak) -> (parent [n], t [n] sn kaynaga gore, istatistik)."""
    st = collections.Counter()
    root = posts[0]['mid']
    t = {p['mid']: num(p['t']) for p in posts}
    children = collections.defaultdict(list)
    for p in posts[1:]:
        par = p.get('parent')
        if par not in t or par == p['mid']:
            st['parent_missing'] += 1
            par = root
        children[par].append(p['mid'])
    order, seen = [root], {root}
    heap = [(t[c], c) for c in children[root]]
    heapq.heapify(heap)
    while heap:
        _, u = heapq.heappop(heap)
        if u in seen:
            continue
        seen.add(u)
        order.append(u)
        for c in children[u]:
            heapq.heappush(heap, (t[c], c))
    rest = sorted((p['mid'] for p in posts if p['mid'] not in seen), key=lambda m: t[m])
    st['unreachable_to_root'] += len(rest)
    idx = {m: i for i, m in enumerate(order + rest)}
    par_of = {p['mid']: p.get('parent') for p in posts}
    parent = np.zeros(len(idx), dtype=np.int64)
    for m in order[1:]:
        q = par_of[m]
        parent[idx[m]] = idx[q] if q in idx and idx[q] < idx[m] else 0
    tt = np.array([t[m] - t[root] for m in order + rest], dtype=np.float64)
    st['time_inversions'] += int(sum(tt[v] < tt[parent[v]] for v in range(1, len(tt))))
    return parent, tt, st


def build(zip_path, null_seed=0, cos=0.5, max_events=0):
    z = zipfile.ZipFile(zip_path)
    lab = {}
    for line in z.read('Weibo.txt').decode('utf8').splitlines():
        f = line.split('\t')
        lab[f[0].split(':')[1]] = int(f[1].split(':')[1])
    ids = sorted(lab)
    if max_events:
        ids = sorted(np.random.default_rng(0).choice(ids, max_events, replace=False).tolist())
    rng = np.random.default_rng(null_seed)
    np.seterr(invalid='ignore')
    T = {'y4': np.array([lab[i] for i in ids], dtype=np.int64), 'ids': ids, 'stats': collections.Counter(),
         'trees': {}, 'feat': {v: [] for v in ('emp', 'ts', 'dp')}}
    meta, n_nodes, max_depth, src_uid, src_t, texts = [], [], [], [], [], []
    t0 = time.time()
    for k, i in enumerate(ids):
        posts = json.loads(z.read(f'Weibo/{i}.json'))
        parent, t, st = tree_of(posts)
        T['stats'].update(st)
        n = len(parent)
        d = depth_of(parent)
        n_nodes.append(n)
        max_depth.append(int(d.max()))
        s = posts[0]
        src_uid.append(s.get('uid'))
        src_t.append(num(s.get('t')))
        texts.append(s.get('original_text') or s.get('text') or '')
        prof = [np.log1p(num(s.get('followers_count'))), np.log1p(num(s.get('friends_count'))),
                np.log1p(num(s.get('statuses_count'))), float(str(s.get('verified')) == 'True')]
        deltas = sorted(x for x in t[1:] if x >= 0)
        meta.append([np.log1p(n - 1), np.log1p(len({p.get('uid') for p in posts}))] + prof + temporal_features(deltas))
        t_ts = ts_null(n, parent, t, rng)[1] if n > 1 else t
        p_dp, _ = dp_null(n, parent, t, rng)
        T['feat']['emp'].append(tree_features(n, parent, t))
        T['feat']['ts'].append(tree_features(n, parent, t_ts))
        T['feat']['dp'].append(tree_features(n, p_dp, t))
        if (k + 1) % 500 == 0:
            print(f'  {k + 1}/{len(ids)} olay ({time.time() - t0:.0f} sn)', flush=True)
    T['feat'] = {v: tuple(np.array([r[j] for r in rows], dtype=np.float64) for j in range(3))
                 for v, rows in T['feat'].items()}
    T['n_nodes'], T['max_depth'] = np.array(n_nodes), np.array(max_depth)
    T['src_uid'], T['t_abs'] = np.array(src_uid), np.array(src_t)
    y = T['y4']
    # zaman-eslesik: iki sinifin da bulundugu her ayda iki siniftan esit sayida olay (seed 0) -> zaman etiketi tasiyamaz
    month = np.floor(T['t_abs'] / (86400 * 30.44)).astype(np.int64)
    zrng = np.random.default_rng(0)
    zm = np.zeros(len(y), dtype=bool)
    T['z_months'] = 0
    for mo in np.unique(month):
        a, b = np.where((month == mo) & (y == 0))[0], np.where((month == mo) & (y == 1))[0]
        k = min(len(a), len(b))
        if k:
            zm[zrng.choice(a, k, replace=False)] = zm[zrng.choice(b, k, replace=False)] = True
            T['z_months'] += 1
    base = {s: (T['n_nodes'] >= a) & (T['max_depth'] >= b) for s, (a, b) in SUBSETS.items()}
    base['z_esl'], base['z_der'] = zm, zm & base['derin']
    T['subsets'] = {s: np.where(base[s])[0] for s in SUB_ORDER if base[s].sum() >= 20}
    T['TF'] = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 3), sublinear_tf=True, min_df=2).fit_transform(texts)
    T['event'], sizes = claim_folds(T['TF'], cos=cos)
    T['n_claims'], T['max_claim'] = len(sizes), max(sizes.values())
    (S_e, Z, J_e), (_, _, J_t), (S_d, _, J_d) = T['feat']['emp'], T['feat']['ts'], T['feat']['dp']
    M = np.array(meta, dtype=np.float64)
    T['X'] = {'meta': M, 'Emp S+Z+J': np.column_stack([S_e, Z, J_e]), 'statik S+Z': np.column_stack([S_e, Z]),
              'TS-Null': np.column_stack([S_e, Z, J_t]), 'DP-Null': np.column_stack([S_d, Z, J_d]),
              'S': S_e, 'Z': Z, 'J': J_e, 'meta+SZJ': np.column_stack([M, S_e, Z, J_e]),
              'meta+DP-Null': np.column_stack([M, S_d, Z, J_d]),
              'zaman_mutlak': ((T['t_abs'] - T['t_abs'].min()) / 86400.0)[:, None]}
    return T


def run_extra(T, seeds):
    """rumour gorevinde kaynak hesap cogunlugu + kaynak metni kNN (E10 ile ayni kurallar)."""
    rows, y, k = [], T['y4'], 2
    for sub, idx in T['subsets'].items():
        for P, grp, seed, tr, te in hgb_splits(idx, y, T['event'], seeds):
            base = {'stage': 'hgb', 'task': 'rumour', 'subset': sub, 'P': P, 'grp': grp, 'seed': seed, 'n_te': len(te)}
            acc = collections.defaultdict(list)
            for i in tr:
                acc[T['src_uid'][i]].append(y[i])
            pred = np.full(len(te), np.bincount(y[tr], minlength=k).argmax())
            score = np.full(len(te), y[tr].mean())
            seen = np.zeros(len(te), dtype=bool)
            for j, i in enumerate(te):
                g = acc.get(T['src_uid'][i])
                if g:
                    pred[j], score[j], seen[j] = np.bincount(g, minlength=k).argmax(), np.mean(g), True
            rows.append({**base, 'model': 'kaynak_hesap_cogunlugu', 'f1': f1m(y[te], pred, k),
                         'auc': auc_bin(y[te], score), 'gorulen': float(seen.mean())})
            Sim = (T['TF'][te] @ T['TF'][tr].T).toarray()
            kk = min(10, len(tr) - 1)
            part = np.argpartition(-Sim, kk, axis=1)[:, :kk]
            w = np.maximum(np.take_along_axis(Sim, part, axis=1), 0)
            nb = tr[part]
            pi = y[tr].mean()
            wf, wr = (w * (y[nb] == 1)).sum(1) / pi, (w * (y[nb] == 0)).sum(1) / (1 - pi)
            sc = np.where(wf + wr > 0, wf / np.maximum(wf + wr, 1e-12), 0.5)
            top = Sim.max(1)
            rows.append({**base, 'model': 'metin_kNN', 'f1': f1m(y[te], (sc > 0.5).astype(int), k), 'auc': auc_bin(y[te], sc),
                         'cos>=0.8': float((top >= 0.8).mean())})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zip', help='rumdect.zip')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--cos', type=float, default=0.5)
    ap.add_argument('--null-seed', type=int, default=0)
    ap.add_argument('--only-null', action='store_true', help='sadece NULL_MODELS, ek problar yok (null seed tekrari)')
    ap.add_argument('--max-events', type=int, default=0, help='hizli deneme: rastgele N olay')
    ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args()
    t0 = time.time()
    T = build(args.zip, args.null_seed, args.cos, args.max_events)
    import contextlib
    import datetime as dt
    import io
    buf = io.StringIO()
    day = lambda s: dt.datetime.fromtimestamp(s, dt.timezone.utc).strftime('%Y-%m-%d')
    with contextlib.redirect_stdout(buf):
        st, y = T['stats'], T['y4']
        nr = int((T['n_nodes'] - 1).sum())
        print(f'Weibo: {len(y)} olay, {T["n_nodes"].sum()} gonderi | ebeveyni bulunamayan {st["parent_missing"] / max(nr, 1):.1%}, '
              f'ebeveynden once zamanli {st["time_inversions"]}')
        describe(T, tree_lines=False)
        for l in (0, 1):
            q = np.quantile(T['t_abs'][y == l], [0.1, 0.5, 0.9])
            print(f'etiket {l}: kaynak zamani p10 / p50 / p90 {" / ".join(map(day, q))} | maks. derinlik medyani '
                  f'{np.median(T["max_depth"][y == l]):.0f} | gonderi medyani {np.median(T["n_nodes"][y == l]):.0f}')
        zs = {k: len(T['subsets'].get(k, [])) for k in ('z_esl', 'z_der')}
        print(f'zaman-eslesik (ay bazinda dengelenmis, iki sinifin bulundugu {T["z_months"]} ay): '
              f'z_esl {zs["z_esl"]}, z_der {zs["z_der"]} (20 altinda ise atlandi)')
        print(f'iddia kumeleri (karakter TF-IDF cos >= {args.cos}): {T["n_claims"]} bilesen, en buyugu {T["max_claim"]} | '
              f'farkli kaynak hesap {len(set(T["src_uid"]))}')
        for f in sorted(set(T['event'])):
            m = T['event'] == f
            print(f'  {f}: n {m.sum()} | rumour {y[m].mean():.1%}')
    print(buf.getvalue(), flush=True)
    print(f'agaclar + ozellikler hazir ({time.time() - t0:.0f} sn)', flush=True)
    from src.models.pheme_deep_threads import report
    rows = run_hgb(T, range(args.seeds), NULL_MODELS if args.only_null else MODELS, tasks=['rumour']) + ([] if args.only_null else run_extra(T, range(args.seeds)))
    R = {'config': {'cos': args.cos, 'max_events': args.max_events}, 'describe': buf.getvalue(), 'done': {('hgb',)},
         'hgb_models': MODELS + ['kaynak_hesap_cogunlugu', 'metin_kNN'], 'ga_subsets': ('derin', 'z_esl', 'z_der'),
         'rows': rows}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump(R, f)
    print(f'bitti: {(time.time() - t0) / 60:.1f} dk | {args.out}')
    report(R, args.B)


if __name__ == '__main__':
    main()

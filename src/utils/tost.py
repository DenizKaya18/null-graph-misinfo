"""TOST esdegerlik analizi: gercek graf - null graf farki onceden secilmis bir sinirin (varsayilan +/- 0.02) icinde mi?

Danisman (3 Kasim): "anlamsiz fark esdegerlik demek degil" -> iki tek yonlu t testi (Schuirmann 1987). Yeni kosu
gerektirmiyor; mevcut eslesik sonuc pickle'larindan hesaplaniyor. Makale: paper/results.md Tablo 3 ve [TOST].

Birim = test olayi / konusu / katmani (OOD GA'larla ayni; notes/path_a_sizinti_eksenleri.md §8). Her birimde
d_u = ort_seed(A - B) (ortak seed'ler); B null graf ise null seed'ler uzerinde ortalama (`<null>@ort`,
src.utils.null_seed_compare ile ayni). K birim ortalamasi uzerinde, df = K - 1:
  %90 GA      ort(d) +/- t_{0.95} * se          (TOST'un alpha = 0.05'teki esdegeri)
  p_TOST      max(P(T >= (ort + delta) / se), P(T <= (ort - delta) / se))
  esdeger     %90 GA tamamen (-delta, +delta) icinde  <=>  p_TOST < 0.05
  delta_min   |ort| + t_{0.95} * se: bu veriyle esdegerligin gosterilebildigi en kucuk sinir (sinir secimine
              bagli olmayan ozet; okuyucu kendi sinirini uygulayabilir)
Isaret: A - B, yani pozitif = gercek graf daha iyi (Tablo 3 ile ayni).

Not: Sinir sonuclar goruldukten sonra yaziliyor (danismanin onerdigi +/- 0.02); bu yuzden delta_min de raporlanmali.

Kullanim:
    python -m src.utils.tost --local data/processed                       # yerel HGB (E7, E10, E11)
    python -m src.utils.tost --drive <Drive>/results --out <Drive>/results/19_tost.pkl   # Colab: E8, E9, E12, E13
    [--delta 0.02] [--only e12_t15 e13_roberta ...]
"""

import argparse
import collections
import math
import os
import pickle
import statistics as S

import numpy as np

from src.utils.null_seed_compare import add_means, load

# t_{0.95, df} (tek yonlu %5 = iki yonlu %90)
T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812,
       11: 1.796, 12: 1.782, 15: 1.753, 20: 1.725, 30: 1.697}


def t95(df):
    return T95[max(k for k in T95 if k <= df)]


def t_cdf(x, df):
    """Student t dagilim fonksiyonu (scipy'siz): yogunlugun 0..|x| araliginda Simpson integrali."""
    if x == 0:
        return 0.5
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    a = min(abs(x), 60.0)
    g = np.linspace(0.0, a, 4001)  # cift sayida aralik
    f = c * (1 + g * g / df) ** (-(df + 1) / 2)
    h = a / 4000
    area = h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())
    return 0.5 + math.copysign(min(area, 0.5), x)


def tost(d, delta):
    d = np.asarray(d, dtype=float)
    K = len(d)
    m = float(d.mean())
    if K < 2:
        return {'K': K, 'mean': m, 'ci90': (float('nan'),) * 2, 'p': float('nan'), 'eq': False, 'delta_min': float('nan')}
    se = float(d.std(ddof=1) / math.sqrt(K))
    h = t95(K - 1) * se
    if se == 0:
        p = 0.0 if abs(m) < delta else 1.0
    else:
        p = max(1 - t_cdf((m + delta) / se, K - 1), t_cdf((m - delta) / se, K - 1))
    return {'K': K, 'mean': m, 'ci90': (m - h, m + h), 'p': p, 'eq': (m - h > -delta) and (m + h < delta),
            'delta_min': abs(m) + h, 'wins': int((d > 0).sum())}


# --- Tablo 3 satirlari -------------------------------------------------------------------------------------------
# root: 'local' (data/processed) | 'drive' (Drive results/). files: [yol:null_seed]; ilk dosya zorunlu, digerleri varsa.
# sel: satir filtresi (None = filtre yok; E7 / E8 satirlarinda stage/task/subset null_seed_compare.norm'dan gelir).
# comps: gercek modelle karsilastirilan modeller; nulls icindekiler @ort ile.

def _spec(key, label, root, files, ref, nulls, others=(), stage=None, task='rumour', subsets=('hepsi',), Ps=('loeo',),
          metrics=('auc',)):
    return dict(key=key, label=label, root=root, files=files, ref=ref, nulls=list(nulls), others=list(others),
                stage=stage, task=task, subsets=subsets, Ps=Ps, metrics=metrics)


NS = (1, 2)
SPECS = [
    # yerel HGB (eğitimsiz problar, CPU)
    _spec('e7', 'MC-Fake HGB', 'local', ['nullseed/e7_ns0.pkl:0'] + [f'nullseed/e7_ns{k}.pkl:{k}' for k in NS],
          'Emp S+Z+J', ['DP-Null', 'TS-Null'], Ps=('P3', 'P4')),
    _spec('e10_t15', 'Twitter15 HGB', 'local', ['e10/e10_t15.pkl:0'] + [f'nullseed/e10_t15_ns{k}.pkl:{k}' for k in NS],
          'Emp S+Z+J', ['DP-Null', 'TS-Null'], stage='hgb', subsets=('hepsi', 'derin')),
    _spec('e10_t16', 'Twitter16 HGB', 'local', ['e10/e10_t16.pkl:0'] + [f'nullseed/e10_t16_ns{k}.pkl:{k}' for k in NS],
          'Emp S+Z+J', ['DP-Null', 'TS-Null'], stage='hgb', subsets=('hepsi', 'derin')),
    _spec('e10_t16v', 'Twitter16 HGB veracity', 'local', ['e10/e10_t16.pkl:0'] + [f'nullseed/e10_t16_ns{k}.pkl:{k}' for k in NS],
          'Emp S+Z+J', ['DP-Null', 'TS-Null'], stage='hgb', task='veracity', subsets=('hepsi', 'derin'), metrics=('f1',)),
    _spec('e11', 'Weibo HGB', 'local', ['e11/e11_weibo.pkl:0'] + [f'nullseed/e11_weibo_ns{k}.pkl:{k}' for k in NS],
          'Emp S+Z+J', ['DP-Null', 'TS-Null'], stage='hgb', subsets=('hepsi', 'z_esl', 'z_der')),
    # Drive GNN (Colab)
    _spec('e8', 'MC-Fake GNN (b)', 'drive', ['13_rewired.pkl:0'] + [f'16_e8_ns{k}.pkl:{k}' for k in NS],
          'b_emp', ['b_dp', 'b_ts'], ['b_kenarsiz'], Ps=('P3', 'P4', 'P5')),
    _spec('e8b', 'MC-Fake GNN (gn, boyutlu)', 'drive', ['13b_sizeaware.pkl:0'],
          'gn_emp', ['gn_dp', 'gn_ts'], ['gn_kenarsiz'], Ps=('P3', 'P4', 'P5')),
    _spec('e9_hgb', 'PHEME HGB', 'drive', ['14_pheme_deep.pkl:0'] + [f'16_e9_ns{k}.pkl:{k}' for k in NS],
          'Emp S+Z+J', ['DP-Null', 'TS-Null'], stage='hgb', subsets=('hepsi', 'derin')),
    _spec('e9_gnn', 'PHEME GNN (b)', 'drive', ['14_pheme_deep.pkl:0'] + [f'16_e9_ns{k}.pkl:{k}' for k in NS],
          'b_emp', ['b_dp', 'b_ts'], ['b_kenarsiz'], stage='gnn', subsets=('hepsi', 'derin')),
    # Twitter E12: ayni ortamdaki kosular (§11 Bolum 5: 15_* ile 16_* arasinda GPU ortam farki var)
    _spec('e12_t15', 'Twitter15 BiGCN', 'drive', ['16_e12_t15_ns0r.pkl:0'] + [f'16_e12_t15_ns{k}.pkl:{k}' for k in NS],
          'bigcn_emp', ['bigcn_dp', 'bigcn_perm'], ['bigcn_kenarsiz'], stage='gnn', task='4sinif', metrics=('acc', 'auc')),
    _spec('e12_t16', 'Twitter16 BiGCN', 'drive', ['16_e12_t16_ns0r.pkl:0'] + [f'16_e12_t16_ns{k}.pkl:{k}' for k in NS],
          'bigcn_emp', ['bigcn_dp', 'bigcn_perm'], ['bigcn_kenarsiz'], stage='gnn', task='4sinif',
          metrics=('acc', 'auc', 'ver_f1')),
    _spec('e12_weibo', 'Weibo BiGCN', 'drive', ['15_weibo.pkl:0'] + [f'16_e12_weibo_ns{k}.pkl:{k}' for k in NS],
          'bigcn_emp', ['bigcn_dp', 'bigcn_perm'], ['bigcn_kenarsiz'], stage='gnn', subsets=('hepsi', 'ze_hv'),
          metrics=('acc', 'auc')),
] + [
    _spec(f'e13_{enc}_{g}', f'PHEME {g} {enc}', 'drive', [f'17_{enc}.pkl:0'],
          f'emp_{g}', [f'dp_{g}', f'perm_{g}'], [f'kenarsiz_{g}'], stage='gnn', subsets=('hepsi', 'derin'),
          metrics=('f1', 'auc'))
    for enc in ('roberta', 'bertweet') for g in ('bigcn', 'sage')
]


def unit_diffs(rows, sel, a, b, metric):
    """{birim: ort_seed(a - b)} ortak seed'ler uzerinden; NaN birimler atlanir."""
    acc = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rows:
        if sel(r) and r['model'] in (a, b) and metric in r and r[metric] == r[metric]:
            acc[r['grp']][r['model']][r['seed']] = r[metric]
    out = {}
    for u, d in acc.items():
        if a in d and b in d:
            s = sorted(set(d[a]) & set(d[b]))
            if s:
                out[u] = S.fmean(d[a][k] - d[b][k] for k in s)
    return out


def run_spec(sp, roots, delta):
    root = roots.get(sp['root'])
    if root is None:
        return []
    files = [f for f in sp['files'] if os.path.exists(os.path.join(root, f.rpartition(':')[0]))]
    if not files or files[0] != sp['files'][0]:
        print(f'[atlandi] {sp["key"]}: {os.path.join(root, sp["files"][0].rpartition(":")[0])} yok')
        return []
    rows, _ = load([os.path.join(root, f) for f in files], set(sp['nulls']))
    add_means(rows, set(sp['nulls']), list(sp['metrics']))
    out = []
    for P in sp['Ps']:
        for sub in sp['subsets']:
            for metric in sp['metrics']:
                sel = lambda r: (r['P'] == P and r['subset'] == sub and r['task'] == sp['task']
                                 and (sp['stage'] is None or r['stage'] == sp['stage']))
                for c in sp['nulls'] + sp['others']:
                    b = f'{c}@ort' if c in sp['nulls'] else c
                    d = unit_diffs(rows, sel, sp['ref'], b, metric)
                    if len(d) < 2:
                        continue
                    r = tost(list(d.values()), delta)
                    r.update(key=sp['key'], label=sp['label'], P=P, subset=sub, metric=metric, ref=sp['ref'], comp=c,
                             n_null=len(files), units=sorted(map(str, d)))
                    out.append(r)
    return out


def print_table(res, delta):
    print(f'\nTOST, delta = {delta}; fark = gercek - karsilastirma (pozitif = gercek graf iyi); birim = olay / konu / katman')
    print(f'{"satir":28s}{"P":>5s}{"alt kume":>9s}{"metrik":>8s}{"karsilastirma":>16s}{"K":>3s}{"ns":>3s}'
          f'{"fark":>8s}{"%90 GA":>19s}{"p_TOST":>8s}{"esd.":>6s}{"d_min":>7s}')
    for r in res:
        lo, hi = r['ci90']
        print(f'{r["label"][:28]:28s}{str(r["P"]):>5s}{r["subset"]:>9s}{r["metric"]:>8s}{r["comp"][:16]:>16s}{r["K"]:>3d}'
              f'{r["n_null"]:>3d}{r["mean"]:>+8.3f}{f"[{lo:+.3f}, {hi:+.3f}]":>19s}{r["p"]:>8.3f}'
              f'{"evet" if r["eq"] else "hayir":>6s}{r["delta_min"]:>7.3f}')
    ok = [r for r in res if r['eq']]
    print(f'\nesdeger (delta = {delta}): {len(ok)} / {len(res)} karsilastirma')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--local', help='yerel data/processed dizini (E7, E10, E11)')
    ap.add_argument('--drive', help="Drive results/ dizini (E8, E9, E12, E13)")
    ap.add_argument('--delta', type=float, default=0.02)
    ap.add_argument('--only', nargs='+', help='yalnizca bu anahtarlar: ' + ' '.join(s['key'] for s in SPECS))
    ap.add_argument('--out', help='sonuclari pickle olarak kaydet')
    args = ap.parse_args()
    roots = {k: v for k, v in (('local', args.local), ('drive', args.drive)) if v}
    res = []
    for sp in SPECS:
        if args.only is None or sp['key'] in args.only:
            res += run_spec(sp, roots, args.delta)
    print_table(res, args.delta)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out, 'wb') as f:
            pickle.dump({'delta': args.delta, 'results': res}, f)
        print(f'kaydedildi: {args.out}')


if __name__ == '__main__':
    main()

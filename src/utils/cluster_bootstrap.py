"""Konu / olay bazinda guven araliklari (danisman yorumu: "confidence interval", konu uzerinden bootstrap).

Soru: LOTO (MC-Fake, 5 konu) ve LOEO (PHEME, 9 olay) ortalamalarimiz ne kadar belirsiz? Simdiye kadar
"+/- seed std" raporladik; bu sadece egitim rastgeleligini olcuyor. Asil belirsizlik kaynagi hangi
konularin / olaylarin elimizde oldugu: baska 5 konu secilseydi ortalama ne kadar oynardi?

Birim = test konusu / olayi (fold). Her model icin skor matrisi M [K birim x S seed] (seed'ler birimler
arasinda ayni split tohumu, modeller arasinda eslesik).

  seed GA     seed ortalamalari (birimler uzerinden ortalama) uzerinde t araligi. Eski "+/- std"nin GA hali.
  konu GA     hiyerarsik bootstrap: birimleri iadeli sec, her secilen birimde seed'leri iadeli sec, ortalama
              al; %2.5 / %97.5 yuzdelikleri (B = 10000). K kucukken (5) yuzdelik bootstrap dar kalir,
              bu yuzden yaninda birim ortalamalari uzerinde t araligi (df = K - 1) da veriliyor.
  fark        A - B ayni (birim, seed) ciftleri uzerinde -> ayni iki GA (* = t GA 0i dislar, ~ = sadece
              boot GA dislar) + kac birimde A > B +
              birim ortalamalari uzerinde kesin isaret-cevirme (sign-flip) testi. K = 5'te en kucuk iki
              yonlu p = 2 / 32 = 0.0625: 5 konuyla konu duzeyinde hicbir fark %5'te anlamli cikamaz.

Sadece numpy. Girdi bicimi: {model: {birim: dizi(S)}}; asagidaki adaptorler 08 / 09 / 11 RESULTS
pickle'larini ve E1 / 08 Ek 2 satir listelerini bu bicime ceviriyor.

Kullanim (yerel, E1 satirlari):
    python -m src.utils.cluster_bootstrap --e1_rows data/processed/mcfake/e1_meta_probe_rows.pkl
Colab (Drive pickle'lari): python -m src.utils.cluster_bootstrap --results_dir <Drive>/results
notebooks/12 -> "Bolum 3" bunu cagiriyor.
"""

import argparse
import itertools
import pickle

import numpy as np

B_DEFAULT = 10000
# t_{0.975, df}; df > 30 icin 1.96'ya yakin, burada K <= 9
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df):
    return T975.get(df, T975[max(k for k in T975 if k <= df)] if df > 0 else float('nan'))


def to_matrix(per_unit, units):
    """{birim: dizi(S)} -> [K x S]; tek degerli birimler (seed'siz trivial) S'ye genisletilir."""
    arrs = [np.atleast_1d(np.asarray(per_unit[u], dtype=float)) for u in units]
    S = max(len(a) for a in arrs)
    return np.stack([np.full(S, a[0]) if len(a) == 1 else a for a in arrs])


def t_interval(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float('nan'), float('nan')
    h = t975(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def hier_boot(M, B=B_DEFAULT, seed=0):
    """M [K x S] -> B adet bootstrap ortalamasi (birimler, sonra birim icinde seed'ler iadeli)."""
    rng = np.random.default_rng(seed)
    K, S = M.shape
    ui = rng.integers(0, K, (B, K))
    si = rng.integers(0, S, (B, K, S))
    return M[ui[..., None], si].mean(axis=(1, 2))


def sign_flip_p(d):
    """Birim ortalamalari d uzerinde kesin iki yonlu isaret-cevirme testi (H0: fark 0, simetrik)."""
    d = np.asarray(d, dtype=float)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    null = np.abs((signs * d).mean(axis=1))
    return float((null >= abs(d.mean()) - 1e-12).mean())


def summarize(M, B=B_DEFAULT, seed=0):
    bs = hier_boot(M, B, seed)
    unit_means = M.mean(axis=1)
    return {'mean': M.mean(), 'K': M.shape[0], 'S': M.shape[1],
            'seed_ci': t_interval(M.mean(axis=0)),
            'boot_ci': tuple(np.percentile(bs, [2.5, 97.5])),
            'unit_t_ci': t_interval(unit_means),
            'unit_means': unit_means,
            'wins': int((unit_means > 0).sum()),
            'p_flip': sign_flip_p(unit_means)}


def table(data, units, models, refs, title, B=B_DEFAULT, digits=3):
    """data {model: {birim: dizi}} -> yazdirilmis tablo; donus {model: ozet, (model, ref): fark ozeti}."""
    out = {}
    f = f'.{digits}f'
    ci = lambda c: f'[{c[0]:{f}}, {c[1]:{f}}]'
    models = [m for m in models if m in data and all(u in data[m] for u in units)]
    bad = [u for u in units if any(not np.all(np.isfinite(to_matrix(data[m], [u]))) for m in models)]
    units = [u for u in units if u not in bad]  # ornegin tek sinifli olayda AUC tanimsiz
    print(f'\n### {title}  (K = {len(units)} birim: {", ".join(map(str, units))})'
          + (f'  [cikarildi, NaN: {", ".join(map(str, bad))}]' if bad else ''))
    if not units:
        print('(gecerli birim yok - atlandi)')
        return out
    print(f'{"model":24s}{"ort":>7s}{"seed GA":>19s}{"konu GA (boot)":>19s}{"konu GA (t)":>19s}   birim ortalamalari')
    for m in models:
        if m not in data or any(u not in data[m] for u in units):
            continue
        r = out[m] = summarize(to_matrix(data[m], units), B)
        print(f'{m:24s}{r["mean"]:>7{f}}{ci(r["seed_ci"]):>19s}{ci(r["boot_ci"]):>19s}{ci(r["unit_t_ci"]):>19s}   '
              + ' '.join(f'{v:{f}}' for v in r['unit_means']))
    for ref in refs:
        if ref not in out:
            continue
        print(f'{"fark - " + ref:24s}{"ort":>7s}{"seed GA":>19s}{"konu GA (boot)":>19s}{"konu GA (t)":>19s} '
              f'{"kazanc":>7s}{"p_flip":>8s}')
        for m in models:
            if m == ref or m not in out:
                continue
            A, R = to_matrix(data[m], units), to_matrix(data[ref], units)
            s = min(A.shape[1], R.shape[1])  # E13: ft kollari 3 seed, dondurulmus 5 -> ortak seed'ler (sirali 0..s-1)
            D = A[:, :s] - R[:, :s]
            r = out[(m, ref)] = summarize(D, B)
            ex = lambda c: c[0] > 0 or c[1] < 0
            flag = '*' if ex(r['unit_t_ci']) else ('~' if ex(r['boot_ci']) else ' ')
            print(f'  {m:22s}{r["mean"]:>+7{f}}{ci(r["seed_ci"]):>19s}{ci(r["boot_ci"]):>19s}{ci(r["unit_t_ci"]):>19s}{flag}'
                  f'{r["wins"]:>5d}/{r["K"]:<2d}{r["p_flip"]:>8.3f}')
    return out


# --- adaptorler -------------------------------------------------------------------------------------

def from_rows(rows, select, unit_key, model_key, metric, seed_key='seed'):
    """Satir listesi (E1, 08 Ek 2) -> ({model: {birim: dizi(seed)}}, birimler)."""
    acc = {}
    for r in rows:
        if not select(r) or metric not in r:
            continue
        acc.setdefault(r[model_key], {}).setdefault(r[unit_key], {})[r[seed_key]] = r[metric]
    data = {m: {u: np.array([v[s] for s in sorted(v)]) for u, v in d.items()} for m, d in acc.items()}
    units = sorted({u for d in data.values() for u in d})
    return data, units


def from_mcfake_results(R, P, group='loto', metric='f1', hybrid=False):
    """09 / 11 RESULTS -> ({model: {konu: dizi(seed)}}, konular). 11'de P5 = P4 koşusunun '_p5' alanlari."""
    base = 'P4' if (hybrid and P == 'P5') else P
    keys = sorted({k for (k, _, _) in R['runs'] if k.startswith(base + '/') and
                   (k.split('/')[-1].startswith('loto:') if group == 'loto' else not k.split('/')[-1].startswith('loto:'))})
    seeds = sorted({s for (_, _, s) in R['runs']})
    models = sorted({m for (_, m, _) in R['runs']})
    idx = 0 if metric == 'f1' else 1
    field = metric + ('_p5' if hybrid and P == 'P5' else '')
    tsuf = '#P5' if hybrid and P == 'P5' else ''
    unit = lambda k: k.split('/')[-1].replace('loto:', '')
    data = {}
    for m in models:
        try:
            data[m] = {unit(k): np.array([R['runs'][(k, m, s)][field] if hybrid else R['runs'][(k, m, s)][idx]
                                          for s in seeds]) for k in keys}
        except KeyError:
            pass
    for t in ('majority', 'topic', 'source', 'stratified'):
        try:
            data[t] = {unit(k): np.array([R['trivial'][(k + tsuf, s)][t][idx] for s in seeds]) for k in keys}
        except KeyError:
            pass
    return data, [unit(k) for k in keys]


def from_pheme_08(R):
    """08 RESULTS (sadece LOEO macro-F1; trivial olay basina tek deger) -> ({model: {olay: dizi}}, olaylar)."""
    data = {m: dict(per_event) for m, per_event in R['loeo'].items()}
    data['trivial'] = {ev: np.array([v]) for ev, v in R['trivial'].items()}
    return data, sorted(R['trivial'])


def _load(path):
    import os
    if not os.path.exists(path):
        print(f'\n[atlandi] {path} yok')
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def report_e1(rows, B=B_DEFAULT):
    models = ['stratified', 'source', 'topic', 'zaman_mutlak', 'etkilesim', 'graf_meta', 'news_x',
              'goreli_hepsi', 'hepsi+zaman']
    for P in ('P3', 'P4', 'P5'):
        for metric in ('f1', 'auc'):
            data, units = from_rows(rows, lambda r: r['P'] == P and r['group'] == 'loto', 'split', 'model', metric)
            data = {m: {u.replace('loto:', ''): v for u, v in d.items()} for m, d in data.items()}
            table(data, [u.replace('loto:', '') for u in units], models, ['stratified', 'news_x'],
                  f'E1 meta veri probu - {P} LOTO {metric}', B=B)


def report_all(results_dir, B=B_DEFAULT, e1_rows=None):
    """Drive results/ altindaki 08 / 08 Ek 2 / 09 / 11 pickle'lari -> konu / olay GA tablolari."""
    R = _load(f'{results_dir}/09_mcfake_graph_classification.pkl')
    if R is not None:
        for P in ('P3', 'P4', 'P5'):
            for metric in ('f1', 'auc'):
                data, units = from_mcfake_results(R, P, 'loto', metric)
                table(data, units, ['stratified', 'source', "b'", 'b', 'c'], ["b'", 'stratified'],
                      f'09 MC-Fake {P} LOTO {metric}', B=B)
    R = _load(f'{results_dir}/11_mcfake_hybrid.pkl')
    if R is not None:
        for P in ('P3', 'P4', 'P5'):
            for metric in ('f1', 'auc'):
                data, units = from_mcfake_results(R, P, 'loto', metric, hybrid=True)
                table(data, units, ['stratified', 'source', "b'", 'H-yapi', 'H', 'H+DECOR', 'H+ET', 'H+ET+DECOR',
                                    'T', 'SGT'], ["b'", 'T', 'stratified'], f'11 MC-Fake hibrit {P} LOTO {metric}', B=B)
    rows = _load(f'{results_dir}/08_ek_path_a_probes.pkl')
    R = _load(f'{results_dir}/08_graph_classification.pkl')
    if R is not None:
        data, units = from_pheme_08(R)
        models = list(R['loeo']) + ['trivial']
        if rows is not None:  # Ek 2'nin stratified tabani: ayni LOEO split'leri, ayni seed'ler
            strat, _ = from_rows(rows, lambda r: r['P'] == 'loeo', 'grp', 'm', 'f1_4')
            data['stratified'] = strat['stratified']
            models.append('stratified')
        table(data, units, models, [models[0], 'stratified'], '08 PHEME LOEO 4-sinif macro-F1', B=B)
    if rows is not None:
        models = ['majority', 'stratified', 'kaynak_hesap_cogunlugu', 'zaman_mutlak', 'goreli_hepsi', 'metin_kNN']
        for metric in ('f1_4', 'f1_b', 'auc_b'):
            data, units = from_rows(rows, lambda r: r['P'] == 'loeo', 'grp', 'm', metric)
            table(data, units, [m for m in models if m in data] + [m for m in data if m not in models],
                  ['stratified', 'goreli_hepsi'], f'08 Ek 2 PHEME LOEO probu {metric}', B=B)
    if e1_rows is not None:
        rows = _load(e1_rows)
        if rows is not None:
            report_e1(rows, B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e1_rows', help='E1 satirlari (yerel: data/processed/mcfake/e1_meta_probe_rows.pkl)')
    ap.add_argument('--results_dir', help="Drive results/ dizini (08 / 09 / 11 pickle'lari)")
    ap.add_argument('--B', type=int, default=B_DEFAULT)
    args = ap.parse_args()
    if args.results_dir:
        report_all(args.results_dir, args.B, args.e1_rows)
    elif args.e1_rows:
        report_e1(_load(args.e1_rows), args.B)


if __name__ == '__main__':
    main()

"""Sekil (esdegerlik; makalede §4.2'deki sekil): gercek graf - null graf farklari, %90 GA ve +/- delta esdegerlik bandi (paper/results.md §4.2, Tablo 3).

Girdi: src.utils.tost ciktilari. Iki bicim okunuyor:
  - pickle ({'delta', 'results'}; `python -m src.utils.tost --local data/processed --out data/processed/tost_local.pkl`,
    Colab'da `--drive ... --out results/19_tost.pkl`)
  - tost'un yazdirdigi tablo (19_tost.log); pickle yoksa yedek. Sayilar 3 ondalikla, sekil cozunurlugu icin yeterli.

Iki panel: (a) gercek - DP-Null, (b) gercek - TS-Null / permutasyon. Kenarsiz karsilastirmalar sekilde yok
(ayri bir mudahale; metinde 9 / 28). Satirlar veri kumesine gore gruplu.

Sinif (paper/results.md ile ayni kural):
  esdeger        %90 GA (-delta, +delta) icinde
  guc yetersiz   esdeger degil, |ort| <= 0.010
  null iyi       esdeger degil, |ort| > 0.010 ve ort < 0  (ya da GA 0'in tamamen altinda)
  gercek iyi     esdeger degil, |ort| > 0.010 ve ort > 0  (ya da GA 0'in tamamen ustunde)
Renk + marker sekli birlikte (baski / renk korlugu icin).

Kullanim:
    python -m src.figures.equivalence data/processed/tost_local.pkl data/processed/19_tost.pkl \
        --out paper/figures/equivalence.pdf [--png]
"""

import argparse
import collections
import os
import pickle
import re

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SMALL = 0.010

# dataviz varsayilan paleti, kategorik slot 1-3 sabit sirada + notr gri; metin tokenleri
COL = {'eq': '#2a78d6', 'under': '#8c8b86', 'null': '#eb6834', 'real': '#1baf7a'}
MARK = {'eq': 'o', 'under': 'o', 'null': '<', 'real': '>'}
FILL = {'eq': True, 'under': False, 'null': True, 'real': True}
NAME = {'eq': 'Equivalent (90% CI within ±δ)', 'under': 'Not equivalent, |Δ| ≤ 0.010 (underpowered)',
        'null': 'Null graph better', 'real': 'Empirical graph better'}
INK, INK2, GRID, BAND = '#0b0b0b', '#52514e', '#e4e3df', '#eef3fb'

DATASETS = ['MC-Fake', 'PHEME', 'Twitter15', 'Twitter16', 'Weibo']
SUBSET = {'hepsi': 'all', 'derin': 'deep', 'z_esl': 'time-matched', 'z_der': 'time-matched deep',
          'ze_hv': 'time-matched'}
PROT = {'P3': 'unseen topic', 'P4': 'unseen topic + source', 'P5': 'prior-matched'}
METRIC = {'auc': 'AUC', 'acc': 'acc.', 'f1': 'F1', 'ver_f1': 'veracity F1'}


def load(path):
    if path.endswith('.pkl'):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        return [dict(label=r['label'], P=str(r['P']), subset=r['subset'], metric=r['metric'], comp=r['comp'],
                     mean=r['mean'], lo=r['ci90'][0], hi=r['ci90'][1], eq=bool(r['eq']), dmin=r['delta_min'])
                for r in d['results']], d['delta']
    rows, delta = [], 0.02
    pat = re.compile(r'(.+?)\s{2,}(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s+([+-][\d.]+)\s+'
                     r'\[([+-][\d.]+), ([+-][\d.]+)\]\s+([\d.]+)\s+(evet|hayir)\s+([\d.]+)')
    for line in open(path, encoding='utf-8'):
        m = re.search(r'delta = ([\d.]+)', line)
        if m:
            delta = float(m.group(1))
        m = pat.match(line.strip())
        if m:
            lab, P, sub, met, comp, _, _, d, lo, hi, _, e, dm = m.groups()
            rows.append(dict(label=lab.strip(), P=P, subset=sub, metric=met, comp=comp, mean=float(d), lo=float(lo),
                             hi=float(hi), eq=e == 'evet', dmin=float(dm)))
    return rows, delta


def kind(comp):
    c = comp.lower()
    if 'kenarsiz' in c:
        return None
    return 'dp' if 'dp' in c else 'ts'


def describe(r):
    """-> (veri kumesi, satir etiketi, siralama anahtari)."""
    lab = r['label']
    ds = next(d for d in DATASETS if lab.startswith(d))
    low = lab.lower()
    if 'hgb' in low:
        model, feat, order = 'HGB', 'tree features', 0
    elif 'gn,' in low:
        model, feat, order = 'GNN', 'graph only + size', 2
    elif '(b)' in low:
        model, feat, order = 'GNN', 'metadata', 1
    elif 'roberta' in low or 'bertweet' in low:
        enc = 'RoBERTa' if 'roberta' in low else 'BERTweet'
        model = 'Bi-GCN' if 'bigcn' in low else 'GraphSAGE'
        feat, order = enc, 4 + (0 if model == 'Bi-GCN' else 1) + (0 if enc == 'RoBERTa' else 2)
    else:
        model, feat, order = 'Bi-GCN', 'TF', 3
    metric = 'veracity F1' if 'veracity' in low else METRIC.get(r['metric'], r['metric'])
    where = PROT.get(r['P'], SUBSET.get(r['subset'], r['subset']))
    if r['P'] in PROT and r['subset'] != 'hepsi':
        where += ', ' + SUBSET.get(r['subset'], r['subset'])
    sub_order = ['hepsi', 'ze_hv', 'z_esl', 'derin', 'z_der'].index(r['subset'])
    label = f'{model} · {feat} · {where} · {metric}'
    return ds, label, (order, r['P'], sub_order, metric)


def classify(r):
    if r['eq']:
        return 'eq'
    if r['lo'] > 0:
        return 'real'
    if r['hi'] < 0:
        return 'null'
    if abs(r['mean']) <= SMALL:
        return 'under'
    return 'real' if r['mean'] > 0 else 'null'


def build(paths):
    rows, delta = [], 0.02
    for p in paths:
        rr, delta = load(p)
        rows += rr
    table = collections.OrderedDict()
    for r in rows:
        k = kind(r['comp'])
        if k is None:
            continue
        ds, label, key = describe(r)
        table.setdefault((ds, key, label), {})[k] = r
    items = sorted(table.items(), key=lambda kv: (DATASETS.index(kv[0][0]), kv[0][1]))
    return items, delta


def plot(items, delta, out, png=False):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.edgecolor': INK2,
                         'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK, 'pdf.fonttype': 42})
    # y konumlari: veri kumesi basliklari icin bosluk
    ys, labels, heads, y = [], [], [], 0.0
    last = None
    for (ds, _, label), _ in items:
        if ds != last:
            y += 0.6 if last is not None else 0.0
            heads.append((ds, y))
            y += 1.0
            last = ds
        ys.append(y)
        labels.append(label)
        y += 1.0
    height = 0.125 * y + 1.0
    fig, axes = plt.subplots(1, 2, figsize=(7.0, height), sharey=True, gridspec_kw={'wspace': 0.06})
    counts = {}
    for ax, k, title in zip(axes, ['dp', 'ts'], ['(a) Empirical − DP-Null', '(b) Empirical − TS-Null / permuted']):
        ax.axvspan(-delta, delta, color=BAND, zorder=0, lw=0)
        ax.axvline(0, color=INK2, lw=0.6, zorder=1)
        for x in (-delta, delta):
            ax.axvline(x, color='#9ec5f4', lw=0.6, ls=(0, (3, 2)), zorder=1)
        c = collections.Counter()
        for yy, (_, rr) in zip(ys, items):
            r = rr.get(k)
            if r is None:
                continue
            cl = classify(r)
            c[cl] += 1
            ax.plot([r['lo'], r['hi']], [yy, yy], color=COL[cl], lw=1.4, solid_capstyle='round', zorder=2)
            ax.plot(r['mean'], yy, marker=MARK[cl], ms=4.2, mec=COL[cl], mew=1.0,
                    mfc=COL[cl] if FILL[cl] else 'white', zorder=3, ls='none')
        counts[k] = c
        n = sum(c.values())
        ax.set_title(f'{title}\n{c["eq"]} / {n} equivalent', fontsize=7.5, color=INK, loc='left')
        ax.set_xlim(-0.105, 0.095)
        ax.set_xticks([-0.10, -0.05, -delta, 0, delta, 0.05])
        ax.set_xticklabels(['−0.10', '−0.05', f'−{delta:g}', '0', f'+{delta:g}', '+0.05'])
        ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.set_xlabel('Difference (positive = empirical graph better)', color=INK2)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=6.3)
    axes[0].set_ylim(y, -0.8)
    for ds, yy in heads:
        axes[0].annotate(ds, xy=(0, yy), xycoords=('axes fraction', 'data'), xytext=(-4, 0),
                         textcoords='offset points', ha='right', va='center', fontsize=7, fontweight='bold', color=INK)
    handles = [Line2D([0], [0], color=COL[k], marker=MARK[k], mfc=COL[k] if FILL[k] else 'white', mec=COL[k],
                      lw=1.4, ms=4.2, label=NAME[k]) for k in ('eq', 'under', 'null', 'real')]
    fig.subplots_adjust(bottom=0.95 / height)
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.62, 0.0))
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    if png:
        fig.savefig(os.path.splitext(out)[0] + '.png', dpi=200, bbox_inches='tight')
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inputs', nargs='+', help='tost pickle (.pkl) ya da tost tablosu (.log / .txt)')
    ap.add_argument('--out', default='paper/figures/equivalence.pdf')
    ap.add_argument('--png', action='store_true', help='ayrica onizleme PNG')
    args = ap.parse_args()
    items, delta = build(args.inputs)
    counts = plot(items, delta, args.out, args.png)
    for k, c in counts.items():
        print(k, dict(c), 'toplam', sum(c.values()))
    print('satir:', len(items), '->', args.out)


if __name__ == '__main__':
    main()

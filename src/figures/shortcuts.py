"""Sekil (kisayollar; makalede §4.1'deki sekil): (RQ1; paper/results.md §4.1, Tablo 2).

(a) Rastgele split -> held-out dususu (Bi-GCN Twitter15/16 ve Weibo, ince ayarli dil modelleri PHEME). Satir basina
    sans cizgisi. Tek renkli (gri / koyu): renkli seriler yalniz (b)'de, iki panelde ayni renk farkli anlam tasimasin.
(b) Held-out rumour AUC: yalniz kaynak gonderi zamani, elle agac ozellikleri (HGB), metadata, Bi-GCN.

Degerler tek bir sonuc dosyasindan gelmiyor (E9-E13 farkli koşular); paper/figures/shortcuts_data.csv her degerin kaynagini
(Tablo 2 / notes/path_a_sizinti_eksenleri.md bolumu) tasiyor. Sayi degisirse once CSV, sonra bu script.

Kullanim:
    python -m src.figures.shortcuts [--data paper/figures/shortcuts_data.csv] [--out paper/figures/shortcuts.pdf] [--png]
"""

import argparse
import collections
import csv
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
# (a) tek renkli
A_STYLE = {'random': dict(marker='o', mfc='white', mec=INK2, color=INK2),
           'held-out': dict(marker='o', mfc=INK, mec=INK, color=INK),
           'held-out + time-matched': dict(marker='D', mfc=INK, mec=INK, color=INK)}
# (b) dataviz varsayilan kategorik slot 1-4, sabit sira + ayri marker sekilleri
B_SERIES = ['posting time only', 'tree features (HGB)', 'metadata', 'Bi-GCN']
B_STYLE = {'posting time only': ('#2a78d6', 'o'), 'tree features (HGB)': ('#eb6834', 's'),
           'metadata': ('#1baf7a', '^'), 'Bi-GCN': ('#eda100', 'D')}


def read(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    for r in rows:
        r['value'], r['chance'] = float(r['value']), float(r['chance'])
    return rows


def ordered(rows, panel):
    out = collections.OrderedDict()
    for r in rows:
        if r['panel'] == panel:
            out.setdefault(r['row'], []).append(r)
    return out


def style_axis(ax):
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(INK2)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel_a(ax, rows):
    data = ordered(rows, 'a')
    for i, (row, rr) in enumerate(data.items()):
        v = {r['series']: r['value'] for r in rr}
        chance = rr[0]['chance']
        ax.plot([min(v.values()), max(v.values())], [i, i], color='#b5b4ae', lw=1.6, solid_capstyle='round', zorder=1)
        ax.plot([chance, chance], [i - 0.28, i + 0.28], color=INK2, lw=1.0, zorder=1)
        for s, x in v.items():
            st = A_STYLE[s]
            ax.plot(x, i, ls='none', ms=5, mew=1.1, marker=st['marker'], mfc=st['mfc'], mec=st['mec'], zorder=3)
        # yalniz ilk ve son deger etiketli (secici dogrudan etiket)
        lo_s = min(v, key=v.get)
        ax.annotate(f'{v[lo_s]:.2f}', (v[lo_s], i), xytext=(0, 5.5), textcoords='offset points', ha='center',
                    fontsize=6, color=INK2)
        ax.annotate(f'{v["random"]:.2f}', (v['random'], i), xytext=(0, 5.5), textcoords='offset points',
                    ha='center', fontsize=6, color=INK2)
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(list(data), fontsize=6.5)
    ax.set_ylim(len(data) - 0.4, -0.7)
    ax.set_xlim(0.15, 1.0)
    ax.set_xlabel('Score', color=INK2)
    ax.set_title('(a) Random split → held-out groups', loc='left', fontsize=7.5, color=INK)
    style_axis(ax)
    handles = [Line2D([0], [0], ls='none', ms=5, mew=1.1, marker=A_STYLE[s]['marker'], mfc=A_STYLE[s]['mfc'],
                      mec=A_STYLE[s]['mec'], label=s) for s in A_STYLE]
    handles.append(Line2D([0], [0], color=INK2, lw=1.0, marker='|', ls='none', ms=7, label='chance'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False, fontsize=6.3)


def panel_b(ax, rows):
    data = ordered(rows, 'b')
    off = {s: (k - 1.5) * 0.17 for k, s in enumerate(B_SERIES)}
    for i, (row, rr) in enumerate(data.items()):
        for r in rr:
            col, mk = B_STYLE[r['series']]
            ax.plot(r['value'], i + off[r['series']], ls='none', marker=mk, ms=4.6, mfc=col, mec='white', mew=0.6,
                    zorder=3)
        t = next(r['value'] for r in rr if r['series'] == 'posting time only')
        ax.annotate(f'{t:.2f}', (t, i + off['posting time only']), xytext=(5, 0), textcoords='offset points',
                    va='center', fontsize=6, color=INK2)
    ax.axvline(0.5, color=INK2, lw=0.8, zorder=1)
    ax.text(0.495, -0.62, 'chance', fontsize=6, color=INK2, va='center', ha='right')
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(list(data), fontsize=6.5)
    ax.set_ylim(len(data) - 0.4, -0.7)
    ax.set_xlim(0.4, 1.02)
    ax.set_xlabel('Held-out rumour AUC', color=INK2)
    ax.set_title('(b) Held-out rumour AUC by input', loc='left', fontsize=7.5, color=INK)
    style_axis(ax)
    handles = [Line2D([0], [0], ls='none', marker=B_STYLE[s][1], ms=4.6, mfc=B_STYLE[s][0], mec='white', mew=0.6,
                      label=s) for s in B_SERIES]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False, fontsize=6.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='paper/figures/shortcuts_data.csv')
    ap.add_argument('--out', default='paper/figures/shortcuts.pdf')
    ap.add_argument('--png', action='store_true')
    args = ap.parse_args()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'xtick.color': INK2, 'ytick.color': INK,
                         'pdf.fonttype': 42})
    rows = read(args.data)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={'wspace': 0.75, 'width_ratios': [1.15, 1]})
    panel_a(a, rows)
    panel_b(b, rows)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, bbox_inches='tight')
    if args.png:
        fig.savefig(os.path.splitext(args.out)[0] + '.png', dpi=200, bbox_inches='tight')
    print(len(rows), 'deger ->', args.out)


if __name__ == '__main__':
    main()

"""Sekil (null graf semasi; makalede §3.4): kucuk bir ornek agac ve null karsiliklari.

Null agaclar elle cizilmiyor: deneylerdeki src.data.mcfake_null_models.dp_null / ts_null ile uretiliyor. Dugum rengi ve
etiketi gonderi zamani (dakika, kokten itibaren; tek tonlu sira: acik = erken, koyu = gec).
  (a) Empirical    ornek yayilim agaci
  (b) DP-Null      zamanlar ve cikis dereceleri ayni, ebeveynler onceki dugumlerden yeniden cekilmis
  (c) TS-Null      topoloji ayni, zamanlar rastgele bir topolojik siraya yeniden atanmis
  (d) Edgeless     dugumler ayni, kenar yok
Permutasyon (zamansiz Bi-GCN agaclari) (c) ile ayni mantik: topoloji sabit, kok-disi dugumlerin ozellikleri karisik.

Kullanim:
    python -m src.figures.null_schematic [--out paper/figures/null_schematic.pdf] [--png] [--seed 2]
"""

import argparse
import collections
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data.mcfake_null_models import dp_null, ts_null  # noqa: E402

INK, INK2 = '#0b0b0b', '#52514e'
EDGE = '#9a9993'
# dataviz varsayilan mavi rampasi (sequential), acik -> koyu
RAMP = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#2a78d6', '#1c5cab', '#104281', '#0d366b']

# ornek agac: dugum indeksi = zaman sirasi (dp_null / ts_null bunu bekliyor); kok = 0
PARENT = np.array([0, 0, 0, 1, 1, 3, 0, 2, 5, 6, 0, 4])
TIME = np.array([0, 2, 3, 5, 8, 12, 15, 20, 30, 45, 60, 90], dtype=float)


def depth_of(parent):
    d = np.zeros(len(parent), dtype=int)
    for v in range(1, len(parent)):
        d[v] = d[parent[v]] + 1
    return d


def layout(parent, t):
    """Duzenli agac yerlesimi: yapraklar sirayla, ebeveyn cocuklarinin ortasinda; cocuklar zamana gore."""
    ch = collections.defaultdict(list)
    for v in range(1, len(parent)):
        ch[parent[v]].append(v)
    for k in ch:
        ch[k].sort(key=lambda v: t[v])
    x, nxt = {}, [0]

    def place(u):
        if not ch[u]:
            x[u] = nxt[0]
            nxt[0] += 1
        else:
            for c in ch[u]:
                place(c)
            x[u] = float(np.mean([x[c] for c in ch[u]]))
    place(0)
    d = depth_of(parent)
    return {v: (x[v], -d[v]) for v in range(len(parent))}


def colour(tv, tmax):
    k = int(round((len(RAMP) - 1) * np.log1p(tv) / np.log1p(tmax)))
    return RAMP[k], ('white' if k >= 4 else INK)


def draw(ax, parent, t, title, sub, edges=True, pos=None):
    pos = pos or layout(parent, t)
    if edges:
        for v in range(1, len(parent)):
            (x0, y0), (x1, y1) = pos[parent[v]], pos[v]
            ax.plot([x0, x1], [y0, y1], color=EDGE, lw=1.0, zorder=1)
    for v, (x, y) in pos.items():
        fc, tc = colour(t[v], TIME.max())
        ax.scatter([x], [y], s=150, c=fc, edgecolors='white', linewidths=1.2, zorder=2)
        ax.text(x, y, f'{int(t[v])}', ha='center', va='center', fontsize=5.6, color=tc, zorder=3)
    ax.set_title(title, loc='left', fontsize=7.5, color=INK, pad=3)
    ax.text(0, -0.04, sub, transform=ax.transAxes, fontsize=6, color=INK2, va='top', ha='left', wrap=True)
    ax.set_axis_off()
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='paper/figures/null_schematic.pdf')
    ap.add_argument('--png', action='store_true')
    ap.add_argument('--seed', type=int, default=2, help='null orneklerinin seed\'i (gorunur bir yeniden baglama icin)')
    args = ap.parse_args()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    n = len(PARENT)
    rng = np.random.default_rng(args.seed)
    p_dp, t_dp = dp_null(n, PARENT.copy(), TIME.copy(), rng)
    p_ts, t_ts = ts_null(n, PARENT.copy(), TIME.copy(), rng)
    # kontroller: DP cikis derecesi + zaman ayni; TS topoloji ayni, zaman cok-kumesi ayni
    assert (np.bincount(p_dp[1:], minlength=n) == np.bincount(PARENT[1:], minlength=n)).all()
    assert (t_dp == TIME).all() and (p_ts == PARENT).all() and sorted(t_ts) == sorted(TIME)
    changed = int((p_dp[1:] != PARENT[1:]).sum())
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0), gridspec_kw={'wspace': 0.12})
    pos = draw(axes[0], PARENT, TIME, '(a) Empirical', 'Observed cascade;\nlabel = minutes after\nthe source post.')
    draw(axes[1], p_dp, t_dp, '(b) DP-Null', 'Same times and out-degrees;\nparents redrawn from\nearlier posts.')
    # TS-Null: topoloji ayni -> gercek agacin konumlari (yalniz etiketler / renkler degisir)
    draw(axes[2], p_ts, t_ts, '(c) TS-Null', 'Same topology; times\nreassigned along a random\ntopological order.', pos=pos)
    draw(axes[3], PARENT, TIME, '(d) Edgeless', 'Same posts and times;\nno edges.', edges=False, pos=pos)
    ys = [y for p in (pos, layout(p_dp, t_dp)) for _, y in p.values()]
    xs = [x for p in (pos, layout(p_dp, t_dp)) for x, _ in p.values()]
    for ax in axes:
        ax.set_ylim(min(ys) - 0.5, 0.6)
        ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, bbox_inches='tight')
    if args.png:
        fig.savefig(os.path.splitext(args.out)[0] + '.png', dpi=200, bbox_inches='tight')
    print(f'DP-Null: {changed}/{n - 1} ebeveyn degisti, maks. derinlik {depth_of(PARENT).max()} -> '
          f'{depth_of(p_dp).max()}; TS-Null: {int((t_ts != TIME).sum())}/{n} zaman degisti -> {args.out}')


if __name__ == '__main__':
    main()

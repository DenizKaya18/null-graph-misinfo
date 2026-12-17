"""E9: PHEME derin thread'ler - yayilim yapisi derin agaclarda ise yariyor mu? (danisman 22 Ekim degerlendirmesi,
madde 2: "en az 20 dugum ve en az 3 derinlik iceren thread'lerde graf yapisi gercekten ise yariyor mu";
notes/path_a_sizinti_eksenleri.md -> E9, eksen F / Path C).

Neden: MC-Fake agaclari yildiz (medyan maks. derinlik 1), E7 / E8 / E8b'nin "yapi katkisiz" sonucu veri
kumesinin yapisal yoksullugundan geliyor olabilir. PHEME reply agaclarinin p90'i derinlik 8. Ayni iki testi
(E7: elle ozellik + null agac, HGB; E8: GNN null graflarla) PHEME'de, derin alt kumede ayrica yapiyoruz.

Agac (08 Bolum 3 ile ayni kurallar): kaynak tweet = dugum 0; JSON'u olan reaksiyonlar; structure.json'daki
ebeveyn, JSON'u olmayan ara dugumler atlanarak en yakin mevcut ataya baglanir, structure.json'da olmayan
reaksiyon kaynaga baglanir. Dugum sirasi: kokten baslayip sinirdaki en erken dugum (ebeveyn hep cocuktan once,
zaman sirasina en yakin topolojik sira) - E7'nin ts_null / dp_null fonksiyonlari bu sirayi bekliyor.
Derinlik agactaki kenar sayisi (08'de structure.json derinligiydi; silinmis ara dugumler sayilmiyor, ayni tanim
null agaclarda da yeniden hesaplanabilsin diye).

Alt kumeler (gercek agactan): hepsi | orta: n >= 10 ve maks. derinlik >= 2 | derin: n >= 20 ve maks. derinlik >= 3.

(A) HGB (E7'nin PHEME karsiligi, egitim CPU): ozellikler E7'nin S (yapi) / Z (zaman cok-kumesi) / J (yapi x zaman)
    gruplari + 08'in 10 boyutlu news_x'i. Null agaclar TS-Null (topoloji sabit, zamanlar karisik -> sadece J
    bozulur) ve DP-Null (zamanlar + cikis dereceleri sabit, ebeveynler yeniden secilir -> S'nin derinlik kismi ve
    J bozulur). Gorevler: rumour (ikili, Mu ve ark. 2023), 4sinif (08 protokolu), veracity (sadece rumour'lar,
    3 sinif). Split'ler alt kume icinde: rastgele (etikete gore tabakali 70 / 30) ve LOEO (test = olay).
(B) GNN (E8'in PHEME karsiligi, GPU): 08'in b'si (2x SAGEConv(64) -> mean+max pool -> news_x ile concat), 08'in
    egitim dongusu ve 08'in split'leri (make_split / make_loeo_split birebir). Tum thread'lerle egitilir, test
    kumesi alt kumelere ayrilarak olculur. Graf varyantlari emp / ts / dp / kenarsiz (E8 ile ayni anlam);
    dugum ozellikleri 08'in 7 boyutu (yazar profili 4 + log dt + kaynak bayragi + log derinlik).
    Modeller: b' (news_x MLP), b_<graf>, gn_<graf> (graf dali + log dugum sayisi, news_x yok; E8b).
    Gorevler rumour ve 4sinif; her ikisinde 'auc' = rumour AUC (4sinif'ta 1 - p(non-rumour)).

Sonuc satirlari {stage, task, subset, P, grp, seed, model, f1, auc, n_te} -> cluster_bootstrap.from_rows ile olay
GA'lari. --out pickle'i devam ettirilebilir (HGB asamasi tek parca, GNN her kosudan sonra kaydedilir).

Kullanim (Colab; parsed_threads.pkl = 08 Bolum 1'in Drive onbellegi):
    python -m src.models.pheme_deep_threads <Drive>/data/parsed_threads.pkl --out results/14_pheme_deep.pkl
        [--stages hgb gnn] [--seeds 5] [--epochs 200] [--models ...] [--tasks rumour 4sinif]
    python -m src.models.pheme_deep_threads --report results/14_pheme_deep.pkl
"""

import argparse
import collections
import heapq
import math
import os
import pickle
import statistics as S
import time
from datetime import datetime

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

from src.data.mcfake_null_models import dp_null, features as tree_features, ts_null

LABELS = ['non-rumour', 'true-rumour', 'false-rumour', 'unverified-rumour']
LABEL2IDX = {l: i for i, l in enumerate(LABELS)}
TIME_FMT = '%a %b %d %H:%M:%S %z %Y'
SUBSETS = {'hepsi': (0, 0), 'orta': (10, 2), 'derin': (20, 3)}  # (min dugum, min maks. derinlik)
HGB_TASKS = ['rumour', '4sinif', 'veracity']
HGB_MODELS = ['news_x', 'Emp S+Z+J', 'statik S+Z', 'TS-Null', 'DP-Null', 'S', 'J', 'news_x+SZJ', 'news_x+DP-Null']
GNN_TASKS = ['rumour', '4sinif']
VARIANTS = ['emp', 'ts', 'dp', 'kenarsiz']
# Oncelik sirasi: kosu yarida kalirsa once en cok soru cevaplayanlar biter
GNN_MODELS = ["b'", 'b_emp', 'b_dp', 'b_ts', 'b_kenarsiz', 'gn_emp', 'gn_dp', 'gn_ts', 'gn_kenarsiz']
SEEDS = [0, 1, 2, 3, 4]
NODE_DIM = 7
MIN_TEST = 5  # alt kume x olay testinde bundan az thread -> satir yazilmaz


# --- 08 Bolum 2 / 3: news_x ve agac ---------------------------------------------------------------------

def log1p(x):
    return math.log1p(max(x, 0))


def ptime(created_at):
    try:
        return datetime.strptime(created_at, TIME_FMT).timestamp()
    except (ValueError, TypeError):
        return None


def user_key(u):
    return str(u.get('id') or u.get('id_str') or u.get('screen_name'))


def user_vec(u):
    u = u or {}
    return [log1p(u.get('followers_count', 0) or 0), log1p(u.get('friends_count', 0) or 0),
            log1p(u.get('statuses_count', 0) or 0), float(bool(u.get('verified', False)))]


def temporal_features(deltas):
    # 08 Bolum 2 (= 07 Bolum 6) ile birebir
    if len(deltas) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    duration = deltas[-1] - deltas[0]
    median_inter = S.median([deltas[i + 1] - deltas[i] for i in range(len(deltas) - 1)]) if len(deltas) >= 2 else 0.0
    if duration > 0:
        cutoff = deltas[0] + 0.10 * duration
        early = sum(1 for d in deltas if d <= cutoff) / len(deltas)
    else:
        early = 1.0
    return [log1p(duration), log1p(deltas[0]), log1p(median_inter), early]


def news_x_of(th):
    src = th['source_tweet']
    src_user = src.get('user', {}) or {}
    users = {user_key(src_user)} | {user_key(r.get('user', {}) or {}) for r in th['reaction_tweets']}
    src_t = ptime(src.get('created_at'))
    deltas = []
    for r in th['reaction_tweets']:
        rt = ptime(r.get('created_at'))
        if src_t is not None and rt is not None and rt - src_t >= 0:
            deltas.append(rt - src_t)
    deltas.sort()
    return [log1p(len(th['reaction_tweets'])), log1p(len(users))] + user_vec(src_user) + temporal_features(deltas)


def tweet_id(tw):
    return str(tw.get('id_str') or tw.get('id'))


def tree_of(th, with_tweets=False):
    """Thread -> (parent [n], t [n] sn kaynaga gore, ux [n x 4], istatistik); zaman-topolojik sirada, kok = 0.
    with_tweets: + dugum sirasindaki tweet JSON'lari (E13 metin baseline'i)."""
    src = th['source_tweet']
    root = tweet_id(src)
    tweets = {root: src}
    for r in th['reaction_tweets']:
        tweets.setdefault(tweet_id(r), r)
    raw = {}
    for p, c in th['structure_edges']:
        p, c = str(p), str(c)
        if c not in raw:
            raw[c] = p
    src_t = ptime(src.get('created_at'))
    dt = {}
    for k, tw in tweets.items():
        tt = ptime(tw.get('created_at'))
        dt[k] = (tt - src_t) if (tt is not None and src_t is not None) else 0.0
    dt[root] = 0.0
    st = collections.Counter()
    att = {}
    for k in tweets:
        if k == root:
            continue
        p = raw.get(k)
        if p is None:
            st['orphans'] += 1
            anc = root
        else:
            anc, hops = p, 0
            while anc not in tweets and anc in raw and hops < 1000:
                anc, hops = raw[anc], hops + 1
            if anc not in tweets or anc == k:
                anc = root
            if anc != p:
                st['reattached'] += 1
        att[k] = anc
    children = collections.defaultdict(list)
    for k, p in att.items():
        children[p].append(k)
    order, seen = [root], {root}
    heap = [(dt[c], c) for c in children[root]]
    heapq.heapify(heap)
    while heap:
        _, u = heapq.heappop(heap)
        if u in seen:
            continue
        seen.add(u)
        order.append(u)
        for c in children[u]:
            heapq.heappush(heap, (dt[c], c))
    rest = sorted((k for k in tweets if k not in seen), key=lambda k: dt[k])  # dongu: koke bagla
    st['cycle_to_root'] += len(rest)
    for k in rest:
        att[k] = root
    order += rest
    idx = {k: i for i, k in enumerate(order)}
    n = len(order)
    parent = np.zeros(n, dtype=np.int64)
    for k in order[1:]:
        parent[idx[k]] = idx[att[k]]
    t = np.array([dt[k] for k in order], dtype=np.float64)
    st['time_inversions'] += int(sum(t[v] < t[parent[v]] for v in range(1, n)))
    ux = np.array([user_vec(tweets[k].get('user')) for k in order], dtype=np.float32)
    if with_tweets:
        return parent, t, ux, st, [tweets[k] for k in order]
    return parent, t, ux, st


def depth_of(parent):
    d = np.zeros(len(parent), dtype=np.int64)
    for v in range(1, len(parent)):  # ebeveyn hep once
        d[v] = d[parent[v]] + 1
    return d


def build(threads, null_seed=0):
    """Tum thread'ler: etiketler, olaylar, news_x, agaclar + null agaclar, elle ozellikler (S, Z, J)."""
    rng = np.random.default_rng(null_seed)
    T = {'y4': np.array([LABEL2IDX[th['label']] for th in threads], dtype=np.int64),
         'event': np.array([th['event'] for th in threads]),
         'news_x': np.array([news_x_of(th) for th in threads], dtype=np.float32),
         'trees': {v: [] for v in VARIANTS}, 'feat': {v: [] for v in ('emp', 'ts', 'dp')}}
    agg = collections.Counter()
    n_nodes, max_depth = [], []
    np.seterr(invalid='ignore')  # ebeveynden once zamanli reply -> negatif gecikmenin log1p'si NaN (HGB eksik sayar)
    for th in threads:
        parent, t, ux, st = tree_of(th)
        agg.update(st)
        n = len(parent)
        d = depth_of(parent)
        n_nodes.append(n)
        max_depth.append(int(d.max()))
        t_ts = ts_null(n, parent, t, rng)[1] if n > 1 else t
        p_dp, _ = dp_null(n, parent, t, rng)
        assert np.array_equal(np.bincount(parent[1:], minlength=n), np.bincount(p_dp[1:], minlength=n))
        assert (p_dp[1:] < np.arange(1, n)).all()
        T['trees']['emp'].append((parent, t, d, ux))
        T['trees']['ts'].append((parent, t_ts, d, ux))
        T['trees']['dp'].append((p_dp, t, depth_of(p_dp), ux))
        T['trees']['kenarsiz'].append((None, t, d, ux))
        T['feat']['emp'].append(tree_features(n, parent, t))
        T['feat']['ts'].append(tree_features(n, parent, t_ts))
        T['feat']['dp'].append(tree_features(n, p_dp, t))
    T['feat'] = {v: tuple(np.array([r[i] for r in rows], dtype=np.float64) for i in range(3))
                 for v, rows in T['feat'].items()}
    T['n_nodes'], T['max_depth'] = np.array(n_nodes), np.array(max_depth)
    T['subsets'] = {s: np.where((T['n_nodes'] >= a) & (T['max_depth'] >= b))[0] for s, (a, b) in SUBSETS.items()}
    T['stats'] = agg
    (S_e, Z, J_e), (S_t, Z_t, J_t), (S_d, Z_d, J_d) = T['feat']['emp'], T['feat']['ts'], T['feat']['dp']
    assert np.allclose(S_e, S_t, equal_nan=True), 'TS-Null yapiyi degistirmemeli'
    assert np.allclose(Z, Z_t, equal_nan=True) and np.allclose(Z, Z_d, equal_nan=True), 'Z korunmali'
    NX = T['news_x'].astype(np.float64)
    T['X'] = {'news_x': NX, 'Emp S+Z+J': np.column_stack([S_e, Z, J_e]), 'statik S+Z': np.column_stack([S_e, Z]),
              'TS-Null': np.column_stack([S_e, Z, J_t]), 'DP-Null': np.column_stack([S_d, Z, J_d]),
              'S': S_e, 'J': J_e, 'news_x+SZJ': np.column_stack([NX, S_e, Z, J_e]),
              'news_x+DP-Null': np.column_stack([NX, S_d, Z, J_d])}
    return T


def describe(T, tree_lines=True):
    st, N = T['stats'], len(T['y4'])
    n_re = int(T['n_nodes'].sum()) - N
    if tree_lines:  # PHEME agac kurulumu + null agac istatistikleri (E10 kendi satirini yaziyor)
        print(f'{N} thread, {T["n_nodes"].sum()} dugum | yeniden baglanan {st["reattached"] / max(n_re, 1):.1%}, '
              f'kaynaga baglanan (structure.json disi) {st["orphans"] / max(n_re, 1):.1%}, dongu {st["cycle_to_root"]}, '
              f'ebeveynden once zamanli {st["time_inversions"] / max(n_re, 1):.1%}')
        nr = sum(int((tr[0][1:] != 0).sum()) for tr in T['trees']['emp'])
        ch = sum(int((tr[0][1:] != T['trees']['dp'][k][0][1:]).sum()) for k, tr in enumerate(T['trees']['emp']))
        tc = sum(int((tr[1] != T['trees']['ts'][k][1]).sum()) for k, tr in enumerate(T['trees']['emp']))
        print(f'kok-disi ebeveynli dugum {nr / max(n_re, 1):.1%} | DP-Null ebeveyn degisen {ch / max(n_re, 1):.1%} | '
              f'TS-Null zamani degisen {tc / max(n_re, 1):.1%}')
    events = sorted(set(T['event']))
    print(f'\n{"alt kume":10s}{"n":>6s}' + ''.join(f'{l[:9]:>10s}' for l in LABELS) + '   olay basina n')
    for s, idx in T['subsets'].items():
        c = np.bincount(T['y4'][idx], minlength=4)
        per_ev = ' '.join(f'{ev[:7]}={int((T["event"][idx] == ev).sum())}' for ev in events)
        print(f'{s:10s}{len(idx):>6d}' + ''.join(f'{x:>10d}' for x in c) + f'   {per_ev}')


# --- metrikler ---------------------------------------------------------------------------------------------

def f1m(y, pred, k):
    return f1_score(y, pred, labels=list(range(k)), average='macro', zero_division=0)


def auc_bin(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else float('nan')


def task_labels(T, task):
    """-> (y, k, uygun indeksler)."""
    y4 = T['y4']
    if task == 'rumour':
        return (y4 != 0).astype(np.int64), 2, np.arange(len(y4))
    if task == '4sinif':
        return y4, 4, np.arange(len(y4))
    return y4 - 1, 3, np.where(y4 != 0)[0]  # veracity: true / false / unverified


# --- (A) HGB -----------------------------------------------------------------------------------------------

def hgb_splits(idx, y, events, seeds):
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tr, te = [], []
        for c in np.unique(y[idx]):
            ii = idx[y[idx] == c].copy()
            rng.shuffle(ii)
            k = int(round(0.7 * len(ii)))
            tr.append(ii[:k])
            te.append(ii[k:])
        yield 'random', 'random', seed, np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))
    for ev in sorted(set(events[idx])):
        te = idx[events[idx] == ev]
        tr = idx[events[idx] != ev]
        if len(te) < MIN_TEST or len(np.unique(y[tr])) < 2:
            continue
        # HGB'de erken durdurma yok -> random_state sonucu degistirmiyor; LOEO split'i seed'den bagimsiz,
        # 5 seed ayni sayiyi 5 kez verirdi (08 Ek 2'nin LOEO seed std'si de bu yuzden ~0)
        yield 'loeo', ev, 0, tr, te


def run_hgb(T, seeds, models=HGB_MODELS, tasks=HGB_TASKS):
    rows, t0 = [], time.time()
    for task in tasks:
        y, k, ok = task_labels(T, task)
        for sub, sidx in T['subsets'].items():
            idx = np.intersect1d(sidx, ok)
            for P, grp, seed, tr, te in hgb_splits(idx, y, T['event'], seeds):
                base = {'stage': 'hgb', 'task': task, 'subset': sub, 'P': P, 'grp': grp, 'seed': seed, 'n_te': len(te)}
                p = np.bincount(y[tr], minlength=k) / len(tr)
                strat = np.random.default_rng(20_000 + seed).choice(k, size=len(te), p=p)
                rows.append({**base, 'model': 'stratified', 'f1': f1m(y[te], strat, k), 'auc': 0.5 if k == 2 else float('nan')})
                for m in models:
                    clf = HistGradientBoostingClassifier(class_weight='balanced', random_state=seed).fit(T['X'][m][tr], y[tr])
                    pr = np.zeros((len(te), k))
                    pr[:, clf.classes_] = clf.predict_proba(T['X'][m][te])
                    rows.append({**base, 'model': m, 'f1': f1m(y[te], pr.argmax(1), k),
                                 'auc': auc_bin(y[te], pr[:, 1]) if k == 2 else float('nan')})
            print(f'  HGB {task:8s} {sub:6s} n={len(idx):5d} tamam ({time.time() - t0:.0f} sn)', flush=True)
    return rows


# --- (B) GNN (08 Bolum 3-6) --------------------------------------------------------------------------------

def make_split(seed, y4):
    # 08 Bolum 5 ile birebir (4 sinifa gore tabakali 70 / 15 / 15)
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in range(len(LABELS)):
        idx = np.where(y4 == c)[0]
        rng.shuffle(idx)
        a, b = int(len(idx) * 0.7), int(len(idx) * 0.15)
        tr.append(idx[:a])
        va.append(idx[a:a + b])
        te.append(idx[a + b:])
    return [np.sort(np.concatenate(x)) for x in (tr, va, te)]


def make_loeo_split(event, seed, events, val_frac=0.15):
    # 08 Bolum 5 ile birebir
    rng = np.random.default_rng(seed)
    te = np.where(events == event)[0]
    trva = np.where(events != event)[0]
    rng.shuffle(trva)
    n_val = int(len(trva) * val_frac)
    return np.sort(trva[n_val:]), np.sort(trva[:n_val]), te


def gnn_specs(T, seeds):
    for seed in seeds:
        yield 'random', 'random', seed, make_split(seed, T['y4'])
    for ev in sorted(set(T['event'])):
        for seed in seeds:
            yield 'loeo', ev, seed, make_loeo_split(ev, seed, T['event'])


def run_gnn(T, R, args, save):
    import copy

    import torch
    import torch.nn.functional as F
    from torch_geometric.data import Batch, Data
    from torch_geometric.nn import SAGEConv, global_max_pool, global_mean_pool

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    N = len(T['y4'])
    news_x = torch.from_numpy(T['news_x']).to(device)
    ln = np.log1p(T['n_nodes'] - 1.0)
    size_x = torch.tensor(((ln - ln.mean()) / (ln.std() or 1.0))[:, None], dtype=torch.float, device=device)
    bigs = {}

    def big(variant):
        if variant not in bigs:
            data = []
            for parent, t, d, ux in T['trees'][variant]:
                x = np.column_stack([ux, np.log1p(np.maximum(t, 0)), np.zeros(len(t)), np.log1p(d)]).astype(np.float32)
                x[0, 5] = 1.0
                if parent is None or len(parent) < 2:
                    ei = torch.zeros((2, 0), dtype=torch.long)
                else:
                    c = np.arange(1, len(parent))
                    ei = torch.from_numpy(np.stack([np.concatenate([c, parent[1:]]), np.concatenate([parent[1:], c])]))
                data.append(Data(x=torch.from_numpy(x), edge_index=ei))
            b = Batch.from_data_list(data).to(device)
            b.graph_x, b.size_x = news_x, size_x
            bigs[variant] = b
        return bigs[variant]

    class MLPBaseline(torch.nn.Module):
        def __init__(self, in_dim, hidden, out, dropout=0.3):
            super().__init__()
            self.dropout = dropout
            self.l1, self.l2 = torch.nn.Linear(in_dim, hidden), torch.nn.Linear(hidden, hidden)
            self.lin = torch.nn.Linear(hidden, out)

        def forward(self, b):
            h = F.dropout(F.relu(self.l1(b.graph_x)), p=self.dropout, training=self.training)
            h = F.dropout(F.relu(self.l2(h)), p=self.dropout, training=self.training)
            return self.lin(h)

    class ThreadGraphClassifier(torch.nn.Module):
        """08'in ThreadGraphClassifier'i (GRL yok); gx_key: pool'a eklenen graf duzeyi girdi."""

        def __init__(self, gx_key, gx_dim, hidden, out, num_layers=2, dropout=0.3):
            super().__init__()
            self.dropout, self.gx_key = dropout, gx_key
            self.convs = torch.nn.ModuleList([SAGEConv(NODE_DIM if i == 0 else hidden, hidden) for i in range(num_layers)])
            self.hidden = torch.nn.Linear(2 * hidden + gx_dim, hidden)
            self.lin = torch.nn.Linear(hidden, out)

        def forward(self, b):
            x = b.x
            for conv in self.convs:
                x = F.dropout(F.relu(conv(x, b.edge_index)), p=self.dropout, training=self.training)
            n = b.num_graphs
            g = torch.cat([global_mean_pool(x, b.batch, size=n), global_max_pool(x, b.batch, size=n),
                           getattr(b, self.gx_key)], dim=1)
            return self.lin(F.dropout(F.relu(self.hidden(g)), p=self.dropout, training=self.training))

    def factory(model, k):
        if model == "b'":
            return lambda: MLPBaseline(news_x.shape[1], 64, k).to(device)
        kind = model.split('_', 1)[0]
        gx = {'b': ('graph_x', news_x.shape[1]), 'gn': ('size_x', 1)}[kind]
        return lambda: ThreadGraphClassifier(*gx, 64, k).to(device)

    def train_eval(seed, y, k, tr, va, b, make):
        # 08'in train_eval_once'i: agirlikli CE, Adam(0.002, wd 5e-4), full-batch, val macro-F1'e gore en iyi epoch
        torch.manual_seed(seed)
        model = make()
        counts = np.maximum(np.bincount(y[tr], minlength=k), 1)
        w = torch.tensor(counts.sum() / (k * counts), dtype=torch.float, device=device)
        y_t = torch.from_numpy(y).to(device)
        tr_t, va_t = torch.from_numpy(tr).to(device), torch.from_numpy(va).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=5e-4)
        best, best_state = -1.0, None
        for _ in range(args.epochs):
            model.train()
            opt.zero_grad()
            F.cross_entropy(model(b)[tr_t], y_t[tr_t], weight=w).backward()
            opt.step()
            model.eval()
            with torch.no_grad():
                v = f1m(y[va], model(b)[va_t].argmax(1).cpu().numpy(), k)
            if v > best:
                best, best_state = v, copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            return torch.softmax(model(b), dim=1).cpu().numpy()

    specs = list(gnn_specs(T, range(args.seeds)))
    print(f'GNN: device {device} | {len(specs)} split x {len(args.models)} model x {len(args.tasks)} gorev', flush=True)
    y4 = T['y4']
    for task in args.tasks:
        y, k, _ = task_labels(T, task)
        for model in args.models:  # model dongusu disarida: yarida kalan kosuda oncelikli modeller tamam
            variant = 'emp' if model == "b'" else model.split('_', 1)[1]
            for P, grp, seed, (tr, va, te) in specs:
                key = ('gnn', task, P, grp, seed, model)
                if key in R['done']:
                    continue
                t1 = time.time()
                prob = train_eval(seed, y, k, tr, va, big(variant), factory(model, k))
                score = prob[:, 1] if k == 2 else 1.0 - prob[:, 0]
                msg = []
                for sub, sidx in T['subsets'].items():
                    m = np.intersect1d(te, sidx)
                    if len(m) < MIN_TEST:
                        continue
                    f1, auc = f1m(y[m], prob[m].argmax(1), k), auc_bin((y4[m] != 0).astype(int), score[m])
                    R['rows'].append({'stage': 'gnn', 'task': task, 'subset': sub, 'P': P, 'grp': grp, 'seed': seed,
                                      'model': model, 'f1': f1, 'auc': auc, 'n_te': len(m)})
                    msg.append(f'{sub} F1 {f1:.3f} AUC {auc:.3f}')
                R['done'].add(key)
                save()
                print(f'  [{task:7s} {model:11s} {P}/{grp:17s} s{seed}] ' + ' | '.join(msg)
                      + f' ({time.time() - t1:.0f} sn) | toplam {(time.time() - t0) / 60:.0f} dk', flush=True)


# --- rapor -------------------------------------------------------------------------------------------------

HGB_PAIRS = [('Emp S+Z+J', 'TS-Null'), ('Emp S+Z+J', 'DP-Null'), ('Emp S+Z+J', 'statik S+Z'),
             ('news_x+SZJ', 'news_x'), ('news_x+SZJ', 'news_x+DP-Null'), ('Emp S+Z+J', 'stratified'),
             ('meta+SZJ', 'meta'), ('meta+SZJ', 'meta+DP-Null')]  # meta: E10 (Twitter15/16)
GNN_PAIRS = [('b_emp', "b'"), ('b_emp', 'b_dp'), ('b_emp', 'b_ts'), ('b_emp', 'b_kenarsiz'),
             ('gn_emp', 'gn_dp'), ('gn_emp', 'gn_ts'), ('gn_emp', 'gn_kenarsiz')]


def report(R, B=10000):
    from src.utils import cluster_bootstrap as cb

    rows = R['rows']
    if 'describe' in R:
        print(R['describe'])

    def per_seed(sel, key):
        acc = collections.defaultdict(list)
        for r in rows:
            if sel(r) and r[key] == r[key]:
                acc[r['seed']].append(r[key])
        return {s: S.fmean(v) for s, v in acc.items()}  # LOEO: olay ortalamasi

    for stage, pairs in (('hgb', HGB_PAIRS), ('gnn', R.get('gnn_pairs', GNN_PAIRS))):  # E12: BiGCN cifleri
        tasks = [t for t in (HGB_TASKS if stage == 'hgb' else GNN_TASKS) if any(r['stage'] == stage and r['task'] == t for r in rows)]
        order = ['stratified'] + R.get('hgb_models', HGB_MODELS) if stage == 'hgb' else list(R.get('gnn_models', GNN_MODELS))
        order += sorted({r['model'] for r in rows if r['stage'] == stage} - set(order))
        models = [m for m in order if any(r['stage'] == stage and r['model'] == m for r in rows)]
        for task in tasks:
            keys = (('auc', 'rumour AUC'), ('f1', 'macro-F1')) if task in ('rumour', '4sinif') else (('f1', 'macro-F1'),)
            if stage == 'hgb' and task == '4sinif':
                keys = (('f1', 'macro-F1'),)
            if stage == 'gnn' and 'gnn_keys' in R:
                keys = R['gnn_keys'][task]
            for key, title in keys:
                print(f'\n## {stage.upper()} {task} - {title} (seed ort.; LOEO = olay ortalamasi)')
                subs = list(dict.fromkeys(r['subset'] for r in rows if r['stage'] == stage))  # E11: ek alt kumeler
                cols = [(sub, P) for sub in subs for P in ('random', 'loeo')]
                print(f'{"":16s}' + ''.join(f'{sub[:5] + "/" + P[:4]:>12s}' for sub, P in cols))
                for m in models:
                    cells = []
                    for sub, P in cols:
                        v = list(per_seed(lambda r: r['stage'] == stage and r['task'] == task and r['subset'] == sub
                                          and r['P'] == P and r['model'] == m, key).values())
                        cells.append(f'{S.fmean(v):>12.3f}' if v else f'{"-":>12s}')
                    print(f'{m:16s}' + ''.join(cells))
                print(f'  paired farklar (ayni seed; * = |ort| > 2 x seed std)')
                for a, b in pairs:
                    line = f'  {a + " - " + b:30s}'[:32]
                    for sub, P in cols:
                        sel = lambda m: (lambda r: r['stage'] == stage and r['task'] == task and r['subset'] == sub
                                         and r['P'] == P and r['model'] == m)
                        x, y = per_seed(sel(a), key), per_seed(sel(b), key)
                        d = [x[s] - y[s] for s in x if s in y]
                        if not d:
                            line += f'{"-":>12s}'
                            continue
                        mu, sd = S.fmean(d), (S.stdev(d) if len(d) > 1 else 0.0)
                        line += f'{mu:>+11.3f}{"*" if len(d) > 1 and abs(mu) > 2 * sd else " "}'
                    print(line)
                for sub in R.get('ga_subsets', ('derin', 'hepsi')):
                    data, units = cb.from_rows(rows, lambda r: r['stage'] == stage and r['task'] == task
                                               and r['subset'] == sub and r['P'] == 'loeo', 'grp', 'model', key)
                    if units:
                        refs = R.get('ga_refs', [pairs[0][0], 'stratified' if stage == 'hgb' else "b'"])  # E13: birden cok ref
                        cb.table(data, units, models, refs,
                                 f'{stage.upper()} {task} {sub} LOEO {key} - olay GA', B=B)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('threads_pkl', nargs='?', help="08 Bolum 1'in onbellegi (parsed_threads.pkl)")
    ap.add_argument('--out', default='results/14_pheme_deep.pkl')
    ap.add_argument('--report', metavar='PKL')
    ap.add_argument('--stages', nargs='+', default=['hgb', 'gnn'], choices=['hgb', 'gnn'])
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--models', nargs='+', default=GNN_MODELS, choices=GNN_MODELS)
    ap.add_argument('--tasks', nargs='+', default=GNN_TASKS, choices=GNN_TASKS, help='GNN gorevleri')
    ap.add_argument('--null-seed', type=int, default=0)
    ap.add_argument('--smoke', type=int, default=0, help='hizli deneme: rastgele N thread')
    ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args()
    if args.report:
        with open(args.report, 'rb') as f:
            report(pickle.load(f), args.B)
        return
    assert args.threads_pkl, 'parsed_threads.pkl yolu gerekli'
    t0 = time.time()
    with open(args.threads_pkl, 'rb') as f:
        threads, _ = pickle.load(f)
    if args.smoke:
        threads = [threads[i] for i in np.sort(np.random.default_rng(0).choice(len(threads), args.smoke, replace=False))]
    T = build(threads, args.null_seed)
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        describe(T)
    print(buf.getvalue())
    print(f'agaclar + null agaclar + ozellikler hazir ({time.time() - t0:.0f} sn)', flush=True)

    config = {'epochs': args.epochs, 'null_seed': args.null_seed, 'smoke': args.smoke, 'n': len(threads)}
    if os.path.exists(args.out):
        with open(args.out, 'rb') as f:
            R = pickle.load(f)
        assert R['config'] == config, f"{args.out} farkli ayarla kaydedilmis: {R['config']} != {config}"
        print(f"onceki sonuclar: {len(R['done'])} kosu")
    else:
        R = {'config': config, 'rows': [], 'done': set()}
    R['describe'] = buf.getvalue()

    def save():
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out + '.tmp', 'wb') as f:
            pickle.dump(R, f)
        os.replace(args.out + '.tmp', args.out)

    if 'hgb' in args.stages and ('hgb',) not in R['done']:
        R['rows'] += run_hgb(T, range(args.seeds))
        R['done'].add(('hgb',))
        save()
    if 'gnn' in args.stages:
        run_gnn(T, R, args, save)
    save()
    print(f'bitti: {(time.time() - t0) / 60:.1f} dk | {args.out}')
    report(R, args.B)


if __name__ == '__main__':
    main()

"""E13: strong text baselines on PHEME - text model, all posts without edges, real graph and null graph with the
same input.

Question: in the earlier experiments (E8 / E9 / E12) the GNN node features were either text-free (PHEME: user + time)
or TF vectors (Bi-GCN). A natural objection: "with a strong language-model representation the contribution of
topology would show up." Here every node carries the representation of a pretrained language model; with the same
representations the arms source post, all posts without edges, real tree, null trees and "text + graph summary (no
edges)" are compared under event-disjoint (LOEO) testing. A fine-tuned language model serves as a text-only upper
reference.

Tree: E9's tree_of (rules of the PHEME parser; node order time-topological, root = 0). Text preprocessing:
@user -> '@USER', URL -> 'HTTPURL' (BERTweet convention), HTML escapes decoded.

Stages:
  embed  (GPU) every tweet -> frozen language-model representation (last layer, masked mean, max_len 128) + trees,
         null trees and summaries -> cache pickle (Drive). Encoder: --encoder roberta (roberta-base) |
         bertweet (vinai/bertweet-base).
  frozen (GPU, fast) arms on frozen representations (training loop of the PHEME GNNs: full batch, weighted CE, Adam
         2e-3 / wd 5e-4, 200 epochs, best validation macro-F1):
           kaynak         (source) MLP(e_source)
           ozet           (summary) MLP(e_source + structure / time summaries S+Z; E7's tree_features, no edges)
           <graph>_sage   node = e + source flag; 2x SAGE(64), undirected -> mean + max pooling, concatenated with a
                          projection of e_source (so it contains the source arm)
           <graph>_bigcn  Bi-GCN (TD + BU, root enhancement; the same architecture as E12, dense input)
         graph: emp (real tree) | kenarsiz (edgeless: node MLP + pooling) | dp (DP-Null: time order and out-degrees
         fixed, parents re-drawn) | perm (fixed topology, texts of non-root nodes shuffled within the tree). No TS-Null
         here: nodes have no time feature, so it would equal emp.
  ft     (GPU, slow) fine-tuning, AutoModelForSequenceClassification, lr 2e-5, batch 32, 4 epochs, wd 0.01,
         10% warm-up, weighted CE, best epoch by validation macro-F1 at the end of each epoch:
           ft_kaynak      source text (max_len 128)
           ft_yanit       (replies) source + replies in time order, joined with sep (max_len 256; BERTweet 128) -
                          the fine-tuned version of the "all posts, no edges" arm

Splits identical to E9 (make_split 70 / 15 / 15, make_loeo_split; validation = 15% of training). The test set is
evaluated on E9's subsets (hepsi / orta / derin = all / medium / deep). Tasks rumour (binary) and 4sinif (four-class);
metrics macro-F1, rumour AUC (for 4sinif 1 - p(non-rumour)), accuracy. Rows in E9 format (stage 'gnn') -> report
src.models.pheme_deep_threads.report, event CIs with cluster_bootstrap (ref: kaynak, emp_bigcn, emp_sage, ft_kaynak).

Usage (Colab; parsed_threads.pkl = cache of src.data.pheme_parse on Drive):
    python -m src.models.pheme_text_baseline embed <Drive>/data/parsed_threads.pkl --cache <Drive>/data/17_roberta.pkl
        [--encoder roberta|bertweet] [--hf-model name]
    python -m src.models.pheme_text_baseline frozen <cache> --out results/17_roberta.pkl [--seeds 5]
    python -m src.models.pheme_text_baseline ft <parsed_threads.pkl> <cache> --out results/17_roberta.pkl [--seeds 3]
    python -m src.models.pheme_deep_threads --report results/17_roberta.pkl
"""

import argparse
import copy
import html
import os
import pickle
import re
import time

import numpy as np

from src.data.mcfake_null_models import dp_null, features as tree_features
from src.models.pheme_deep_threads import (LABEL2IDX, MIN_TEST, SUBSETS, auc_bin, depth_of, f1m, gnn_specs, task_labels,
                                           tree_of)

ENCODERS = {'roberta': 'roberta-base', 'bertweet': 'vinai/bertweet-base'}
GRAPHS = ['emp', 'kenarsiz', 'dp', 'perm']
# priority order: if a run is interrupted, the most informative models are finished first
FROZEN_MODELS = ['kaynak', 'kenarsiz_bigcn', 'emp_bigcn', 'dp_bigcn', 'ozet', 'perm_bigcn',
                 'kenarsiz_sage', 'emp_sage', 'dp_sage', 'perm_sage']
FT_MODELS = ['ft_kaynak', 'ft_yanit']
MODELS = FROZEN_MODELS + FT_MODELS
PAIRS = [('emp_bigcn', 'kaynak'), ('emp_bigcn', 'kenarsiz_bigcn'), ('emp_bigcn', 'dp_bigcn'), ('emp_bigcn', 'perm_bigcn'),
         ('kenarsiz_bigcn', 'kaynak'), ('ozet', 'kaynak'), ('emp_sage', 'kenarsiz_sage'), ('emp_sage', 'dp_sage'),
         ('emp_sage', 'perm_sage'), ('ft_kaynak', 'kaynak'), ('ft_yanit', 'ft_kaynak'), ('emp_bigcn', 'ft_kaynak')]
GA_REFS = ['kaynak', 'emp_bigcn', 'emp_sage', 'ft_kaynak']
KEYS = {'rumour': (('f1', 'macro-F1'), ('auc', 'rumour AUC'), ('acc', 'accuracy')),
        '4sinif': (('f1', 'macro-F1'), ('auc', 'rumour AUC'))}
URL = re.compile(r'https?://\S+|www\.\S+')
MENTION = re.compile(r'@\w+')


def norm_text(tw):
    s = html.unescape(tw.get('full_text') or tw.get('text') or '')
    s = MENTION.sub('@USER', URL.sub('HTTPURL', s))
    return ' '.join(s.split())


# --- embed --------------------------------------------------------------------------------------------------

def encode(texts, name, device, max_len=128, bs=256):
    """Frozen encoder: last layer, masked mean -> float16 [len(texts) x d]."""
    import torch
    from transformers import AutoModel, AutoTokenizer, logging as hf_logging

    hf_logging.set_verbosity_error()  # loading reports such as 'pooler UNEXPECTED'
    tok = AutoTokenizer.from_pretrained(name, normalization=False) if 'bertweet' in name else AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    order = np.argsort([len(t) for t in texts], kind='stable')  # similar lengths in the same batch -> little padding
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(device)
            h = model(**enc).last_hidden_state.float()
            m = enc['attention_mask'][..., None].float()
            out[idx] = ((h * m).sum(1) / m.sum(1)).cpu().numpy().astype(np.float16)
            if (i // bs) % 50 == 0:
                print(f'  {i + len(idx)} / {len(texts)} tweets ({time.time() - t0:.0f} s)', flush=True)
    return out


def build_trees(threads, null_seed=0):
    """-> trees (parent, t, n), null trees, summaries, texts (in node order)."""
    rng = np.random.default_rng(null_seed)
    parents, dps, perms, ts, texts, S, Z, n_nodes, max_depth = [], [], [], [], [], [], [], [], []
    for th in threads:
        parent, t, _, _, tweets = tree_of(th, with_tweets=True)
        n = len(parent)
        parents.append(parent)
        ts.append(t)
        texts += [norm_text(tw) for tw in tweets]
        dps.append(dp_null(n, parent, t, rng)[0])
        perms.append(np.concatenate([[0], 1 + rng.permutation(n - 1)]) if n > 2 else np.arange(n))
        s, z, _ = tree_features(n, parent, t)
        S.append(s)
        Z.append(z)
        n_nodes.append(n)
        max_depth.append(int(depth_of(parent).max()))
    n_nodes, max_depth = np.array(n_nodes), np.array(max_depth)
    ptr = np.concatenate([[0], np.cumsum(n_nodes)])
    summ = np.nan_to_num(np.column_stack([np.array(S, dtype=np.float64), np.array(Z, dtype=np.float64)]))
    summ = ((summ - summ.mean(0)) / np.where(summ.std(0) > 0, summ.std(0), 1.0)).astype(np.float32)  # label-free, global
    return {'ptr': ptr, 'parent': np.concatenate(parents), 'parent_dp': np.concatenate(dps),
            'perm': np.concatenate(perms) + np.repeat(ptr[:-1], n_nodes), 'summ': summ, 'texts': texts,
            'n_nodes': n_nodes, 'subsets': {s: np.where((n_nodes >= a) & (max_depth >= b))[0] for s, (a, b) in SUBSETS.items()}}


def embed(args):
    import torch

    t0 = time.time()
    threads = load_threads(args.threads_pkl, args.smoke)
    name = args.hf_model or ENCODERS[args.encoder]
    C = build_trees(threads, args.null_seed)
    C.update(y4=np.array([LABEL2IDX[th['label']] for th in threads], dtype=np.int64),
             event=np.array([th['event'] for th in threads]), encoder=name, null_seed=args.null_seed, smoke=args.smoke)
    texts = C.pop('texts')
    empty = sum(1 for s in texts if not s)
    print(f'{len(threads)} threads, {len(texts)} tweets (empty text {empty}) | trees + null trees '
          f'({time.time() - t0:.0f} s) | encoder {name}', flush=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    C['E'] = encode(texts, name, device)
    os.makedirs(os.path.dirname(args.cache) or '.', exist_ok=True)
    with open(args.cache, 'wb') as f:
        pickle.dump(C, f, protocol=4)
    print(f'done: {(time.time() - t0) / 60:.1f} min | {args.cache} ({os.path.getsize(args.cache) / 2 ** 20:.0f} MB)')


def load_threads(path, smoke=0):
    with open(path, 'rb') as f:
        threads, _ = pickle.load(f)
    if smoke:
        threads = [threads[i] for i in np.sort(np.random.default_rng(0).choice(len(threads), smoke, replace=False))]
    return threads


# --- shared: result file and rows --------------------------------------------------------------------------

def open_results(out, C):
    config = {'encoder': C['encoder'], 'null_seed': C['null_seed'], 'smoke': C['smoke'], 'n': len(C['y4'])}
    if os.path.exists(out):
        with open(out, 'rb') as f:
            R = pickle.load(f)
        assert R['config'] == config, f"{out} was saved with different settings: {R['config']} != {config}"
        print(f"previous results: {len(R['done'])} runs")
    else:
        R = {'config': config, 'rows': [], 'done': set()}
    n = C['n_nodes']
    R.update(gnn_models=MODELS, gnn_pairs=PAIRS, gnn_keys=KEYS, ga_refs=GA_REFS, ga_subsets=('hepsi', 'derin'),
             describe=f"E13 {C['encoder']}: {len(n)} threads, {n.sum()} nodes | subsets "
                      + ', '.join(f'{s} {len(v)}' for s, v in C['subsets'].items()))

    def save():
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        with open(out + '.tmp', 'wb') as f:
            pickle.dump(R, f)
        os.replace(out + '.tmp', out)

    return R, save


def add_rows(R, C, task, P, grp, seed, model, prob, te):
    y, k, _ = task_labels(C, task)
    y4 = C['y4']
    score = prob[:, 1] if k == 2 else 1.0 - prob[:, 0]
    msg = []
    for sub, sidx in C['subsets'].items():
        m = np.intersect1d(te, sidx)
        if len(m) < MIN_TEST:
            continue
        pred = prob[m].argmax(1)
        row = {'stage': 'gnn', 'task': task, 'subset': sub, 'P': P, 'grp': grp, 'seed': seed, 'model': model,
               'f1': f1m(y[m], pred, k), 'auc': auc_bin((y4[m] != 0).astype(int), score[m]),
               'acc': float((pred == y[m]).mean()), 'n_te': len(m)}
        R['rows'].append(row)
        msg.append(f'{sub} F1 {row["f1"]:.3f} AUC {row["auc"]:.3f}')
    return msg


# --- frozen ---------------------------------------------------------------------------------------------------

def frozen_models(d, s_dim, k):
    import torch
    import torch.nn.functional as F
    from torch import nn

    def gcn_prop(h, src, dst, n):
        # PyG GCNConv (add_self_loops, normalize) - as in E12
        deg = torch.ones(n, device=h.device).index_add_(0, dst, torch.ones(len(dst), device=h.device))
        dis = deg.pow(-0.5)
        return (h * (dis * dis)[:, None]).index_add_(0, dst, h[src] * (dis[src] * dis[dst])[:, None])

    def pool(x, batch, g, how):
        if how == 'mean':
            s = torch.zeros(g, x.shape[1], device=x.device).index_add_(0, batch, x)
            return s / torch.bincount(batch, minlength=g).clamp(min=1)[:, None].float()
        idx = batch[:, None].expand_as(x)
        return torch.zeros(g, x.shape[1], device=x.device).scatter_reduce_(0, idx, x, 'amax', include_self=False)

    class MLP(nn.Module):
        """The PHEME MLPBaseline: input e_source (+ summary)."""

        def __init__(self, with_summ, hid=64, dropout=0.3):
            super().__init__()
            self.with_summ, self.dropout = with_summ, dropout
            self.l1, self.l2, self.lin = nn.Linear(d + (s_dim if with_summ else 0), hid), nn.Linear(hid, hid), nn.Linear(hid, k)

        def forward(self, B):
            x = torch.cat([B['X'][B['root']], B['summ']], 1) if self.with_summ else B['X'][B['root']]
            h = F.dropout(F.relu(self.l1(x)), self.dropout, self.training)
            return self.lin(F.dropout(F.relu(self.l2(h)), self.dropout, self.training))

    class SAGE(nn.Module):
        """PyG SAGEConv (mean): lin_l(mean neighbour) + lin_r(x)."""

        def __init__(self, din, hid):
            super().__init__()
            self.l, self.r = nn.Linear(din, hid), nn.Linear(din, hid, bias=False)

        def forward(self, x, src, dst):
            n = x.shape[0]
            agg = torch.zeros(n, x.shape[1], device=x.device).index_add_(0, dst, x[src])
            deg = torch.zeros(n, device=x.device).index_add_(0, dst, torch.ones(len(dst), device=x.device))
            return self.l(agg / deg.clamp(min=1)[:, None]) + self.r(x)

    class SageNet(nn.Module):
        """The PHEME ThreadGraphClassifier; a projection of e_source instead of news_x."""

        def __init__(self, hid=64, dropout=0.3):
            super().__init__()
            self.c1, self.c2, self.dropout = SAGE(d + 1, hid), SAGE(hid, hid), dropout
            self.src = nn.Linear(d, hid)
            self.hidden, self.lin = nn.Linear(3 * hid, hid), nn.Linear(hid, k)

        def forward(self, B):
            src = torch.cat([B['child'], B['parent']])
            dst = torch.cat([B['parent'], B['child']])
            x = torch.cat([B['X'], B['flag']], 1)
            x = F.dropout(F.relu(self.c1(x, src, dst)), self.dropout, self.training)
            x = F.dropout(F.relu(self.c2(x, src, dst)), self.dropout, self.training)
            g = torch.cat([pool(x, B['batch'], B['g'], 'mean'), pool(x, B['batch'], B['g'], 'max'),
                           F.relu(self.src(B['X'][B['root']]))], 1)
            return self.lin(F.dropout(F.relu(self.hidden(g)), self.dropout, self.training))

    class Branch(nn.Module):
        """Bi-GCN's TDrumorGCN / BUrumorGCN (as in E12; dense input)."""

        def __init__(self, hid=64, out=64):
            super().__init__()
            self.c1, self.c2 = nn.Linear(d, hid), nn.Linear(hid + d, out)

        def forward(self, B, src, dst):
            X, n, root = B['X'], B['n'], B['root'][B['batch']]
            h1 = gcn_prop(X @ self.c1.weight.t(), src, dst, n) + self.c1.bias
            z = torch.cat([F.dropout(F.relu(h1), training=self.training), F.dropout(X[root], training=self.training)], 1)
            h = F.relu(gcn_prop(z @ self.c2.weight.t(), src, dst, n) + self.c2.bias)
            return pool(torch.cat([h, h1[root]], 1), B['batch'], B['g'], 'mean')

    class BiGCN(nn.Module):
        def __init__(self, drop=0.2):
            super().__init__()
            self.TD, self.BU, self.drop = Branch(), Branch(), drop
            self.fc = nn.Linear((64 + 64) * 2, k)

        def forward(self, B):
            p, c = B['parent'], B['child']
            keep = lambda: (torch.rand(len(p), device=p.device) >= self.drop) if self.training else slice(None)
            m1, m2 = keep(), keep()
            return self.fc(torch.cat([self.TD(B, p[m1], c[m1]), self.BU(B, c[m2], p[m2])], 1))

    return {'kaynak': lambda: MLP(False), 'ozet': lambda: MLP(True), 'sage': SageNet, 'bigcn': BiGCN}


def full_batch(C, graph, device):
    """All threads as one disjoint-union graph; no edges between graphs."""
    import torch

    ptr, n = C['ptr'], C['n_nodes']
    N = ptr[-1]
    X = C['E'][C['perm']] if graph == 'perm' else C['E']
    child = np.setdiff1d(np.arange(N), ptr[:-1])
    if graph == 'kenarsiz':
        child = child[:0]
    par = (C['parent_dp'] if graph == 'dp' else C['parent'])[child] + np.repeat(ptr[:-1], n)[child]
    t = lambda a, dt=torch.long: torch.as_tensor(a, dtype=dt, device=device)
    flag = np.zeros((N, 1), dtype=np.float32)
    flag[ptr[:-1]] = 1.0
    return {'X': t(np.asarray(X, dtype=np.float32), torch.float), 'flag': t(flag, torch.float), 'child': t(child),
            'parent': t(par), 'batch': t(np.repeat(np.arange(len(n)), n)), 'root': t(ptr[:-1]), 'n': int(N), 'g': len(n),
            'summ': t(C['summ'], torch.float)}


def frozen(args):
    import torch
    import torch.nn.functional as F

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    with open(args.cache, 'rb') as f:
        C = pickle.load(f)
    R, save = open_results(args.out, C)
    print(R['describe'], flush=True)
    specs = list(gnn_specs(C, range(args.seeds)))
    models = [m for m in args.models if m in FROZEN_MODELS]
    print(f'E13 frozen: device {device} | {len(specs)} splits x {len(models)} models x {len(args.tasks)} tasks', flush=True)
    batches = {}
    for task in args.tasks:
        y, k, _ = task_labels(C, task)
        M = frozen_models(C['E'].shape[1], C['summ'].shape[1], k)
        y_t = torch.as_tensor(y, device=device)
        for model in models:
            graph = model.split('_')[0] if '_' in model else 'kenarsiz'
            if graph not in batches:
                batches[graph] = full_batch(C, graph, device)
            B = batches[graph]
            make = M[model] if model in M else M[model.split('_')[1]]
            for P, grp, seed, (tr, va, te) in specs:
                key = ('frozen', task, P, grp, seed, model)
                if key in R['done']:
                    continue
                t1 = time.time()
                # train_eval_once of the PHEME GNNs: weighted CE, Adam(0.002, wd 5e-4), full batch, best val macro-F1
                torch.manual_seed(seed)
                net = make().to(device)
                counts = np.maximum(np.bincount(y[tr], minlength=k), 1)
                w = torch.tensor(counts.sum() / (k * counts), dtype=torch.float, device=device)
                tr_t, va_t = torch.as_tensor(tr, device=device), torch.as_tensor(va, device=device)
                opt = torch.optim.Adam(net.parameters(), lr=0.002, weight_decay=5e-4)
                best, best_state = -1.0, None
                for _ in range(args.epochs):
                    net.train()
                    opt.zero_grad()
                    F.cross_entropy(net(B)[tr_t], y_t[tr_t], weight=w).backward()
                    opt.step()
                    net.eval()
                    with torch.no_grad():
                        v = f1m(y[va], net(B)[va_t].argmax(1).cpu().numpy(), k)
                    if v > best:
                        best, best_state = v, copy.deepcopy(net.state_dict())
                net.load_state_dict(best_state)
                net.eval()
                with torch.no_grad():
                    prob = torch.softmax(net(B), 1).cpu().numpy()
                msg = add_rows(R, C, task, P, grp, seed, model, prob, te)
                R['done'].add(key)
                save()
                print(f'  [{task:7s} {model:15s} {P}/{grp:17s} s{seed}] ' + ' | '.join(msg)
                      + f' ({time.time() - t1:.0f} s) | total {(time.time() - t0) / 60:.0f} min', flush=True)
    save()
    print(f'done: {(time.time() - t0) / 60:.1f} min | {args.out}')


# --- ft -------------------------------------------------------------------------------------------------------

def ft_texts(threads, sep, with_replies):
    out = []
    for th in threads:
        parent, t, _, _, tweets = tree_of(th, with_tweets=True)
        s = norm_text(tweets[0])
        if with_replies and len(tweets) > 1:
            s += f' {sep} ' + f' {sep} '.join(norm_text(tweets[i]) for i in 1 + np.argsort(t[1:], kind='stable'))
        out.append(s)
    return out


def ft(args):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from transformers import logging as hf_logging

    hf_logging.set_verbosity_error()  # loading reports and progress bar repeated in every run
    hf_logging.disable_progress_bar()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    with open(args.cache, 'rb') as f:
        C = pickle.load(f)
    threads = load_threads(args.threads_pkl, C['smoke'])
    assert len(threads) == len(C['y4']) and all(LABEL2IDX[th['label']] == c for th, c in zip(threads, C['y4'])), \
        'parsed_threads.pkl does not match the cache'
    name = C['encoder']
    tok = AutoTokenizer.from_pretrained(name, normalization=False) if 'bertweet' in name else AutoTokenizer.from_pretrained(name)
    cap = 128 if 'bertweet' in name else 256  # BERTweet: 130 positions
    R, save = open_results(args.out, C)
    specs = list(gnn_specs(C, range(args.seeds)))
    models = [m for m in args.models if m in FT_MODELS]
    print(f'E13 ft: device {device} | {name} | {len(specs)} splits x {len(models)} models x {len(args.tasks)} tasks', flush=True)
    enc = {}
    for model in models:
        texts = ft_texts(threads, tok.sep_token, model == 'ft_yanit')
        L = 128 if model == 'ft_kaynak' else cap
        e = tok(texts, truncation=True, max_length=L)
        enc[model] = e['input_ids']
        lens = np.array([len(x) for x in e['input_ids']])
        print(f'  {model}: max_len {L}, median tokens {np.median(lens):.0f}, truncated {(lens >= L).mean():.1%}', flush=True)

    def batches(ids, idx, bs, shuffle_rng=None):
        idx = shuffle_rng.permutation(idx) if shuffle_rng is not None else idx
        for i in range(0, len(idx), bs):
            b = tok.pad({'input_ids': [ids[j] for j in idx[i:i + bs]]}, return_tensors='pt')
            yield idx[i:i + bs], {k: v.to(device) for k, v in b.items()}

    def predict(net, ids, idx):
        net.eval()
        out = []
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            for _, b in batches(ids, idx, 128):
                out.append(torch.softmax(net(**b).logits.float(), 1).cpu().numpy())
        return np.concatenate(out)

    for task in args.tasks:
        y, k, _ = task_labels(C, task)
        for model in models:
            for P, grp, seed, (tr, va, te) in specs:
                key = ('ft', task, P, grp, seed, model)
                if key in R['done']:
                    continue
                t1 = time.time()
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                net = AutoModelForSequenceClassification.from_pretrained(name, num_labels=k).to(device)
                counts = np.maximum(np.bincount(y[tr], minlength=k), 1)
                w = torch.tensor(counts.sum() / (k * counts), dtype=torch.float, device=device)
                opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
                steps = args.ft_epochs * ((len(tr) + args.batch - 1) // args.batch)
                sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
                best, best_state, best_ep = -1.0, None, 0
                for ep in range(args.ft_epochs):
                    net.train()
                    for idx, b in batches(enc[model], tr, args.batch, rng):
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                            logits = net(**b).logits.float()
                        loss = F.cross_entropy(logits, torch.as_tensor(y[idx], device=device), weight=w)
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                        sch.step()
                    v = f1m(y[va], predict(net, enc[model], va).argmax(1), k)
                    if v > best:
                        best, best_ep = v, ep + 1
                        best_state = {n: p.detach().cpu().clone() for n, p in net.state_dict().items()}
                net.load_state_dict(best_state)
                prob = np.zeros((len(y), k))
                prob[te] = predict(net, enc[model], te)
                msg = add_rows(R, C, task, P, grp, seed, model, prob, te)
                R['done'].add(key)
                save()
                del net, opt
                print(f'  [{task:7s} {model:10s} {P}/{grp:17s} s{seed}] ' + ' | '.join(msg)
                      + f' (ep {best_ep}, {time.time() - t1:.0f} s) | total {(time.time() - t0) / 60:.0f} min', flush=True)
    save()
    print(f'done: {(time.time() - t0) / 60:.1f} min | {args.out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('embed', help='tweet -> frozen representation + trees (GPU)')
    e.add_argument('threads_pkl')
    e.add_argument('--cache', required=True)
    e.add_argument('--encoder', default='roberta', choices=list(ENCODERS))
    e.add_argument('--hf-model', help='overrides the encoder name (local smoke test: small model)')
    e.add_argument('--null-seed', type=int, default=0)
    e.add_argument('--smoke', type=int, default=0, help='quick test: N random threads')
    for cmd, models, seeds in (('frozen', FROZEN_MODELS, 5), ('ft', FT_MODELS, 3)):
        p = sub.add_parser(cmd)
        if cmd == 'ft':
            p.add_argument('threads_pkl')
        p.add_argument('cache')
        p.add_argument('--out', required=True)
        p.add_argument('--seeds', type=int, default=seeds)
        p.add_argument('--models', nargs='+', default=models, choices=models)
        p.add_argument('--tasks', nargs='+', default=['rumour', '4sinif'], choices=['rumour', '4sinif'])
        p.add_argument('--epochs', type=int, default=200)
        p.add_argument('--ft-epochs', type=int, default=4)
        p.add_argument('--lr', type=float, default=2e-5)
        p.add_argument('--batch', type=int, default=32)
    args = ap.parse_args()
    {'embed': embed, 'frozen': frozen, 'ft': ft}[args.cmd](args)


if __name__ == '__main__':
    main()

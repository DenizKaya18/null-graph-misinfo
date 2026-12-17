"""E14: how much of the gap between Bi-GCN's published scores (Twitter15 0.886 / Twitter16 0.880 / Weibo 0.961) and
our E12 scores (0.786 / 0.789 / 0.924) comes from the model-selection protocol? (For reference: Mu et al., 2024 obtain
0.838 / 0.854 with the official code.)

Original code (Bian et al., 2020; github.com/TianBian95/BiGCN master, tools/earlystopping.py and
earlystopping2class.py, checked against the source on 2026-12-01): 5-fold CV without a separate validation set; in
every epoch the mean loss on the TEST fold is computed, score = -loss; the best is updated as long as the score does not
drop (also on ties), training stops after 10 epochs without improvement, and the reported acc / F1 are those of the
epoch with the lowest test loss. (Version 1 of this script assumed score = (acc + per-class F1s) / (1 + k) - WRONG;
that rule is kept as 'orig' for comparison, the original rule is 'loss'.)
As in the original, the loss is the mean of batch means (test batches are fixed slices of 128, not shuffled).
E12 instead holds out 15% of the training data for validation and stops on (acc + macro-F1) / 2 on validation.

The same Bi-GCN (E12's build_models, same cache, same splits) is trained in two regimes; validation and test acc /
macro-F1 are recorded in every epoch and the selection rules are applied to the same curves in the report (same run ->
paired comparison, GPU nondeterminism does not affect the difference):
  tr   training set = E12's training set (validation held out)
  tv   training set = training + validation (original: the whole fold)
Training continues until every rule of the regime has exhausted its patience (at most --epochs). Rules:
  E12          tr, validation, (acc + F1) / 2, strict improvement -> the E12 setup
  tr/val-orig  tr, validation, original score (update on ties)    -> effect of the score formula
  tr/test-orig tr, test, original score                            -> effect of selecting on test (same amount of data)
  tv/test-orig tv, test, (acc + k F1) / (1 + k)                    -> selection on test with an acc/F1 score (v1's 'original')
  tv/test-E12  tv, test, (acc + F1) / 2
  tr/test-loss tr, test, -loss (update on ties)                    -> selection on test loss (same amount of data)
  tv/test-loss tv, test, -loss (update on ties)                    -> ORIGINAL PROTOCOL (Bian et al., 2020, from the source)
The difference 'tv/test-loss - E12' = the total protocol effect; 'tr/test-loss - E12' = its part due to selecting on test.
Also: 'tv/son' = the last epoch of the curve ("son" = last; when patience ran out, not a run without early stopping).

Usage (Colab; the caches are E12's):
    python -m src.models.bigcn_orig_es train /content/e12/t15.pkl --out results/18_t15.pkl [--seeds 3]
        [--protocols random loeo] [--epochs 200] [--smoke N]
    python -m src.models.bigcn_orig_es --report results/18_t15.pkl
"""

import argparse
import os
import pickle
import statistics as S
import time

import numpy as np

from src.models.bigcn_event_split import Graphs, build_models, load_cache, specs
from src.models.pheme_deep_threads import f1m

RULES = [('E12', 'tr', 'va', 'e12'), ('tr/val-orig', 'tr', 'va', 'orig'), ('tr/test-orig', 'tr', 'te', 'orig'),
         ('tv/test-orig', 'tv', 'te', 'orig'), ('tv/test-E12', 'tv', 'te', 'e12'),
         ('tr/test-loss', 'tr', 'te', 'loss'), ('tv/test-loss', 'tv', 'te', 'loss')]
VERSION = 2  # v2: the loss is also recorded in every epoch (v1 pickles have no 'loss' rules)
REGIMES = ['tr', 'tv']


def score(acc, f1, k, kind):
    # 'orig' (v1 assumption): (acc + F1_1 + ... + F1_k) / (1 + k), the mean of the class F1s = macro-F1
    return (np.asarray(acc) + np.asarray(f1)) / 2 if kind == 'e12' else (np.asarray(acc) + k * np.asarray(f1)) / (1 + k)


def curve(tj, s, k, kind):
    """Selection curve of a rule (larger = better); 'loss' = -loss (original EarlyStopping). None if the curve is missing."""
    if kind == 'loss':
        return -np.asarray(tj[f'{s}_loss']) if f'{s}_loss' in tj else None
    return score(tj[f'{s}_acc'], tj[f'{s}_f1'], k, kind)


def select(s, patience, kind):
    """Replay EarlyStopping on a curve -> (index of the best epoch, whether it stopped)."""
    best, bi, wait = -np.inf, 0, 0
    for i, v in enumerate(s):
        if v > best or (kind in ('orig', 'loss') and v == best):  # original: update unless 'score < best'
            best, bi, wait = v, i, 0
        else:
            wait += 1
            if wait >= patience:
                return bi, True
    return bi, False


def run_split(G, C, tr, va, te, regime, seed, args, device, M):
    import torch
    import torch.nn.functional as F

    k = C['k']
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = M['bigcn']().to(device)
    bu = list(model.BU.parameters())
    opt = torch.optim.Adam([{'params': [p for p in model.parameters() if all(p is not q for q in bu)]},
                            {'params': bu, 'lr': 5e-4 / 5}], lr=5e-4, weight_decay=1e-4)
    fit = tr if regime == 'tr' else np.sort(np.concatenate([tr, va]))
    bs = args.batch
    chunks = lambda idx: [idx[i:i + bs] for i in range(0, len(idx), bs)]
    evals = {'te': (te, [G.batch(c, device, True) for c in chunks(te)])}
    if regime == 'tr':
        evals['va'] = (va, [G.batch(c, device, True) for c in chunks(va)])
    traj = {f'{s}_{m}': [] for s in evals for m in ('acc', 'f1', 'loss')}
    rules = [(s, kind) for _, r, s, kind in RULES if r == regime]
    for _ in range(args.epochs):
        model.train()
        for c in chunks(rng.permutation(fit)):
            B = G.batch(np.sort(c), device, True)
            opt.zero_grad()
            F.cross_entropy(model(B), B['y']).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            for s, (idx, batches) in evals.items():
                outs = [model(B) for B in batches]
                traj[f'{s}_loss'].append(float(np.mean([F.cross_entropy(o, B['y']).item() for o, B in zip(outs, batches)])))
                pred = torch.cat(outs).argmax(1).cpu().numpy()
                traj[f'{s}_acc'].append(float((pred == C['y'][idx]).mean()))
                traj[f'{s}_f1'].append(f1m(C['y'][idx], pred, k))
        if all(select(curve(traj, s, k, kind), args.patience, kind)[1] for s, kind in rules):
            break
    return traj


def train(args):
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    C = load_cache(args.cache, args.smoke)
    print(C['describe'])
    config = {'dataset': C['dataset'], 'epochs': args.epochs, 'patience': args.patience, 'batch': args.batch,
              'null_seed': 0, 'smoke': args.smoke, 'n': len(C['y']), 'version': VERSION}
    if os.path.exists(args.out):
        with open(args.out, 'rb') as f:
            R = pickle.load(f)
        assert R['config'] == config, f"{args.out} was saved with different settings: {R['config']} != {config}"
        print(f"previous results: {len(R['done'])} runs")
    else:
        R = {'config': config, 'rows': [], 'done': set(), 'k': C['k']}

    def save():
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        with open(args.out + '.tmp', 'wb') as f:
            pickle.dump(R, f)
        os.replace(args.out + '.tmp', args.out)

    M = build_models(C['X'].shape[1], C['meta'].shape[1], C['k'])
    G = Graphs(C, 'emp')
    Sp = list(specs(C, ['hepsi'], args.protocols, range(args.seeds)))
    print(f'E14: device {device} | {len(Sp)} splits x {len(REGIMES)} regimes', flush=True)
    for P in args.protocols:  # random first (comparison with the literature)
        for regime in REGIMES:
            for _, P2, grp, seed, (tr, va, te) in Sp:
                key = (P2, grp, seed, regime)
                if P2 != P or key in R['done']:
                    continue
                t1 = time.time()
                traj = run_split(G, C, tr, va, te, regime, seed, args, device, M)
                R['rows'].append({'P': P, 'grp': grp, 'seed': seed, 'regime': regime, 'traj': traj, 'n_te': len(te)})
                R['done'].add(key)
                save()
                msg = []
                for name, r, s, kind in RULES:
                    if r == regime:
                        i = select(curve(traj, s, C['k'], kind), args.patience, kind)[0]
                        msg.append(f'{name} {traj["te_acc"][i]:.3f}@{i + 1}')
                print(f'  [{regime} {P}/{grp:8s} s{seed}] test acc: ' + ' | '.join(msg)
                      + f' ({len(traj["te_acc"])} ep, {time.time() - t1:.0f} s) | total {(time.time() - t0) / 60:.0f} min', flush=True)
    save()
    print(f'done: {(time.time() - t0) / 60:.1f} min | {args.out}')
    report(R, args.B)


# --- report -------------------------------------------------------------------------------------------------

def outcomes(R):
    """-> {(rule, P, grp, seed): {'acc', 'f1', 'ep'}}; 'tv/son' = the last epoch of the curve."""
    k, pat = R['k'], R['config']['patience']
    out = {}
    for r in R['rows']:
        tj = r['traj']
        for name, regime, s, kind in RULES:
            c = curve(tj, s, k, kind) if regime == r['regime'] else None
            if c is not None:
                i = select(c, pat, kind)[0]
                out[(name, r['P'], r['grp'], r['seed'])] = {'acc': tj['te_acc'][i], 'f1': tj['te_f1'][i], 'ep': i + 1}
        if r['regime'] == 'tv':
            out[('tv/son', r['P'], r['grp'], r['seed'])] = {'acc': tj['te_acc'][-1], 'f1': tj['te_f1'][-1], 'ep': len(tj['te_acc'])}
    return out


def report(R, B=10000):
    from src.utils import cluster_bootstrap as cb

    O = outcomes(R)
    names = [n for n, *_ in RULES] + ['tv/son']
    print(f"\n# E14 {R['config']['dataset']} (n {R['config']['n']}, patience {R['config']['patience']}, "
          f"at most {R['config']['epochs']} epochs; mean over seeds, LOEO = mean over folds)")
    for P in ('random', 'loeo'):
        if not any(key[1] == P for key in O):
            continue

        def per_seed(name, m):
            acc = {}
            for (n, p, g, s), v in O.items():
                if n == name and p == P:
                    acc.setdefault(s, []).append(v[m])
            return {s: S.fmean(v) for s, v in acc.items()}

        print(f'\n## {P}')
        print(f'{"rule":16s}{"acc":>8s}{"F1":>8s}{"epoch":>8s}{"acc - E12":>12s}{"F1 - E12":>12s}   (* = |mean| > 2 x seed std)')
        base = {m: per_seed('E12', m) for m in ('acc', 'f1')}
        for name in names:
            v = {m: per_seed(name, m) for m in ('acc', 'f1', 'ep')}
            if not v['acc']:
                continue
            line = f'{name:16s}' + ''.join(f'{S.fmean(v[m].values()):>8.3f}' for m in ('acc', 'f1')) + f'{S.fmean(v["ep"].values()):>8.1f}'
            for m in ('acc', 'f1'):
                d = [v[m][s] - base[m][s] for s in v[m] if s in base[m]]
                if name == 'E12' or not d:
                    line += f'{"":>12s}'
                    continue
                mu, sd = S.fmean(d), (S.stdev(d) if len(d) > 1 else 0.0)
                line += f'{mu:>+11.3f}{"*" if len(d) > 1 and abs(mu) > 2 * sd else " "}'
            print(line)
        if P == 'loeo':
            for m in ('acc', 'f1'):
                data = {}
                for (n, p, g, s), v in O.items():
                    if p == P:
                        data.setdefault(n, {}).setdefault(g, {})[s] = v[m]
                data = {n: {g: np.array([d[s] for s in sorted(d)]) for g, d in u.items()} for n, u in data.items()}
                units = sorted({g for u in data.values() for g in u})
                cb.table(data, units, names, ['E12'], f'E14 {P} {m} - fold CI', B=B)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--report', metavar='PKL')
    ap.add_argument('--B', type=int, default=10000)
    sub = ap.add_subparsers(dest='cmd')
    t = sub.add_parser('train', help='E12 cache -> training (GPU)')
    t.add_argument('cache')
    t.add_argument('--out', required=True)
    t.add_argument('--seeds', type=int, default=3)
    t.add_argument('--protocols', nargs='+', default=['random', 'loeo'], choices=['random', 'loeo'])
    t.add_argument('--epochs', type=int, default=200)
    t.add_argument('--patience', type=int, default=10)
    t.add_argument('--batch', type=int, default=128)
    t.add_argument('--smoke', type=int, default=0, help='quick test: N random events')
    t.add_argument('--B', type=int, default=10000)
    args = ap.parse_args()
    if args.report:
        with open(args.report, 'rb') as f:
            report(pickle.load(f), args.B)
    elif args.cmd == 'train':
        train(args)
    else:
        ap.error('train or --report')


if __name__ == '__main__':
    main()

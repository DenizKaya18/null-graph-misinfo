# Null-graph controls for propagation-based misinformation detection

Code and data splits for a study of whether graph models for rumour and fake-news detection use the wiring of propagation trees, or only dataset shortcuts and tree summary statistics (paper in preparation).

The study audits evaluation protocols on five datasets (MC-Fake, PHEME, Twitter15, Twitter16, Weibo) with shortcut probes (posting time, source account, event identity, text similarity). It then trains the same models on empirical propagation trees and on null trees: degree-preserving (DP-Null), time-shuffled (TS-Null), permuted and edgeless. Models: hand-crafted tree features with gradient boosting (HGB), GraphSAGE and Bi-GCN, with metadata, term-frequency and frozen RoBERTa / BERTweet node features.

## Repository layout

| Path | Contents |
|---|---|
| `src/data/` | Data preparation, shortcut probes, null graphs and HGB experiments (CPU) |
| `src/models/` | GNN experiments: GraphSAGE on MC-Fake and PHEME, language-model features on PHEME, Bi-GCN (GPU) |
| `src/utils/` | Statistics (cluster bootstrap, TOST equivalence, null-seed comparison), absolute-value table, split export |
| `src/figures/` | Paper figures |
| `notebooks/` | Colab notebooks that ran the experiments (00 setup; 12–20 paper experiments), with their outputs |
| `splits/` | Train / validation / test assignment of every experiment, by original item ID ([`splits/README.md`](splits/README.md)) |

Every script's docstring describes the experiment and gives its exact command line. Docstrings, comments and notebook text are in Turkish; references in them to `notes/…` point to internal working notes that are not part of this repository. Code identifiers, command lines and result tables are in English or self-explanatory.

## Setup

```bash
pip install -r requirements.txt   # install torch first (see the comment in requirements.txt)
```

GPU experiments ran on Google Colab (A100). There, run `notebooks/00_setup.ipynb` first: it clones this repository to `/content/fake-news-graph-thesis` (the path the other notebooks expect), mounts Google Drive and installs the packages Colab lacks. CPU experiments run locally or on Colab. `requirements.txt` lists the tested versions.

## Data

The datasets are not redistributed. Obtain them from their sources and place them as follows:

| Dataset | Source | Expected location |
|---|---|---|
| MC-Fake | MC-Fake dataset CSV (Min et al., 2022) | converted with `python -m src.data.mcfake_graphs <MC_Fake_dataset.csv> data/processed/mcfake` |
| PHEME | PHEME-9 annotated threads, `all-rnr-annotated-threads.zip` (Kochkina et al., 2018) | parsed with `python -m src.data.pheme_parse <all-rnr-annotated-threads> --out data/parsed_threads.pkl` (on Colab: `<Drive>/data/parsed_threads.pkl`) |
| Twitter15 / Twitter16 | `rumdetect2017.zip` (Ma et al., 2017) | `data/raw/twitter1516/rumor_detection_acl2017/` |
| Twitter15 / 16 event IDs | Bi-GCN repository, `data/Twitter1x/Twitter1x_label_All.txt` | `data/raw/twitter1516/` |
| Weibo | `rumdect.zip` (Ma et al., 2016) | `data/raw/weibo/rumdect.zip` |
| Bi-GCN tree files | Bi-GCN repository (Bian et al., 2020): `data.TD_RvNN.vol_5000.txt`, `weibotree.txt` | `data/raw/bigcn/{Twitter15,Twitter16,Weibo}/` |

Bi-GCN inputs are cached with `python -m src.models.bigcn_event_split prep --dataset <twitter15|twitter16|weibo> --out data/processed/e12/<name>.pkl`.

## Experiments and paper results

Experiment IDs (E1–E14) appear in script docstrings and notebooks. Section, table and figure numbers refer to the paper.

| Paper | Experiment | Script | Run in |
|---|---|---|---|
| §4.1 MC-Fake shortcuts | E1 metadata probe; E2 near duplicates; E4 user overlap; E5 chronological splits; E6 label shift | `src/data/mcfake_meta_probe.py`, `mcfake_near_dup.py`, `mcfake_user_overlap.py`, `mcfake_chrono.py`, `mcfake_prior_shift.py` | `notebooks/12`, local CPU |
| §4.1, Table 3 (Twitter15/16) | E10 probes and HGB on raw trees, event-disjoint folds | `src/data/twitter1516_probe.py` | local CPU |
| §4.1, Table 3 (Weibo) | E11 probes and HGB, claim-disjoint and time-matched | `src/data/weibo_probe.py` | local CPU |
| Table 3, Table 4 (Bi-GCN) | E12 Bi-GCN: random vs. held-out, empirical vs. null graphs | `src/models/bigcn_event_split.py` | `notebooks/15`, GPU |
| §4.1 model selection | E14 Bi-GCN's original early-stopping protocol | `src/models/bigcn_orig_es.py` | `notebooks/18`, `notebooks/20`, GPU |
| Table 4 (MC-Fake HGB) | E7 tree features with DP-Null / TS-Null | `src/data/mcfake_null_models.py` | `notebooks/12`, local CPU |
| Table 4 (MC-Fake GNN) | E8 GraphSAGE trained on null graphs | `src/models/mcfake_rewired_gnn.py` | `notebooks/13`, GPU |
| Table 4 (PHEME HGB, GNN) | E9 PHEME, all and deep threads | `src/models/pheme_deep_threads.py` | `notebooks/14`, CPU + GPU |
| Table 4 (PHEME language models) | E13 frozen RoBERTa / BERTweet node features | `src/models/pheme_text_baseline.py` | `notebooks/17`, GPU |
| §4.2, Figure 3, Table A3 | Equivalence tests (TOST) | `src/utils/tost.py` | `notebooks/19`, CPU |
| Table 4 (null-seed averages) | Repetitions with null seeds 0–2 | `src/utils/null_seed_compare.py` | `notebooks/16` |
| Event-level intervals | Cluster bootstrap over held-out groups | `src/utils/cluster_bootstrap.py` | (imported) |
| Table A1 | Null-graph validation | `src/data/null_validation.py` | local CPU; PHEME in `notebooks/20` |
| Table A4 | Absolute values of all arms | `src/utils/abs_table.py` | local CPU; GNN rows in `notebooks/20` |
| Background (MC-Fake) | Tree structure statistics | `src/data/graph_structure_stats.py` | local CPU |
| Figures 1–3 | Null-graph schematic, shortcuts, equivalence | `src/figures/null_schematic.py`, `shortcuts.py`, `equivalence.py` | local CPU |
| `splits/` | Split export | `src/utils/export_splits.py` | local CPU; PHEME on Colab |

Results are written as row-level pickles (one row per split, seed, model and metric), and each experiment script prints its report tables at the end of a run. Reports can be printed again from the pickle: E9–E13 with `python -m src.models.pheme_deep_threads --report <pkl>`, E8 with `python -m src.models.mcfake_rewired_gnn --report <pkl>`, E14 with `python -m src.models.bigcn_orig_es --report <pkl>`.

In the notebooks of this public copy, a repeated `torch_geometric` UserWarning (about 290,000 lines in notebook 13 and 320,000 in notebook 14) was removed from the training logs; all other output, including every per-run result line, is unchanged.

## Reproducibility notes

- Splits, null graphs and all sampling use `numpy.random.default_rng` with fixed seeds: split seeds 0–4 (Bi-GCN: 0–2) and null seeds 0–2. `splits/manifest.json` has checksums for every split.
- Neural models select epochs on a validation split. On held-out Bi-GCN folds the validation set consists of whole events or claim clusters; on PHEME and MC-Fake it is a random part of the training data (see `splits/README.md`).
- GPU training is not bit-for-bit deterministic; real and null arms of a comparison are trained in the same run with the same splits and seeds.
- Our Bi-GCN implementation does not reach the published accuracies (see the paper's limitations section).

## License

Code: MIT License ([`LICENSE`](LICENSE)). Data splits in `splits/`: Creative Commons Attribution 4.0 International ([`splits/LICENSE`](splits/LICENSE)). The splits list item IDs, labels and group assignments only; the underlying datasets remain under their original terms.

## Citation

A citation will be added when the paper is published.

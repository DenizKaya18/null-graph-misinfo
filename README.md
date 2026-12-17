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
| `paper/figures/shortcuts_data.csv` | Values plotted in the shortcut figure, with the experiment each value comes from |
| `notebooks/` | Colab notebooks that ran the experiments (00 setup; 12–20 paper experiments), with their outputs |
| `splits/` | Train / validation / test assignment of every experiment, by original item ID ([`splits/README.md`](splits/README.md)) |

Every script's docstring describes the experiment and gives its exact command line. Notebook outputs are the original run logs and are left as they were printed, so some of them contain Turkish labels; the current scripts print the same tables with English labels.

### Glossary of data keys

A few model, subset and feature names are Turkish abbreviations. They are kept as they are because they are stored in the result pickles and in the column names of `splits/`:

| Key | Meaning |
|---|---|
| `hepsi`, `orta`, `derin` | all threads; medium (n ≥ 10 nodes, max. depth ≥ 2); deep (n ≥ 20, max. depth ≥ 3) |
| `z_esl`, `z_der` | time-matched subset (equal numbers of both classes in every calendar month); time-matched and deep |
| `ze_hv`, `zd_hv` | Bi-GCN on Weibo: training and test within the time-matched pool (all / deep) |
| `4sinif` | four-class task (non-rumour, true, false, unverified) |
| `kenarsiz` | edgeless graph variant |
| `statik S+Z` | static structure + time-multiset features (no structure × time features) |
| `kaynak`, `ozet`, `ft_kaynak`, `ft_yanit` | E13 arms: source post; source + tree summary; fine-tuned on the source; fine-tuned on source + replies |
| `zaman_mutlak` | absolute posting time (Snowflake time of the first post) |
| `etkilesim`, `graf_meta`, `goreli_hepsi`, `hepsi+zaman` | E1 feature sets: interactions; graph metadata; all relative features; all + absolute time |
| `kaynak_hesap_cogunlugu`, `olay_cogunlugu`, `metin_kNN`, `kullanici` | shortcut probes: source-account majority; event majority; text kNN; user neighbourhood |
| `baslik_ayni`, `etiket_uyum`, `kapsama_*`, `gorulen`, `gorulen_pay` | E2 / E4 overlap measures: same title in training; label agreement of near duplicates; coverage by training users; share seen in training |
| `ham`, `dengeli`, `kehanet` | E6 decision rules: raw threshold; prior-balanced threshold; oracle (true test prior) |
| `<null>@ort` | mean over null seeds |
| `katman0`–`katman4` | fold names of the held-out folds |
| `tv/son` | E14: last epoch of the training curve |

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

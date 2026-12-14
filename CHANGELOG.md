# Changelog

Format mengikuti [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.0] - 2026-12-14

### Added

- `2026-12-14 23:35 WIB` — Presentation slides `docs/Slide-DL-RA-Overwhelmed` (PowerPoint and PDF): 13 slides for a 10-minute talk, plus 2 hidden backup slides and Q&A speaker notes in the PowerPoint file (8ff2ed6, @Escavora)
- `2026-12-14 23:35 WIB` — Section 4 of `PAPER_TO_CODE.md`: limitations inherited from the authors' code, their effect, and how they were handled (de89710, @Escavora)
- `2026-12-13 17:57 WIB` — E2 sections in the report (`docs/laporan/`): augmentation and TTA method, results against the baseline with the results table row, and a 3-seed validation loss and accuracy figure for E2b (18abaa7, @Escavora)
- `2026-12-13 17:24 WIB` — Report results in `docs/laporan/`: baseline reproduction (94,55% accuracy, 95,66% F1, 103,9%/102,6% of paper), 3-seed stability, and E3 SE-block + freeze-92 analysis, with figures `baseline_kurva_latih`, `baseline_confusion_matrix`, `e3_kurva_3seed`; results table filled for paper, baseline, E3, and freeze-92; new limitations section stubbed (7f36216, @Elfanovianaa)
- `2026-12-13 17:24 WIB` — E3 README figures: 3-seed validation curves, freeze-92 training curve, and a side-by-side confusion matrix table comparing the ensemble and freeze-92 variant (59f3ccb, @Elfanovianaa)
- `2026-12-13 13:45 WIB` — Report sections written in `docs/laporan/`: introduction, dataset, data split and preprocessing, baseline model with filled configuration table, E3 design, and evaluation protocol (seed 42 as the reported result, AUC as a supplementary metric); verified references from 2021 onward added (WHO 2022, Çallı et al. 2021) and an AUC column added to the results table (169c1d6, @Elfanovianaa)
- `2026-12-12 14:51 WIB` — E2 data flow diagram (training augmentation, an example of each transform, 3-seed evaluation) in `eksperimen/E2/diagram/` with its draw.io source, shown in the E2 README (eb504f2, @Escavora)
- `2026-12-12 14:13 WIB` — IEEE conference report template in `docs/laporan/` (LaTeX source, bibliography, compiled PDF) adapted for this group: title, five authors with one ITERA affiliation, sections for data, baseline, experiments E1–E5, best experiment, and discussion; content not filled yet (ee6a1ff, @Elfanovianaa)
- `2026-12-12 13:46 WIB` — E3 architecture diagram (MobileNetV2 + SE block, 3-seed evaluation and ensemble) in `eksperimen/E3/diagram/`, shown in the E3 README (955668a, @Elfanovianaa)
- `2026-12-12 13:46 WIB` — E3 variant with the SE block and 92 frozen layers (seed 42, 1 run): notebook `E3_tambahan.ipynb` and results in `eksperimen/E3/hasil/E3_tambahan/`; reaches 93.75% accuracy and 95.13% F1, on par with the main E3 run (58971bd, @Elfanovianaa)
- `2026-12-12 00:53 WIB` — E2 figure comparing validation loss and accuracy of the baseline and E2b over three seeds, marking the weights kept by early stopping (0fea126, @Escavora)
- `2026-12-12 00:41 WIB` — E2 results for both augmentation strengths (seed 42) and for E2b and the baseline with seeds 43 and 44, including metrics, training curves, and TTA diagnosis (8deb1d5, @Escavora)
- `2026-12-12 00:41 WIB` — E2 notebook with stronger augmentation (rotation, shift, brightness) in two strengths, a seed option for 3-seed evaluation, augmentation previews, and test-time augmentation with a per-transform diagnosis (b709bf8, @Escavora)
- `2026-12-11 22:06 WIB` — E3 experiment: Squeeze-and-Excitation (SE) block between MobileNetV2 and the head, trained with 3 seeds (42, 43, 44) plus a probability-averaging ensemble; ensemble reaches 94.71% accuracy and 95.84% F1 on the test set. Notebook, README write-up, and results (metrics JSON, per-seed history, predictions, classification report, curves, confusion matrix) in `eksperimen/E3/` (a01e27d, @Elfanovianaa)
- `2026-12-11 11:18 WIB` — One folder per member under `eksperimen/E1`–`E5`, each with a ready-to-run copy of the baseline notebook and a template for the experiment design and results (3a3a6e0, @Escavora)
- `2026-12-11 10:58 WIB` — Baseline MobileNetV2 run results: metrics, training history, training curves, ROC, and confusion matrix (d008d31, @Elfanovianaa)
- `2026-12-11 10:46 WIB` — Self-contained Colab notebook for the MobileNetV2 baseline, the first notebook that runs end to end without the `src/` pipeline (7b535e7, @Elfanovianaa)
- `2026-12-08 01:46 WIB` — Run notebooks for the baselines, each experiment, and XAI, with automatic code update and dataset setup on Colab or Kaggle (f616cda, @Escavora)
- `2026-12-14 11:29 WIB` — E5 experimental results added in `eksperimen/E5/hasil/`, including training curves, confusion matrix, and supporting result files (21b7a59, @juliani23)
- `2026-12-14 18:57 WIB` — E5 training curve figure for three-seed evaluation added to `docs/laporan/gambar/` for inclusion in the project report (cffec0c, @juliani23)

### Changed

- `2026-12-12 13:46 WIB` — E3 README updated for the new results layout, the architecture diagram, and the freeze-92 results; repeat-run figures corrected (93.43%, range 88.3–94.6%), the label-smoothing row removed, and the Hu et al. citation changed to the CVPR 2018 paper (58971bd, @Elfanovianaa)
- `2026-12-12 13:46 WIB` — E3 notebook text: decimal separators and citation notes fixed, stale references to `E3_se_block.ipynb` removed (58971bd, @Elfanovianaa)
- `2026-12-12 13:46 WIB` — E3 3-seed results moved from `eksperimen/E3/hasil/` to `eksperimen/E3/hasil/E3/` (906ab0d, @Elfanovianaa)
- `2026-12-11 11:18 WIB` — Baseline notebook and its results now live together in `baseline/` (results in `baseline/hasil/`) (d31a834, @Escavora)
- `2026-12-11 10:59 WIB` — README and PAPER_TO_CODE describe the notebook-based baseline (e084c74, @Elfanovianaa)
- `2026-12-14 11:29 WIB` — E5 README updated with experiment results and visualization references (67e1463, @juliani23)
- `2026-12-14 11:30 WIB` — E5 notebook updated with the latest experiment implementation and documentation (178c3e3, @juliani23)
- `2026-12-14 18:57 WIB` — E5 experiment documentation updated in `eksperimen/E5/README.md`, including experimental results, training curves, and confusion matrix visualization (cffec0c, @juliani23)
- `2026-12-14 18:57 WIB` — Project report updated in `docs/laporan/`: E5 experimental results and training curve incorporated into the report; LaTeX source and compiled PDF updated (cffec0c, @juliani23)
- `2026-12-14 18:57 WIB` — Main repository README updated to reflect the latest project documentation (cffec0c, @juliani23)


### Removed

- `2026-12-11 11:18 WIB` — The `src/` training pipeline, the notebooks that called it (main, e1–e3, xai), and `requirements.txt`; all runs now use self-contained Colab notebooks (235c91e, @Escavora)

### Fixed

- `2026-12-14 23:41 WIB` — `eksperimen/E1/E1.ipynb` is now the actual E1 notebook (grayscale input and z-score normalization, with outputs) instead of an unmodified baseline copy; `E1_romualdus.ipynb` no longer exists (2596b18, @Escavora)
- `2026-12-14 23:08 WIB` — Report: broken characters in the E3 citation names, a leftover placeholder note in the results table caption, and a discussion section that named E5 as best although the E3 ensemble has the highest F1 (1354aa2, @Escavora)

[Unreleased]: https://github.com/Escavora/replikasi-chestXray/compare/v1.0...HEAD
[1.0]: https://github.com/Escavora/replikasi-chestXray/releases/tag/v1.0

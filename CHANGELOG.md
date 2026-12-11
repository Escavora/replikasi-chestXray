# Changelog

Format mengikuti [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `2026-12-12 00:53 WIB` — E2 figure comparing validation loss and accuracy of the baseline and E2b over three seeds, marking the weights kept by early stopping (0fea126, @Escavora)
- `2026-12-12 00:41 WIB` — E2 results for both augmentation strengths (seed 42) and for E2b and the baseline with seeds 43 and 44, including metrics, training curves, and TTA diagnosis (8deb1d5, @Escavora)
- `2026-12-12 00:41 WIB` — E2 notebook with stronger augmentation (rotation, shift, brightness) in two strengths, a seed option for 3-seed evaluation, augmentation previews, and test-time augmentation with a per-transform diagnosis (b709bf8, @Escavora)
- `2026-12-11 22:06 WIB` — E3 experiment: Squeeze-and-Excitation (SE) block between MobileNetV2 and the head, trained with 3 seeds (42, 43, 44) plus a probability-averaging ensemble; ensemble reaches 94.71% accuracy and 95.84% F1 on the test set. Notebook, README write-up, and results (metrics JSON, per-seed history, predictions, classification report, curves, confusion matrix) in `eksperimen/E3/` (a01e27d, @Elfanovianaa)
- `2026-12-11 11:18 WIB` — One folder per member under `eksperimen/E1`–`E5`, each with a ready-to-run copy of the baseline notebook and a template for the experiment design and results (3a3a6e0, @Escavora)
- `2026-12-11 10:58 WIB` — Baseline MobileNetV2 run results: metrics, training history, training curves, ROC, and confusion matrix (d008d31, @Elfanovianaa)
- `2026-12-11 10:46 WIB` — Self-contained Colab notebook for the MobileNetV2 baseline, the first notebook that runs end to end without the `src/` pipeline (7b535e7, @Elfanovianaa)
- `2026-12-08 01:46 WIB` — Run notebooks for the baselines, each experiment, and XAI, with automatic code update and dataset setup on Colab or Kaggle (f616cda, @Escavora)

### Changed

- `2026-12-11 11:18 WIB` — Baseline notebook and its results now live together in `baseline/` (results in `baseline/hasil/`) (d31a834, @Escavora)
- `2026-12-11 10:59 WIB` — README and PAPER_TO_CODE describe the notebook-based baseline (e084c74, @Elfanovianaa)

### Removed

- `2026-12-11 11:18 WIB` — The `src/` training pipeline, the notebooks that called it (main, e1–e3, xai), and `requirements.txt`; all runs now use self-contained Colab notebooks (235c91e, @Escavora)

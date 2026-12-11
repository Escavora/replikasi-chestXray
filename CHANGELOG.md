# Changelog

Format mengikuti [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `2026-12-11 11:18 WIB` — One folder per member under `eksperimen/E1`–`E5`, each with a ready-to-run copy of the baseline notebook and a template for the experiment design and results (3a3a6e0, @Escavora)
- `2026-12-08 01:46 WIB` — Run notebooks for the baselines, each experiment, and XAI, with automatic code update and dataset setup on Colab or Kaggle (f616cda, @Escavora)

### Changed

- `2026-12-11 11:18 WIB` — Baseline notebook and its results now live together in `baseline/` (results in `baseline/hasil/`) (d31a834, @Escavora)

### Removed

- `2026-12-11 11:18 WIB` — The `src/` training pipeline, the notebooks that called it (main, e1–e3, xai), and `requirements.txt`; all runs now use self-contained Colab notebooks (235c91e, @Escavora)

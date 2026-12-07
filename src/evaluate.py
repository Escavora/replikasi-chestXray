"""Evaluasi pada test set."""

import argparse
from pathlib import Path

from train import RESULTS_DIR


def predict(run_dir: Path):
    """-> (paths, y_true, prob_pneumonia) pada test set.

    Arsitektur dibaca dari config.json.
    """
    raise NotImplementedError


def compute_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """Kunci: accuracy, precision, recall, f1, auc, tn, fp, fn, tp.

    Ditebak pneumonia jika prob > threshold (sama dengan argmax di kode penulis).
    Nilai metrik 0..1. AUC dihitung dari probabilitas.
    """
    raise NotImplementedError


def evaluate(run_dir: Path) -> dict:
    """Menulis metrics.json, predictions.csv (path, label, prob_pneumonia),
    confusion_matrix.png, dan roc.png ke run_dir."""
    raise NotImplementedError


def main():
    p = argparse.ArgumentParser(description="Evaluasi satu run.")
    p.add_argument("--name", required=True, help="nama folder di results/")
    evaluate(RESULTS_DIR / p.parse_args().name)


if __name__ == "__main__":
    main()

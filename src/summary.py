"""Ringkasan semua run dan perbandingan dengan angka paper."""

from pathlib import Path

from train import RESULTS_DIR

PAPER_METRICS = {"accuracy": 0.9103, "precision": 0.8813, "recall": 0.9897, "f1": 0.9324}


def achievement(value: float, paper: float) -> str:
    """"Tercapai" (>= 95%), "Mendekati" (>= 90%), atau "Belum mencapai ambang"."""
    raise NotImplementedError


def summarize(results_dir: Path):
    """Gabungkan semua metrics.json -> results/summary.csv dan kembalikan tabelnya."""
    raise NotImplementedError


if __name__ == "__main__":
    print(summarize(RESULTS_DIR))

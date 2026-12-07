"""Pelatihan dan validasi.

Menulis config.json, history.csv, dan model.keras ke results/<name>/.
history.csv berkolom: epoch, loss, accuracy, val_loss, val_accuracy, lr.
"""

import argparse
from pathlib import Path

from data import SEED
from model import ARCHS

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def compute_class_weights(labels: list[int]) -> dict[int, float]:
    """Bobot kelas k = jumlah_total / (2 * jumlah_kelas_k).

    Contoh: [0, 0, 0, 1] -> {0: 0.667, 1: 2.0}.
    """
    raise NotImplementedError


def run(name: str, arch: str = "mobilenet_v1", val_mode: str = "split",
        augment: str = "paper", class_weight: bool = False,
        seed: int = SEED, epochs: int = 20) -> Path:
    """Latih lalu kembalikan folder results/<name>/.

    Di Keras 3, argumen decay pada Adam diabaikan, dan LearningRateSchedule
    tidak bisa digabung dengan ReduceLROnPlateau.
    """
    raise NotImplementedError


def main():
    p = argparse.ArgumentParser(description="Latih satu run.")
    p.add_argument("--name", required=True, help="nama folder di results/")
    p.add_argument("--arch", choices=ARCHS, default="mobilenet_v1")
    p.add_argument("--val-mode", choices=("split", "author"), default="split")
    p.add_argument("--augment", choices=("none", "paper", "rich"), default="paper")
    p.add_argument("--class-weight", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--epochs", type=int, default=20)
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()

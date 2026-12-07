"""Penjelasan visual (Grad-CAM)."""

from pathlib import Path


def grad_cam(model, image, class_index: int | None = None,
             layer_name: str = "conv_pw_13_relu"):
    """image: satu citra yang sudah di-preprocess. -> heatmap 2D bernilai 0..1."""
    raise NotImplementedError


def save_examples(run_dir: Path, n: int = 4) -> None:
    """Simpan contoh Grad-CAM ke run_dir/xai/, termasuk contoh yang salah tebak."""
    raise NotImplementedError

"""Pembagian data, pra-pemrosesan, dan augmentasi."""

from pathlib import Path

# Berisi train/ dan test/, masing-masing dengan NORMAL/ dan PNEUMONIA/.
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ChestXRay2017" / "chest_xray"

IMAGE_SIZE = (224, 224)
SEED = 42


def load_datasets():
    """Kembalikan dataset train, validasi, dan test.

    Validasi dipisahkan dari train dengan SEED tetap, bukan dari test.
    """
    raise NotImplementedError

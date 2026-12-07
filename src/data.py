"""Pembagian data, pra-pemrosesan, dan augmentasi."""

from pathlib import Path

import tensorflow as tf

# Berisi train/ dan test/, masing-masing dengan NORMAL/ dan PNEUMONIA/.
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ChestXRay2017" / "chest_xray"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
CLASS_NAMES = ("NORMAL", "PNEUMONIA")  # label 0 dan 1; kelas positif: pneumonia


def list_files(split: str) -> list[tuple[Path, int]]:
    """split: "train" atau "test". Daftar (path, label), terurut."""
    raise NotImplementedError


def patient_id(path: Path) -> str:
    """"person1954_bacteria_4886.jpeg" -> "person1954";
    "NORMAL2-IM-1427-0001.jpeg" -> "NORMAL2-IM-1427"."""
    raise NotImplementedError


def split_by_patient(items, val_fraction: float = 0.1, seed: int = SEED):
    """-> (train_items, val_items). Satu pasien hanya ada di satu sisi.

    val_fraction dihitung dari jumlah pasien, terpisah untuk tiap kelas.
    Seed yang sama harus menghasilkan pembagian yang sama persis.
    """
    raise NotImplementedError


def make_dataset(items, preprocess, augment: str = "none", shuffle: bool = False,
                 batch_size: int = BATCH_SIZE, seed: int = SEED) -> tf.data.Dataset:
    """augment: "none", "paper" (zoom 0,1), atau "rich" (E2).

    Menghasilkan (gambar [B,224,224,3] sudah di-preprocess, label one-hot [B,2]).
    Ubah ukuran dengan interpolasi nearest.
    """
    raise NotImplementedError


def load_datasets(preprocess, val_mode: str = "split", augment: str = "paper",
                  batch_size: int = BATCH_SIZE, seed: int = SEED) -> dict:
    """val_mode: "split" (validasi dari train) atau "author" (validasi = test).

    Kunci hasil:
      "train", "val", "test"  tf.data.Dataset; val dan test tanpa augmentasi dan tanpa diacak
      "train_labels"          list[int], untuk class weight
      "test_items"            list[(path, label)], urutannya sama dengan "test"
    """
    raise NotImplementedError

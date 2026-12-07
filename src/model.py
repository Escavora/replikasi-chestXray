"""Definisi model."""

import keras

ARCHS = ("mobilenet_v1", "mobilenet_v2")


def get_preprocess(arch: str):
    """Fungsi preprocess_input milik arsitektur tersebut."""
    raise NotImplementedError


def build_model(arch: str = "mobilenet_v1", weights: str | None = "imagenet") -> keras.Model:
    """Model belum di-compile. Input (224, 224, 3), output (2,) softmax.

    Head: GlobalAveragePooling2D -> Dropout 0,5 -> Dense 256 (ReLU, L2, he_normal)
    -> Dropout 0,5 -> Dense 2 softmax.
    Untuk V1 bekukan model.layers[:53]; model utuh berjumlah 91 layer.
    """
    raise NotImplementedError

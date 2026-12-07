# Peta Paper ke Kode

Paper: <https://doi.org/10.1371/journal.pone.0308758>, studi kasus 1 (chest X-ray).

| Bagian paper | Isi                                     | Kode               | Status |
|--------------|-----------------------------------------|--------------------|--------|
| 3.1          | Dataset dan pra-pemrosesan              | `src/data.py`      | belum  |
| 3.2          | Model CNN pre-trained                   | `src/model.py`     | belum  |
| 3.2.1        | Regularisasi L2, dropout                | `src/model.py`     | belum  |
| 3.2.1        | Early stopping                          | `src/train.py`     | belum  |
| 3.2.2        | Input 224 × 224                         | `src/data.py`      | belum  |
| 3.2.2        | Scheduler `ReduceLROnPlateau`           | `src/train.py`     | belum  |
| 3.2.1        | Accuracy, precision, recall, F1-score   | `src/evaluate.py`  | belum  |
| Tabel 1      | Hasil pada test set                     | `src/summary.py`, `results/` | belum  |
| 3.3          | Grad-CAM (LIME belum ditentukan)        | `src/xai.py`       | belum  |

## Perbedaan dengan paper

Catat di sini setiap keputusan yang berbeda atau tidak dijelaskan paper, beserta alasannya.

- Dataset yang dipakai berisi 5.856 citra; paper menyebut 5.863.
- Paper menulis MobileNetV2, tetapi kode penulis memakai **MobileNetV1**. Angka di Tabel 1 sama persis dengan output kode tersebut.
- Kode penulis memakai **test set sebagai data validasi** (early stopping, `ReduceLROnPlateau`, checkpoint), sehingga angka paper kemungkinan optimistis.
- Kode penulis melatih dengan 5.216 citra.

## Detail dari kode penulis

Sumber: [S1 File](https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0308758.s001). Tidak disebut lengkap di teks paper.

| Bagian | Nilai |
|---|---|
| Pra-pemrosesan | `preprocess_input` MobileNet, 224 × 224 |
| Augmentasi | zoom 0,1; tanpa horizontal flip |
| Head | GAP → Dropout 0,5 → Dense 256 (ReLU, L2, `he_normal`) → Dropout 0,5 → Dense 2 softmax |
| Layer dibekukan | 53 pertama |
| Optimizer | Adam, learning rate 0,001, decay 0,0001 |
| Loss | categorical crossentropy |
| Batch / epoch | 32 / maksimal 20 |
| `ReduceLROnPlateau` | `val_loss`, factor 0,2, patience 1, min_delta 0,0001 |
| Early stopping | `val_loss`, patience 3, `restore_best_weights=True` |

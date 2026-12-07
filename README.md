# Replikasi Klasifikasi Pneumonia pada Chest X-ray

Tugas Besar Pembelajaran Mendalam (IF25-40401), Teknik Informatika, Institut Teknologi Sumatera.

Reimplementasi dengan Keras untuk studi kasus chest X-ray dari paper:

> Ihongbe, I. E., Fouad, S., Mahmoud, T. F., Rajasekaran, A., & Bhatia, B. (2024). Evaluating Explainable Artificial Intelligence (XAI) techniques in chest radiology imaging through a human-centered Lens. *PLoS ONE*, 19(10), e0308758. <https://doi.org/10.1371/journal.pone.0308758>

**Status:** kerangka proyek. Kode pelatihan dan evaluasi belum diimplementasikan.

## Target

Angka paper pada test set (Tabel 1, baris "MobileNet V2"):

| Metrik    | Paper  | Hasil kami |
|-----------|--------|------------|
| Accuracy  | 91,03% | belum ada  |
| Precision | 88,13% | belum ada  |
| Recall    | 98,97% | belum ada  |
| F1-score  | 93,24% | belum ada  |

Catatan dari kode penulis (lampiran S1 paper):

- Model yang menghasilkan angka di atas adalah **MobileNetV1**, bukan V2.
- Test set juga dipakai sebagai data validasi, sehingga angka tersebut kemungkinan optimistis.

Rinciannya ada di [PAPER_TO_CODE.md](PAPER_TO_CODE.md).

## Dataset

Kermany, D., Zhang, K., & Goldbaum, M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*. Mendeley Data. Lisensi CC BY 4.0.

Paper merujuk salinannya di Kaggle: <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>

Dataset tidak disertakan di repository. Letakkan dengan susunan berikut:

```
data/ChestXRay2017/chest_xray/
├── train/
│   ├── NORMAL/       1.349 citra
│   └── PNEUMONIA/    3.883 citra
└── test/
    ├── NORMAL/         234 citra
    └── PNEUMONIA/      390 citra
```

Tidak ada folder validasi; data validasi dipisahkan dari `train/`. Total 5.856 citra, sedangkan paper menyebut 5.863.

## Menjalankan

```bash
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
```

Untuk Colab atau Kaggle, gunakan [notebooks/main.ipynb](notebooks/main.ipynb).

## Struktur

| Lokasi             | Isi                                        |
|--------------------|--------------------------------------------|
| `src/data.py`      | Pembagian data, pra-pemrosesan, augmentasi |
| `src/model.py`     | Definisi model                             |
| `src/train.py`     | Pelatihan dan validasi                     |
| `src/evaluate.py`  | Evaluasi pada test set                     |
| `notebooks/`       | Menjalankan kode di Colab atau Kaggle      |
| `results/`         | Metrik dan figur                           |
| `PAPER_TO_CODE.md` | Peta bagian paper ke kode                  |

# Replikasi Klasifikasi Pneumonia pada Chest X-ray

Tugas Besar Pembelajaran Mendalam (IF25-40401), Teknik Informatika, Institut Teknologi Sumatera.

Reimplementasi dengan Keras untuk studi kasus chest X-ray dari paper:

> Ihongbe, I. E., Fouad, S., Mahmoud, T. F., Rajasekaran, A., & Bhatia, B. (2024). Evaluating Explainable Artificial Intelligence (XAI) techniques in chest radiology imaging through a human-centered Lens. _PLoS ONE_, 19(10), e0308758. <https://doi.org/10.1371/journal.pone.0308758>

**Status:** kerangka proyek. Kode pelatihan dan evaluasi belum diimplementasikan.

## Target

Angka paper pada test set (Tabel 1, baris "MobileNet V2"):

| Metrik    | Paper  | Hasil kami |
| --------- | ------ | ---------- |
| Accuracy  | 91,03% | belum ada  |
| Precision | 88,13% | belum ada  |
| Recall    | 98,97% | belum ada  |
| F1-score  | 93,24% | belum ada  |

Catatan dari kode penulis (lampiran S1 paper):

- Model yang menghasilkan angka di atas adalah **MobileNetV1**, bukan V2.
- Test set juga dipakai sebagai data validasi, sehingga angka tersebut kemungkinan optimistis.

Rinciannya ada di [PAPER_TO_CODE.md](PAPER_TO_CODE.md).

## Dataset

Kermany, D., Zhang, K., & Goldbaum, M. (2018). _Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification_. Mendeley Data. <https://data.mendeley.com/datasets/rscbjbr9sj/2>. Lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Deskripsi [versi 3](https://data.mendeley.com/datasets/rscbjbr9sj/3) menyatakan citra disediakan hanya untuk riset.

Dataset (sekitar 1,2 GB) tidak disertakan di repository. Unduh dari Mendeley Data di atas, atau dari salinan Kaggle yang dirujuk paper: <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>

### Susunan folder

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

Salinan Kaggle berbeda susunannya: ada folder `val/` terpisah, dan `train/` berisi 5.216 citra.

### Anggota kelompok (local device)

Ambil `ChestXRay2017.zip` dari Google Drive kelompok, supaya semua memakai isi yang sama. Ekstrak ke `data/ChestXRay2017/` sehingga terbentuk susunan di atas.

### Colab dan Kaggle

Semua notebook di `notebooks/` menyiapkan dataset secara otomatis; sel ini dilewati jika dataset sudah ada.

- **Colab:** letakkan `ChestXRay2017.zip` di `MyDrive/`, lalu izinkan akses Drive saat diminta. ZIP harus berisi folder `chest_xray/`.
- **Kaggle:** tambahkan dataset Kaggle di atas lewat **Add Input**, dan aktifkan **Internet** agar repository bisa di-clone.

## Menjalankan

```bash
pip install -r requirements.txt

# baseline: seperti kode penulis, lalu dengan validasi dari data latih
python src/train.py --name baseline_author --val-mode author
python src/train.py --name baseline_split

# eksperimen tambahan
python src/train.py --name e1_class_weight --class-weight
python src/train.py --name e2_augment --augment rich
python src/train.py --name e3_mobilenetv2 --arch mobilenet_v2

# evaluasi tiap run, lalu ringkasan
python src/evaluate.py --name baseline_split
python src/summary.py
```

Untuk Colab atau Kaggle, gunakan notebook di [notebooks/](notebooks/): `main.ipynb` untuk baseline, satu notebook per eksperimen, dan `xai.ipynb` untuk Grad-CAM.

## Struktur

| Lokasi             | Isi                                         |
| ------------------ | ------------------------------------------- |
| `src/data.py`      | Pembagian data, pra-pemrosesan, augmentasi  |
| `src/model.py`     | Definisi model                              |
| `src/train.py`     | Pelatihan dan validasi                      |
| `src/evaluate.py`  | Evaluasi pada test set                      |
| `src/xai.py`       | Grad-CAM                                    |
| `src/summary.py`   | Ringkasan run dan perbandingan dengan paper |
| `notebooks/`       | Menjalankan kode di Colab atau Kaggle       |
| `results/`         | Metrik dan figur                            |
| `PAPER_TO_CODE.md` | Peta bagian paper ke kode                   |

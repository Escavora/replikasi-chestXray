# Replikasi Klasifikasi Pneumonia pada Chest X-ray

Tugas Besar **Pembelajaran Mendalam (IF25-40401)**, Teknik Informatika, Institut Teknologi Sumatera.

## Kelompok

| No | Nama | NIM | Bagian |
|----|------|-----|--------|
| 1 | (isi) | (isi) | E1 |
| 2 | (isi) | (isi) | E2 |
| 3 | (isi) | (isi) | E3 |
| 4 | (isi) | (isi) | E4 |
| 5 | (isi) | (isi) | E5 |

## Paper yang direproduksi

> Ihongbe, I. E., Fouad, S., Mahmoud, T. F., Rajasekaran, A., & Bhatia, B. (2024). Evaluating Explainable Artificial Intelligence (XAI) techniques in chest radiology imaging through a human-centered Lens. _PLoS ONE_, 19(10), e0308758. <https://doi.org/10.1371/journal.pone.0308758>

- Kode penulis: [S1 File](https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0308758.s001)
- Yang direproduksi: studi kasus 1, deteksi pneumonia dari chest X-ray dengan **MobileNetV2** (2 kelas: normal, pneumonia)
- Angka target (Tabel 1): accuracy **91,03%**, precision 88,13%, recall 98,97%, F1 **93,24%**
- Ambang "Tercapai" (≥ 95% dari angka paper): accuracy ≥ 86,48%, F1 ≥ 88,58%
- Bagian XAI (Grad-CAM, LIME) dan user study tidak dikerjakan, sesuai arahan dosen

Pemetaan bagian paper ke kode, beserta semua perbedaannya: [PAPER_TO_CODE.md](PAPER_TO_CODE.md).

## Dataset

Kermany, D., Zhang, K., & Goldbaum, M. (2018). _Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification_. Mendeley Data. <https://data.mendeley.com/datasets/rscbjbr9sj/2>. Lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Notebook mengunduh salinan Kaggle yang dirujuk paper: <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia> (sekitar 2,3 GB, tidak disimpan di repository).

| Folder   | NORMAL | PNEUMONIA | Dipakai sebagai |
| -------- | -----: | --------: | --------------- |
| `train/` |  1.341 |     3.875 | data latih |
| `val/`   |      8 |         8 | tidak dipakai |
| `test/`  |    234 |       390 | data validasi dan uji |

## Struktur repository

```
replikasi-chestXray/
├── README.md                          # dokumen ini
├── PAPER_TO_CODE.md                   # peta bagian paper -> kode dan perbedaannya
├── CHANGELOG.md
├── paper/                             # paper rujukan
├── notebooks/
│   ├── baseline_mobilenetv2.ipynb     # baseline reproduksi paper
└── results/
    ├── baseline_mobilenetv2/          # metrik, riwayat latih, dan gambar baseline
```

## Baseline

[notebooks/baseline_mobilenetv2.ipynb](notebooks/baseline_mobilenetv2.ipynb) mengikuti kode penulis: Keras 2 (`tf_keras`), MobileNetV2 berbobot ImageNet, 53 layer pertama dibekukan, head GAP → Dropout 0,5 → Dense 256 (L2) → Dropout 0,5 → Dense 2, input 224 × 224, augmentasi zoom 0,1, Adam (learning rate 0,001, decay 0,0001), batch 32, `ReduceLROnPlateau`, early stopping, maksimal 20 epoch. Seperti kode penulis, test set juga dipakai sebagai data validasi.

Menjalankan:

1. Buka notebook di Google Colab (File → Open notebook → GitHub).
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Isi kredensial Kaggle: upload `kaggle.json`, atau tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di menu Secrets.
4. **Runtime → Run all** (sekitar 15 menit).

Sel terakhir menyimpan hasil ke `MyDrive/hasil/baseline_mobilenetv2/`: model, `history.csv`, `metrics.json`, `kurva_latih.png`, `confusion_matrix.png`, dan `roc.png`.

## Eksperimen tambahan

Tujuan: mencoba meningkatkan kinerja baseline. Setiap anggota memegang satu eksperimen dan mengisi kolom `(isi)`.

### Aturan bersama

- Mulai dari salinan `baseline_mobilenetv2.ipynb`, simpan di `notebooks/experiments/E<n>/`.
- Ubah **satu hal saja**; bagian lain, termasuk seed 42 dan pembagian data, tetap sama dengan baseline.
- Ganti `DRIVE_DIR` di sel terakhir menjadi `.../hasil/E<n>_<nama-singkat>` agar tidak menimpa hasil baseline.
- Bandingkan dengan **baseline**, bukan dengan angka paper.
- Satu citra uji bernilai 0,16 poin (624 citra). Selisih di bawah 1 poin (±6 citra) pada satu seed belum boleh disebut perbaikan.
- Hasil yang tidak naik tetap dilaporkan, beserta dugaan penyebabnya.

### Daftar eksperimen

| ID | Kategori | Yang dilakukan baseline | Perubahan kami | Alasan / hipotesis | PIC | Hasil |
|----|----------|-------------------------|----------------|--------------------|-----|-------|
| E1 | (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |
| E2 | (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |
| E3 | (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |

Catatan untuk pengisi:

- **Yang dilakukan baseline:** tulis pengaturan baseline yang akan diubah, misalnya "augmentasi hanya zoom 0,1".
- **Perubahan kami:** tulis tepatnya apa yang diganti dan nilai parameternya.
- **Alasan / hipotesis:** tulis masalah di baseline yang ingin diperbaiki dan metrik yang diharapkan naik.
- **Hasil:** isi accuracy, precision, recall, dan F1, lalu selisihnya terhadap baseline.
- Rincian (konfigurasi, tabel, kurva, analisis, keterbatasan) ditulis di `results/experiments/E<n>/README.md`.

## Hasil

Semua angka pada test set (624 citra), seed 42, satu kali pelatihan.

| Model | Accuracy | Precision | Recall | F1 | Status vs paper |
|-------|---------:|----------:|-------:|---:|-----------------|
| Paper (Tabel 1) | 91,03% | 88,13% | 98,97% | 93,24% | target |
| Baseline (epoch terbaik 2 dari 5) | 94,55% | 95,18% | 96,15% | 95,66% | Tercapai (accuracy 103,9%, F1 102,6%) |
| E1 — (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |
| E2 — (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |
| E3 — (isi) | (isi) | (isi) | (isi) | (isi) | (isi) |


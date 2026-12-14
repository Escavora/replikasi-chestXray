<div align="center">

# Replikasi Klasifikasi Pneumonia pada Chest X-ray

Tugas Besar **Pembelajaran Mendalam (IF25-40401)**, Teknik Informatika, Institut Teknologi Sumatera.

## Daftar Anggota Kelompok

| No  | Nama                         | NIM       | Bagian |
| --- | ---------------------------- | --------- | ------ |
| 1   | Romualdus Hary Prabowo       | 123140083 | E1     |
| 2   | Mohd.Musyaffa Alief Athallah | 123140184 | E2     |
| 3   | Elfa Noviana Sari            | 123140066 | E3     |
| 4   | Memory Simanjuntak           | 123140095 | E4     |
| 5   | Juliani Leony Putri Melati Manalu | 123140029 | E5     |

</div>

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

<div align="center">

| Folder   | NORMAL | PNEUMONIA | Dipakai sebagai       |
| -------- | -----: | --------: | --------------------- |
| `train/` |  1.341 |     3.875 | data latih            |
| `val/`   |      8 |         8 | tidak dipakai         |
| `test/`  |    234 |       390 | data validasi dan uji |

</div>

## Struktur repository

```
replikasi-chestXray/
├── README.md                          # dokumen ini
├── PAPER_TO_CODE.md                   # peta bagian paper -> kode dan perbedaannya
├── CHANGELOG.md
├── paper/                             # paper rujukan
├── docs/                              # bahan laporan kemajuan
├── baseline/
│   ├── baseline_mobilenetv2.ipynb     # baseline reproduksi paper
│   └── hasil/                         # metrik, riwayat latih, dan gambar baseline
└── eksperimen/
    ├── E1/                            # satu folder per anggota
    │   ├── README.md                  # rancangan, hasil, dan analisis
    │   ├── E1.ipynb                   # salinan baseline dengan satu perubahan
    │   └── hasil/                     # metrik dan gambar hasil eksperimen
    └── E2/ … E5/
```

Semua notebook mandiri (tidak bergantung pada file lain di repository) dan dijalankan di Google Colab dengan GPU T4.

## Baseline

[baseline/baseline_mobilenetv2.ipynb](baseline/baseline_mobilenetv2.ipynb) mengikuti kode penulis: Keras 2 (`tf_keras`), MobileNetV2 berbobot ImageNet, 53 layer pertama dibekukan, head GAP → Dropout 0,5 → Dense 256 (L2) → Dropout 0,5 → Dense 2, input 224 × 224, augmentasi zoom 0,1, Adam (learning rate 0,001, decay 0,0001), batch 32, `ReduceLROnPlateau`, early stopping, maksimal 20 epoch. Seperti kode penulis, test set juga dipakai sebagai data validasi.

Menjalankan:

1. Buka notebook di Google Colab (File → Open notebook → GitHub).
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Isi kredensial Kaggle: upload `kaggle.json`, atau tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di menu Secrets.
4. **Runtime → Run all** (sekitar 15 menit).

Sel terakhir menyimpan hasil ke `MyDrive/hasil/baseline_mobilenetv2/`: model, `history.csv`, `metrics.json`, `kurva_latih.png`, `confusion_matrix.png`, dan `roc.png`. Salinannya (tanpa model) ada di [baseline/hasil/](baseline/hasil/).

## Eksperimen tambahan

Tujuan: mencoba meningkatkan kinerja baseline. Setiap anggota mengusulkan dan mengerjakan satu eksperimen di foldernya sendiri, `eksperimen/E<n>/`, lalu mengisi kolom `(isi)`.

### Aturan bersama

- Kerjakan di `eksperimen/E<n>/E<n>.ipynb`: salinan baseline yang sudah menyimpan hasil ke `MyDrive/hasil/E<n>/`.
- Ubah **satu hal saja**; bagian lain, termasuk seed 42 dan pembagian data, tetap sama dengan baseline.
- Salin `metrics.json`, `history.csv`, dan gambar hasil ke `eksperimen/E<n>/hasil/` (file model tidak di-commit).
- Bandingkan dengan **baseline**, bukan dengan angka paper.
- Satu citra uji bernilai 0,16 poin (624 citra). Selisih di bawah 1 poin (±6 citra) pada satu seed belum boleh disebut perbaikan.
- Hasil yang tidak naik tetap dilaporkan, beserta dugaan penyebabnya.

### Daftar eksperimen

| ID  | Kategori        | Yang dilakukan baseline                             | Perubahan kami                                                                                                          | Alasan / hipotesis                                                                                                                                  | PIC                          | Hasil                                                                                                                                                                                                                       |
| --- | --------------- | --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E1  | Preprocessing input | Input RGB 3 channel dengan `preprocess_input` (rentang [−1, 1]) | Input grayscale 1 channel (bobot Conv1 untuk R, G, B dijumlahkan) dan normalisasi dengan mean 122,99 / std 60,60 dari train set | Citra X-ray pada dasarnya grayscale, sehingga 1 channel diperkirakan tidak menghilangkan informasi dan performa setara baseline; pengaruh normalisasi belum bisa dipastikan | Romualdus Hary Prabowo | Seed 42: acc 91,99% (−2,56), precision 89,53% (−5,65), recall 98,72% (+2,57), F1 93,90% (−1,76); di bawah baseline, hipotesis tidak terbukti. [Rincian](eksperimen/E1/README.md) |
| E2  | Augmentasi data | Augmentasi hanya zoom 0,1, tanpa flip               | Tambah rotasi, geser, dan kecerahan; dua tingkat: E2a ringan (5°, 0,05, ±5%) dan E2b sedang (10°, 0,1, ±10%)            | Baseline overfitting (val loss 0,31 → 0,70); diharapkan overfitting berkurang dan precision/accuracy naik                                           | Mohd.Musyaffa Alief Athallah | Seed 42: acc 93,59% (−0,96), F1 95,04% (−0,62), setara baseline. Rata-rata 3 seed: acc 88,84 ± 7,42% vs 92,74 ± 1,93%; tidak lebih baik dan kurang stabil (early stopping terlalu dini). [Rincian](eksperimen/E2/README.md) |
| E3  | Arsitektur      | Fitur MobileNetV2 langsung masuk head (GAP → Dense) | Blok Squeeze-and-Excitation (rasio 16) di antara MobileNetV2 dan head; dievaluasi dengan 3 seed (42, 43, 44) + ensemble. Tambahan: SE + 92 layer beku (±58%, setara kode penulis), seed 42 | Channel attention memperkuat channel fitur yang relevan; Fırat & Üzen (2024) melaporkan kenaikan akurasi 1,03 poin. Diharapkan accuracy dan F1 naik. Tambahan: membekukan 92 layer diharapkan mengurangi overfitting | Elfa Noviana Sari            | Ensemble: acc 94,71%, F1 95,84% (+0,16 / +0,18 vs baseline, belum signifikan). Tambahan: acc 93,75%, F1 95,13% (−0,80 / −0,53), setara baseline; hipotesis tidak terbukti. [Rincian](eksperimen/E3/README.md)                                                                                                           |
| E4  | Fine-tuning | 53 layer pertama dibekukan (angka dari kode penulis untuk MobileNetV1; ±33% layer tetapi hanya ±2% parameter MobileNetV2) | Jumlah layer yang dibekukan diganti menjadi 0, 100, dan 154 (seluruh layer dasar) sebagai pembanding terhadap 53; tiap konfigurasi 3 seed (42, 43, 44) | Paper tidak menyebut jumlah layer yang dibekukan (hlm. 6), dan angka 53 berasal dari MobileNetV1. Dugaan awal: beku 0 hampir sama dengan 53 (selisih parameter ±2%), sedangkan membekukan lebih banyak menurunkan kinerja | Memory Simanjuntak | Rata-rata 3 seed, selisih akurasi vs beku 53 (92,68 ± 0,61%): beku 0 → 92,90% (+0,21, tidak jelas berbeda); beku 100 → 89,48% (−3,21, tidak stabil); beku 154 → 86,06% (−6,62, spesifisitas turun ke 66%). Tidak ada yang lebih baik dari baseline; hipotesis terbukti sebagian. [Rincian](eksperimen/E4/README.md) |
| E5  | Ketidakseimbangan kelas | Loss `categorical_crossentropy` tanpa bobot kelas, padahal data latih 74,3% PNEUMONIA (1.341 NORMAL : 3.875 PNEUMONIA); `ReduceLROnPlateau` patience 1 dan `EarlyStopping` patience 3 (kode penulis) | Loss latih diberi bobot kelas `class_weight` (balanced, n / (2 × jumlah kelas)): NORMAL 1,945 dan PNEUMONIA 0,673. Callback dilonggarkan: `ReduceLROnPlateau` patience 1 → 2, `EarlyStopping` patience 3 → 5. Tiap hasil dari 3 seed (42, 43, 44) | Precision paper (88,13%) jauh di bawah recall (98,97%), tanda model condong ke kelas mayoritas (banyak false positive); Buda dkk. (2018) melaporkan ketidakseimbangan kelas menurunkan kinerja CNN. Diharapkan false positive turun dan precision naik, recall boleh turun sedikit. Callback dilonggarkan karena patience 1 memotong learning rate 5× setiap satu epoch tidak membaik | Juliani Leony Putri Melati Manalu | Rata-rata 3 seed: acc 92,95 ± 1,69% (+0,21 vs baseline 92,74 ± 1,93%), F1 94,30% (−0,07), precision 94,95% (+2,88), recall 93,93% (−2,99); setara baseline, selisih di bawah simpangan baku. FP 100 → 61 dan FN 36 → 71 hampir seluruhnya dari seed 43 (seed 42 dan 44 berlawanan arah); hipotesis tidak terbukti konsisten. Callback ikut diubah sehingga efek bobot kelas belum terpisah. [Rincian](eksperimen/E5/README.md) |

Catatan untuk pengisi:

- **Yang dilakukan baseline:** tulis pengaturan baseline yang akan diubah, misalnya "augmentasi hanya zoom 0,1".
- **Perubahan kami:** tulis tepatnya apa yang diganti dan nilai parameternya.
- **Alasan / hipotesis:** tulis masalah di baseline yang ingin diperbaiki dan metrik yang diharapkan naik.
- **Hasil:** isi accuracy, precision, recall, dan F1, lalu selisihnya terhadap baseline.
- Rincian (konfigurasi, tabel, kurva, analisis, keterbatasan) ditulis di `eksperimen/E<n>/README.md`.

## Hasil

Semua angka pada test set (624 citra), seed 42, satu kali pelatihan, kecuali baris ensemble dan rata-rata 3 seed.

| Model                             | Accuracy | Precision | Recall |     F1 | Status vs paper                       |
| --------------------------------- | -------: | --------: | -----: | -----: | ------------------------------------- |
| Paper (Tabel 1)                   |   91,03% |    88,13% | 98,97% | 93,24% | target                                |
| Baseline (epoch terbaik 2 dari 5) |   94,55% |    95,18% | 96,15% | 95,66% | Tercapai (accuracy 103,9%, F1 102,6%) |
| E1 — grayscale 1 channel + normalisasi train set |   91,99% |    89,53% | 98,72% | 93,90% | Tercapai (accuracy 101,1%, F1 100,7%) |
| E2 — augmentasi sedang (E2b)      |   93,59% |    92,07% | 98,21% | 95,04% | Tercapai (accuracy 102,8%, F1 101,9%) |
| E2 — E2b, rata-rata 3 seed        |   88,84% |    94,38% | 87,78% | 90,27% | Tercapai (accuracy 97,6%, F1 96,8%)   |
| E3 — Blok SE, ensemble 3 seed     |   94,71% |    94,29% | 97,44% | 95,84% | Tercapai (accuracy 104,0%, F1 102,8%) |
| E3 — SE + 92 layer beku (seed 42) |   93,75% |    92,70% | 97,69% | 95,13% | Tercapai (accuracy 103,0%, F1 102,0%) |
| E3 — Blok SE, rata-rata 3 seed    |   92,47% |    92,35% | 96,41% | 94,19% | Tercapai (accuracy 101,6%, F1 101,0%) |
| E4 — beku 0 layer, rata-rata 3 seed |   92,90% |    92,28% | 96,75% | 94,45% | Tercapai (accuracy 102,0%, F1 101,3%) |
| E4 — beku 53 (baseline), rata-rata 3 seed |   92,68% |    94,38% | 93,93% | 94,14% | Tercapai (accuracy 101,8%, F1 101,0%) |
| E4 — beku 100 layer, rata-rata 3 seed |   89,48% |    88,06% | 96,75% | 92,07% | Tercapai (accuracy 98,3%, F1 98,7%) |
| E4 — beku 154 layer, rata-rata 3 seed |   86,06% |    82,74% | 98,21% | 89,80% | Mendekati (accuracy 94,5%), F1 tercapai (96,3%) |
| E5 — class weight, rata-rata 3 seed |   92,95% |    94,95% | 93,93% | 94,30% | Tercapai (accuracy 102,1%, F1 101,1%) |
| E5 — class weight (seed 42)       |   94,71% |    94,74% | 96,92% | 95,82% | Tercapai (accuracy 104,0%, F1 102,8%) |
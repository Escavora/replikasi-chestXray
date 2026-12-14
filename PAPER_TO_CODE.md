# Peta Paper ke Kode

Paper: Ihongbe dkk. (2024), <https://doi.org/10.1371/journal.pone.0308758>, studi kasus 1 (chest X-ray, deteksi pneumonia).

Tiga sumber yang dipetakan:

- **Paper**: teks paper, bagian 3.1 sampai 3.3.
- **Kode penulis**: notebook lampiran [S1 File](https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0308758.s001) (`Pneumonia_Detection_from_X_rays_with_XAI.ipynb`). Nomor sel dihitung dari 1.
- **Notebook kita**: [baseline/baseline_mobilenetv2.ipynb](baseline/baseline_mobilenetv2.ipynb). Ditunjuk dengan nomor bagian (§).

## 1. Ringkasan

| Bagian paper | Isi | Kode penulis | Notebook kita | Status |
|---|---|---|---|---|
| 3.1 | Dataset | sel 2–5 | §1 | selesai |
| 3.1, 3.2.2 | Pra-pemrosesan, input 224 × 224 | sel 17–18 | §4 | selesai |
| 3.2 | Model CNN pralatih | sel 22–23, 26 | §5 | selesai, dengan perbedaan arsitektur |
| 3.2.1 | Regularisasi L2, dropout | sel 22 | §5 | selesai |
| 3.2.1 | Optimizer dan loss (tidak disebut paper) | sel 27 | §5 | selesai |
| 3.2.1 | Early stopping | sel 20 | §6 | selesai |
| 3.2.2 | Scheduler `ReduceLROnPlateau` | sel 20 | §6 | selesai |
| 3.2.1 | Kurva loss latih dan validasi (Fig 1) | sel 31–32 | §6 | selesai |
| 3.2.1 | Accuracy, precision, recall, F1-score | sel 35–44 | §7 | selesai |
| 3.2.2 | Tabel 1 | sel 41–44 | §7, §8 | selesai |
| 3.2.2 | ROC dan AUC (Fig 3a) | sel 46–47 | §7 | selesai |
| 3.3.1 | Grad-CAM | sel 49–122 | tidak ada | tidak dikerjakan (XAI tidak wajib menurut dosen) |
| 3.3.2 | LIME | sel 123–276 | tidak ada | tidak dikerjakan (XAI tidak wajib menurut dosen) |
| 4 | User study | tidak ada | tidak ada | di luar cakupan |

## 2. Rincian per bagian

### 3.1 Dataset

> "This dataset contains 5,863 X-ray images (JPEG) from Guangzhou Women and Children's Medical Center, split across two categories—pneumonia/normal."

| | Kode penulis | Notebook kita |
|---|---|---|
| Sumber | Kaggle `paultimothymooney/chest-xray-pneumonia` (sel 2–5) | sama (§1) |
| Data latih | `train/`, 5.216 citra (1.341 normal, 3.875 pneumonia) | sama |
| Data uji | `test/`, 624 citra (234 normal, 390 pneumonia) | sama |
| Folder `val/` (16 citra) | tidak dipakai untuk pelatihan; dua citranya dipakai sebagai contoh tampilan (sel 11) | sama (§3) |

Paper menyebut 5.863 citra, tetapi jumlah filenya 5.856. Angka 5.863 kemungkinan berasal dari deskripsi dataset di Kaggle.

### 3.1, 3.2.2 Pra-pemrosesan dan input

> "In all experiments, Slice Size was fixed to 224 x 224 and ReduceLROnPlateau was used for the Scheduler."

| | Kode penulis (sel 17–18) | Notebook kita (§4) |
|---|---|---|
| Pemuat data | `ImageDataGenerator` + `flow_from_directory` | sama |
| Ukuran input | `target_size=(224, 224)`, interpolasi bawaan `nearest` | sama |
| Normalisasi | `preprocess_input` milik **MobileNetV1** | `preprocess_input` milik **MobileNetV2** |
| Augmentasi latih | `zoom_range=0.1`, `horizontal_flip=False` | sama |
| Batch | 32 | sama |
| Mode label | `class_mode='categorical'` (one-hot 2 kelas) | sama |
| Data validasi | `test/` (`shuffle=False`) | sama |

### 3.2 Model

> "we trained several CNN models, including VGG-19, ResNet-50, ResNet-101, DenseNet169 and MobileNetV2 on both datasets."

| | Kode penulis (sel 22–23, 26) | Notebook kita (§5) |
|---|---|---|
| Model dasar | `MobileNet` (**V1**), bobot ImageNet, `include_top=False` | `MobileNetV2`, bobot ImageNet, `include_top=False` |
| Jumlah layer model | 91 | 159 |
| Head | GAP → Dropout → Dense 256 (ReLU, L2, `he_normal`) → Dropout → Dense 2 softmax | sama |
| Layer dibekukan | `model.layers[:53]` (±58% layer) | `model.layers[:53]` (±33% layer) |
| Parameter dilatih | tidak tercatat (tanpa output) | 2.496.834 dari 2.586.434 |

Hanya MobileNetV2 yang direproduksi, karena model terbaik di Tabel 1.

### 3.2.1 Regularisasi

> "applying regularization techniques, specifically L2 regularization and dropout ... a dropout rate of 1^-0.5 was used in the MobileNetV2 and ResNet-101 models"

| | Kode penulis (sel 22) | Notebook kita (§5) |
|---|---|---|
| L2 | `kernel_regularizer='l2'` pada Dense 256 (faktor bawaan 0,01) | sama |
| Dropout | `Dropout(rate=1-0.5)` dua kali | sama |

"1^-0.5" di paper adalah salah ketik dari `1 - 0.5`, yaitu dropout 0,5.

### 3.2.1 Optimizer dan loss

Tidak disebut di teks paper.

| | Kode penulis (sel 27) | Notebook kita (§5) |
|---|---|---|
| Optimizer | `legacy.Adam(lr=0.001, beta_1=0.9, beta_2=0.999, decay=0.0001)` | sama (`learning_rate=` menggantikan argumen usang `lr=`) |
| Loss | `categorical_crossentropy` | sama |
| Metrik latih | `accuracy` | sama |

### 3.2.1 Early stopping, 3.2.2 scheduler, dan checkpoint

> "We also utilised early stopping in the models to stop training the model after its optimal number of iterations has been reached."

| | Kode penulis (sel 20–21, 29) | Notebook kita (§6) |
|---|---|---|
| `ReduceLROnPlateau` | `monitor='val_loss'`, `factor=0.2`, `patience=1`, `min_delta=0.0001` | sama |
| `EarlyStopping` | `monitor='val_loss'`, `patience=3`, `restore_best_weights=True` | sama |
| `ModelCheckpoint` | `weights.hdf5`, `monitor='val_loss'`, `save_best_only=True` | sama |
| Pelatihan | `fit_generator`, maksimal 20 epoch | `fit` (setara di Keras 2), maksimal 20 epoch |
| Langkah per epoch | `steps_per_epoch = 5216 // 32 = 163`, `validation_steps = 624 // 32 = 19` (608 citra) | sama |

Ketiga callback memantau `val_loss` dari test set. Artinya test set ikut menentukan epoch terbaik, penurunan learning rate, dan kapan pelatihan berhenti.

### 3.2.1 Metrik evaluasi

> "The evaluation measures used to measure their performance are accuracy, precision, recall, F-measure (F1 score)."

| | Kode penulis (sel 35–44) | Notebook kita (§7) |
|---|---|---|
| Data uji | 624 citra, dibaca ulang dengan `load_img` 224 × 224 + `preprocess_input` | sama |
| Prediksi | `argmax` probabilitas softmax | sama |
| Accuracy, F1 | `sklearn.metrics` | sama |
| Precision, recall | dihitung manual dari confusion matrix | sama |
| Confusion matrix | `mlxtend.plot_confusion_matrix` | sama |

### 3.2.2 Tabel 1, ROC, dan AUC

| Metrik | Paper (Tabel 1) | Notebook kita | Capaian |
|---|---|---|---|
| Accuracy | 91,03% | 94,55% | 103,9% |
| Precision | 88,13% | 95,18% | 108,0% |
| Recall | 98,97% | 96,15% | 97,2% |
| F1-score | 93,24% | 95,66% | 102,6% |

Hasil kami: seed 42, satu kali pelatihan, epoch terbaik 2 dari 5.

AUC (Fig 3a, 0,88): kode penulis menghitungnya dengan `roc_auc_score(y_true, y_pred)` dari **label tebakan**, bukan probabilitas (sel 47). Notebook kita mempertahankan cara itu agar sebanding (§7). Notebook kita juga menyimpan AUC dari probabilitas di `metrics.json` (§8).

## 3. Perbedaan dengan paper

| # | Hal | Paper / kode penulis | Notebook kita | Alasan |
|---|---|---|---|---|
| 1 | Arsitektur | Paper menulis MobileNetV2, kode penulis memakai MobileNetV1 | MobileNetV2 | Mengikuti teks paper; disetujui dosen |
| 2 | Porsi layer dibekukan | 53 dari 91 layer V1 (±58%) | 53 dari 159 layer V2 (±33%) | Angka 53 diambil apa adanya dari kode penulis |
| 3 | Seed | tidak ada | 42 | Agar urutan acak bisa diulang |
| 4 | Jumlah citra | Paper: 5.863 | 5.856 | Jumlah file yang tersedia di dataset |
| 5 | XAI | Grad-CAM dan LIME | tidak ada | Tidak wajib menurut dosen |
| 6 | Lingkungan | Jupyter lokal, CPU AMD Ryzen | Google Colab, GPU T4, TensorFlow 2.21 + `tf_keras` | Versi library dan perangkat berbeda |

## 4. Keterbatasan yang diwarisi dari kode penulis

Hal-hal berikut berasal dari kode penulis dan sengaja dipertahankan di baseline agar hasilnya sebanding dengan paper.

| # | Keterbatasan | Asal | Dampak | Penanganan kami |
|---|---|---|---|---|
| 1 | Test set dipakai juga sebagai data validasi | sel 17–20 | Epoch terbaik, penurunan learning rate, dan penghentian pelatihan ikut ditentukan data uji, sehingga hasil cenderung optimistis | Dipertahankan; disebut di bagian Keterbatasan laporan |
| 2 | Validasi per epoch hanya memakai 608 dari 624 citra (`624 // 32 = 19` langkah) | sel 29 | `val_loss` tidak dihitung dari seluruh data uji | Dipertahankan; evaluasi akhir tetap memakai 624 citra |
| 3 | Tidak ada seed dan hanya satu angka per model | seluruh notebook | Variasi antar-pelatihan tidak terlihat | Seed 42 ditetapkan; baseline dilatih ulang dengan seed 43 dan 44 (accuracy 92,74 ± 1,93%) |
| 4 | 53 layer dibekukan tanpa penjelasan | sel 22–26 | Angka ini untuk MobileNetV1; di MobileNetV2 porsinya turun dari ±58% menjadi ±33% | Dipertahankan; jumlah lain (0, 100, 154) diuji di E4 |
| 5 | Ketidakseimbangan kelas tidak ditangani (data latih 74,3% pneumonia) | sel 27, 29 | Model bisa condong ke kelas pneumonia | Dipertahankan; pembobotan kelas diuji di E5 |
| 6 | `ReduceLROnPlateau` dengan patience 1 dan `EarlyStopping` dengan patience 3 | sel 20 | Lonjakan `val_loss` di awal dapat menghentikan pelatihan terlalu dini, seperti terlihat di E2 dan E3 | Dipertahankan; patience dilonggarkan di E5 |
| 7 | AUC dihitung dari label tebakan, bukan probabilitas | sel 47 | Hanya mengukur satu ambang keputusan | Dipertahankan; AUC dari probabilitas dilaporkan sebagai tambahan (98,70%) |

Data latih dan data uji bawaan dataset juga berbeda komposisi: kelas normal 25,7% di `train/` dan 37,5% di `test/`.

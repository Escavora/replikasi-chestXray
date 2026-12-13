# E3: Blok Squeeze-and-Excitation (SE) dengan Evaluasi 3 Seed dan Ensemble

| | |
|---|---|
| PIC | Elfa Noviana Sari, 123140066 |
| Notebook | [E3.ipynb](E3.ipynb) |
| Hasil | [hasil/E3/](hasil/E3/) (dari `MyDrive/hasil/E3_se_3seed/`) dan [hasil/E3_tambahan/](hasil/E3_tambahan/) (dari `MyDrive/hasil/E3_se_freeze58/`), tanpa file model |
| Perubahan dari baseline | Blok SE disisipkan di antara MobileNetV2 dan head |

## Ringkasan

Blok SE ditambahkan ke model baseline, lalu model dilatih dengan tiga seed (42, 43, 44) karena satu run terbukti tidak stabil.

| Hasil | Accuracy | F1 |
|---|---:|---:|
| E3 ensemble 3 seed (hasil utama) | **94,71%** | **95,84%** |
| E3 rata-rata ± std (3 seed) | 92,47 ± 3,61% | 94,19 ± 2,49% |
| E3 tambahan: SE + 92 layer beku (seed 42) | 93,75% | 95,13% |
| Baseline seed 42 | 94,55% | 95,66% |
| Baseline rata-rata ± std (3 seed) | 92,74 ± 1,93% | 94,37 ± 1,32% |
| Paper | 91,03% | 93,24% |

- Ensemble mencapai 104% dari akurasi paper (**tercapai**).
- Dibanding rata-rata baseline 3 seed: ensemble lebih tinggi +1,98 poin, tetapi E3 rata-rata 3 seed setara (−0,27 poin). Karena per model SE tidak lebih baik dari baseline, kenaikan ensemble kemungkinan besar berasal dari penggabungan tiga model, bukan dari blok SE, sehingga blok SE **belum terbukti** meningkatkan kinerja.
- E3 tambahan (lebih banyak layer beku, 1 run) setara dengan baseline seed 42 (−0,80 poin).
- Temuan utama: protokol pelatihan penulis tidak stabil, dan ensemble menstabilkan prediksi.

## 1. Latar Belakang dan Hipotesis

Fırat & Üzen (2024) menambahkan blok SE ke MobileNetV2 (MSENet) dan melaporkan kenaikan akurasi dari 97,78% menjadi 98,81% pada dataset yang sama.

Blok SE adalah *channel attention* (Fırat & Üzen, 2024): jaringan belajar memberi bobot 0–1 pada setiap channel peta fitur. Channel yang relevan, misalnya pola opasitas paru, diperkuat, sedangkan channel yang kurang berguna diredam.

**Hipotesis:** dengan blok SE, akurasi dan F1 pada test set naik dibanding baseline.

**Varian tambahan (SE + 92 layer beku).** Kode penulis membekukan 53 dari 91 layer MobileNetV1 (±58%), sedangkan baseline kita membekukan 53 dari 159 layer MobileNetV2 (±33%). Akurasi latih model SE mencapai 99,2–99,8%, tanda overfitting (lihat 5.5). Membekukan 92 layer mengembalikan porsi pembekuan ke ±58% dan mengurangi jumlah parameter yang dilatih.

**Hipotesis tambahan:** dengan 92 layer beku, overfitting berkurang sehingga akurasi dan F1 pada test set naik dibanding baseline.

## 2. Rancangan Eksperimen

### 2.1 Perubahan model

![Arsitektur E3: MobileNetV2 + blok SE, dievaluasi dengan 3 seed dan ensemble](diagram/arsitektur_E3.png)

| | Baseline | E3 |
|---|---|---|
| Arsitektur | MobileNetV2 → GAP → Dropout 0,5 → Dense 256 → Dropout 0,5 → Softmax | MobileNetV2 → **Blok SE** → GAP → Dropout 0,5 → Dense 256 → Dropout 0,5 → Softmax |
| Parameter total | 2.586.434 | 2.792.594 (+206.160) |
| Lainnya | 53 layer beku, Adam lr 0,001, batch 32, callback penulis | sama |

### 2.2 Cara kerja blok SE

Input blok SE adalah peta fitur keluaran MobileNetV2 berukuran 7 × 7 × 1280.

| Tahap | Operasi | Ukuran |
|---|---|---|
| 1. Squeeze | Global Average Pooling: setiap channel diringkas menjadi satu angka | 7×7×1280 → 1280 |
| 2. Excitation | Dense 80 (ReLU) → Dense 1280 (sigmoid): bobot 0–1 untuk setiap channel | 1280 → 80 → 1280 |
| 3. Scale | Setiap channel peta fitur dikalikan bobotnya | 7×7×1280 |

Rasio reduksi 16 mengikuti nilai bawaan Hu dkk. (2018), karena Fırat & Üzen tidak menyebutkan rasionya.

### 2.3 Protokol evaluasi

Dua run SE dengan kode dan seed yang sama memberi akurasi **94,55%** dan **93,43%**. Satu run tidak cukup untuk menyimpulkan efek blok SE, sehingga:

1. Model dilatih tiga kali dengan seed 42, 43, dan 44.
2. Dilaporkan hasil tiap seed serta rata-rata ± simpangan baku. Baseline pembanding juga 3 seed: seed 42 dari [baseline/hasil/](../../baseline/hasil/), seed 43 dan 44 dari [E2/hasil/](../E2/hasil/).
3. **Ensemble:** probabilitas softmax ketiga model dirata-rata, lalu kelas ditentukan dengan argmax (ambang 0,5).

### 2.4 Perbedaan dengan Fırat & Üzen (2024)

| Aspek | Fırat & Üzen | E3 |
|---|---|---|
| Pembagian data | Acak 80/10/10 | Split bawaan Kaggle (test 624 citra) |
| Head | GAP → BatchNorm → Softmax | Head baseline Ihongbe |
| Letak SE | Setelah GAP | Sebelum GAP |
| Batch / epoch | 128 / 100 | 32 / maksimal 20 (early stopping) |
| Jumlah run | 1 | 3 seed + ensemble |

Perbedaan ini disengaja agar hanya blok SE yang berubah dari baseline. Letak SE sebelum atau setelah GAP menghasilkan keluaran yang identik, karena GAP(X·s) = GAP(X)·s.

## 3. Cara Menjalankan

1. Buka `eksperimen/E3/E3.ipynb` di Google Colab (File → Open notebook → GitHub).
2. **Runtime → Change runtime type → T4 GPU**.
3. Isi kredensial Kaggle: upload `kaggle.json`, atau tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di menu Secrets.
4. **Runtime → Run all** (±45 menit untuk tiga seed). Hasil tersimpan di `MyDrive/hasil/E3_se_3seed/`.
5. Salin berkas JSON, CSV, TXT, dan PNG ke folder `hasil/E3/`. File model `.keras` tetap di Drive.

## 4. Hasil

### 4.1 Metrik test set (624 citra)

| Model | Accuracy | Precision | Recall | F1 | AUC (prob) | FP / FN | Epoch terbaik |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper (Ihongbe dkk., 2024) | 91,03% | 88,13% | 98,97% | 93,24% | - | - | - |
| Baseline seed 42 | 94,55% | 95,18% | 96,15% | 95,66% | 98,70% | 19 / 15 | 2 dari 5 |
| Baseline seed 43 | 90,71% | 87,56% | 99,23% | 93,03% | 98,48% | 55 / 3 | 6 dari 9 |
| Baseline seed 44 | 92,95% | 93,47% | 95,38% | 94,42% | 97,66% | 26 / 18 | 3 dari 6 |
| Baseline rata-rata ± std | 92,74 ± 1,93% | 92,07 ± 4,00% | 96,92 ± 2,04% | 94,37 ± 1,32% | 98,28 ± 0,55% | - | - |
| SE seed 42 | 88,30% | 85,14% | 98,46% | 91,32% | 95,36% | 67 / 6 | 1 dari 4 |
| SE seed 43 | 94,71% | 97,86% | 93,59% | 95,67% | 98,65% | 8 / 25 | 5 dari 8 |
| SE seed 44 | 94,39% | 94,04% | 97,18% | 95,59% | 98,31% | 24 / 11 | 5 dari 8 |
| SE rata-rata ± std | 92,47 ± 3,61% | 92,35 ± 6,52% | 96,41 ± 2,53% | 94,19 ± 2,49% | 97,44 ± 1,81% | - | - |
| **SE ensemble** | **94,71%** | **94,29%** | **97,44%** | **95,84%** | **98,50%** | **23 / 10** | - |
| SE + 92 layer beku (seed 42, 1 run; [E3_tambahan](E3_tambahan.ipynb)) | 93,75% | 92,70% | 97,69% | 95,13% | 98,11% | 30 / 9 | 7 dari 10 |
| Selisih ensemble vs baseline (seed 42) | +0,16 | −0,88 | +1,28 | +0,18 | −0,20 | - | - |
| Selisih ensemble vs baseline (rata-rata) | +1,98 | +2,23 | +0,51 | +1,47 | +0,22 | - | - |
| Selisih SE vs baseline (rata-rata) | −0,27 | +0,28 | −0,51 | −0,18 | −0,84 | - | - |
| Selisih E3 tambahan vs baseline (seed 42) | −0,80 | −2,48 | +1,54 | −0,53 | −0,59 | - | - |

Capaian terhadap paper: ensemble accuracy 104,04%, precision 106,99%, recall 98,45%, F1 102,79%; E3 tambahan accuracy 102,99%, precision 105,19%, recall 98,71%, F1 102,03%. Satu citra uji bernilai 0,16 poin; selisih di bawah 1 poin (±6 citra) belum boleh disebut perbaikan.

### 4.2 Metrik per kelas (ensemble)

| Kelas | Precision | Recall | F1 | Jumlah |
|---|---:|---:|---:|---:|
| NORMAL | 95,48% | 90,17% | 92,75% | 234 |
| PNEUMONIA | 94,29% | 97,44% | 95,84% | 390 |

### 4.3 Kurva pelatihan dan confusion matrix

**E3 (3 seed):** kurva val_loss dan val_accuracy tiga seed.

![Kurva val_loss dan val_accuracy tiga seed](hasil/E3/kurva_3seed.png)

**E3 tambahan (SE + 92 layer beku, seed 42):** kurva loss dan akurasi latih serta validasi.

![Kurva latih E3 tambahan](hasil/E3_tambahan/kurva_latih.png)

**Confusion matrix:**

| E3 ensemble (FP 23 / FN 10) | E3 tambahan (FP 30 / FN 9) |
|:---:|:---:|
| <img src="hasil/E3/confusion_matrix_ensemble.png" alt="Confusion matrix ensemble" width="300"> | <img src="hasil/E3_tambahan/confusion_matrix.png" alt="Confusion matrix E3 tambahan" width="300"> |

## 5. Analisis

### 5.1 Pengaruh blok SE

Ensemble SE memberi hasil tertinggi di antara semua eksperimen, tetapi selisihnya dengan baseline seed 42 hanya satu citra. Perbandingan yang setara, rata-rata 3 seed lawan rata-rata 3 seed, juga tidak menunjukkan perbedaan: 92,47% lawan 92,74% (−0,27 poin). Dengan simpangan baku 3,61 poin (SE) dan 1,93 poin (baseline), selisih sekecil itu belum bisa dibedakan dari variasi antar-run. Selisih ensemble terhadap rata-rata baseline (+1,98 poin) lebih besar, tetapi tidak adil karena ensemble menggabungkan tiga model, sedangkan baseline tidak di-ensemble. **Hipotesis tidak terbukti.**

Kenaikan besar pada Fırat & Üzen tidak terulang karena:

- **Pembagian data berbeda.** Split acak membuat data latih dan uji berdistribusi sama. Test set bawaan Kaggle berbeda distribusi: NORMAL 37,5% di test, 26% di data latih.
- **Fitur sudah cukup baik.** AUC baseline sudah 98,70%, sehingga blok SE, yang memperbaiki representasi fitur, tidak banyak menambah.
- **Kenaikan di paper berasal dari satu run.** Selisih 1,03 poin setara sekitar 6 citra dari 586 citra uji.

### 5.2 Ketidakstabilan protokol pelatihan

Seed 42 dengan kode yang sama memberi akurasi 94,55%, 93,43%, dan 88,30% pada tiga kali pelatihan. Polanya terlihat pada history:

| Seed | val_loss per epoch | Akibat |
|---|---|---|
| 42 | 1,28 → **2,45** → 1,48 → 1,54 | lr dipotong dua kali, berhenti di epoch 4, memakai bobot epoch 1 |
| 43 | 1,43 → 0,44 → 0,66 → 0,40 → **0,36** → … | stabil, terbaik di epoch 5 |
| 44 | 0,63 → **6,08** → 1,71 → 0,48 → **0,34** → … | melonjak, lalu pulih di epoch 5 |

Penyebabnya adalah kombinasi callback dari kode penulis: `ReduceLROnPlateau` dengan patience 1 memotong learning rate lima kali lipat setiap kali val_loss tidak membaik, dan `EarlyStopping` dengan patience 3 menghentikan pelatihan sebelum model pulih. Ketiga callback memantau val_loss dari test set. Paper hanya menyebut "ReduceLROnPlateau" tanpa nilai patience.

### 5.3 Mengapa ensemble efektif

Kesalahan antar-seed berlawanan arah: seed 42 condong ke PNEUMONIA (FP 67), seed 43 condong ke NORMAL (FN 25). Merata-ratakan probabilitas beberapa model yang dilatih dengan inisialisasi berbeda (Lakshminarayanan dkk., 2017) menetralkan bias tersebut, sehingga ensemble tetap mencapai 94,71% meskipun seed 42 gagal.

| Jumlah model yang benar | 3 | 2 | 1 | 0 |
|---|---:|---:|---:|---:|
| Jumlah citra | 529 | 61 | 22 | 12 |

Sebanyak 12 citra salah diprediksi oleh ketiga model; citra ini kemungkinan memang sulit atau ambigu.

### 5.4 Ambang keputusan

AUC dari probabilitas tetap tinggi di semua seed (95,36–98,65%). Analisis ambang pada ensemble menunjukkan ambang optimal 0,69 hanya menaikkan akurasi 0,8 poin (94,71% → 95,51%). Ambang ini **tidak dipakai** sebagai hasil karena dipilih dari test set. Seed 42 tidak melampaui 92,31% pada ambang apa pun, karena probabilitasnya sudah jenuh mendekati 1. Jadi kesalahan utama berasal dari pelatihan yang tidak stabil, bukan dari ambang.

### 5.5 Overfitting

Akurasi latih mencapai 99,2–99,8%, sedangkan akurasi validasi turun setelah epoch terbaik (seed 43: 94,6% → 88,7%). Sebagian selisih ini disebabkan perbedaan distribusi antara data latih dan test.

### 5.6 Varian tambahan: SE + 92 layer beku

Membekukan 92 layer hanya mengurangi parameter yang dilatih sebesar 7,7% (2.702.994 → 2.493.778), karena sebagian besar parameter ada di layer akhir dan head yang tetap dilatih. Overfitting tidak berkurang: akurasi latih tetap mencapai 99,6%, dan val_loss naik lagi setelah epoch terbaik (0,31 di epoch 7 → 0,53 di epoch 10). Hasil uji 93,75% (F1 95,13%) lebih rendah 0,80 poin dari baseline seed 42, atau sekitar lima citra. **Hipotesis tambahan tidak terbukti.**

## 6. Eksperimen Pendukung

Varian berikut dijalankan untuk memahami hasil E3. Semuanya memakai model SE yang sama dan hanya mengubah satu hal.

| Varian | Tujuan | Hasil | Kesimpulan |
|---|---|---|---|
| SE run 1 dan run 2 (seed 42, kode sama) | Mengulang hasil | 94,55% dan 93,43% | Satu run tidak dapat diulang; dasar evaluasi 3 seed |
| SE + 92 layer beku (1 run) | Mengurangi overfitting | 93,75%, F1 95,13% | Hipotesis tidak terbukti; setara baseline (−0,80 poin), parameter terbesar ada di layer akhir yang tetap dilatih (lihat 5.6) |

## 7. Kesimpulan

1. Ensemble 3 seed model SE mencapai akurasi 94,71% dan F1 95,84%, melampaui paper (91,03% / 93,24%).
2. Blok SE belum terbukti meningkatkan kinerja dibanding baseline, karena selisihnya lebih kecil dari variasi antar-seed.
3. Protokol pelatihan penulis tidak stabil: hasil satu run dapat berkisar 88,3–94,6% dengan kode yang sama.
4. Ensemble menstabilkan prediksi karena kesalahan antar-seed saling menetralkan.
5. Membekukan 92 layer tidak mengurangi overfitting dan tidak meningkatkan kinerja (93,75%, −0,80 poin dari baseline seed 42).

## 8. Keterbatasan

- Validasi memakai test set (mengikuti kode penulis), sehingga pemilihan epoch dan penurunan learning rate ikut dipengaruhi test set.
- Hanya tiga seed; estimasi simpangan baku masih kasar.
- Pelatihan di GPU tidak sepenuhnya deterministik, sehingga seed yang sama dapat memberi hasil berbeda.
- Rasio reduksi SE tidak diablasi.

## Berkas Hasil

| Berkas | Isi |
|---|---|
| **`hasil/E3/`** | **E3 utama: 3 seed + ensemble ([E3.ipynb](E3.ipynb))** |
| `hasil_E3_se_3seed.json` | Pengaturan, hasil tiap seed, rata-rata, std, ensemble, metrik per kelas, capaian terhadap paper |
| `history_E3_se_3seed_seed{42,43,44}.csv` | Loss, akurasi, learning rate, dan durasi per epoch |
| `classification_report_E3_se_3seed_ensemble.txt` | Laporan klasifikasi ensemble |
| `prediksi_test_E3_se_3seed.csv` | Probabilitas PNEUMONIA tiap citra uji dari ketiga seed dan ensemble |
| `kurva_3seed.png`, `confusion_matrix_ensemble.png` | Gambar untuk laporan |
| **`hasil/E3_tambahan/`** | **Varian SE + 92 layer beku ([E3_tambahan.ipynb](E3_tambahan.ipynb))** |
| `hasil_E3_se_freeze58.json` | Pengaturan, jalannya pelatihan, hasil uji, metrik per kelas, capaian terhadap paper |
| `history_E3_se_freeze58.csv` | Loss, akurasi, learning rate, dan durasi per epoch |
| `classification_report_E3_se_freeze58.txt` | Laporan klasifikasi |
| `kurva_latih.png`, `confusion_matrix.png`, `roc.png` | Kurva pelatihan, confusion matrix, dan ROC |

## Rujukan

- Fırat, H., & Üzen, H. (2024). Detection of pneumonia using a hybrid approach consisting of MobileNetV2 and Squeeze-and-Excitation network. *Türk Doğa ve Fen Dergisi*, 13(1), 54–61. <https://doi.org/10.46810/tdfd.1363218>
- Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 7132–7141). <https://doi.org/10.1109/CVPR.2018.00745> (akses terbuka: <https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html>)
- Ihongbe, I. E., Fouad, S., Mahmoud, T. F., Rajasekaran, A., & Bhatia, B. (2024). Evaluating explainable artificial intelligence (XAI) techniques in chest radiology imaging through a human-centered lens. *PLOS ONE*, 19(10), e0308758. <https://doi.org/10.1371/journal.pone.0308758>
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *Advances in Neural Information Processing Systems*, 30.

# E2: Augmentasi Geometrik dan Kecerahan untuk Mengurangi Overfitting

|                         |                                                                                           |
| ----------------------- | ----------------------------------------------------------------------------------------- |
| PIC                     | Mohd.Musyaffa Alief Athallah, 123140184                                                   |
| Notebook                | [E2.ipynb](E2.ipynb)                                                                      |
| Hasil                   | [hasil/](hasil/) (disalin dari `MyDrive/hasil/E2/<VARIAN>_seed<SEED>/`, tanpa file model) |
| Perubahan dari baseline | Augmentasi data latih ditambah rotasi, geser, dan kecerahan                               |

## Ringkasan

Augmentasi data latih diperkaya dengan rotasi, geser, dan kecerahan dalam dua tingkat kekuatan (E2a ringan, E2b sedang). Varian terbaik, E2b, lalu dievaluasi dengan tiga seed (42, 43, 44) bersama baseline.

<div align="center">

| Hasil                             |      Accuracy |            F1 |
| --------------------------------- | ------------: | ------------: |
| E2b seed 42 (hasil utama)         |        93,59% |        95,04% |
| E2b rata-rata ± std (3 seed)      | 88,84 ± 7,42% | 90,27 ± 7,51% |
| Baseline seed 42                  |        94,55% |        95,66% |
| Baseline rata-rata ± std (3 seed) | 92,74 ± 1,93% | 94,37 ± 1,32% |
| Paper                             |        91,03% |        93,24% |

</div>

- E2b seed 42 mencapai 102,8% dari akurasi paper (**tercapai**), tetapi setara dengan baseline (−0,96 poin).
- Pada rata-rata 3 seed, E2b lebih rendah dan jauh kurang stabil dari baseline. Augmentasi yang lebih bervariasi **tidak terbukti** meningkatkan kinerja.
- Temuan utama: pelatihan berhenti terlalu dini saat val_loss masih bergejolak, dan model mudah salah menebak citra normal ketika citra uji sedikit diputar, digeser, atau di-zoom, termasuk baseline.

## 1. Latar Belakang dan Hipotesis

Augmentasi data adalah cara umum untuk mengurangi overfitting ketika data latih terbatas (Shorten & Khoshgoftaar, 2019). Baseline hanya memakai zoom 0,1, dan riwayat pelatihannya menunjukkan overfitting:

<div align="center">

| Epoch baseline | Akurasi latih | Akurasi validasi | val_loss |
| -------------- | ------------: | ---------------: | -------: |
| 2 (terbaik)    |         97,3% |            94,6% |     0,31 |
| 5 (terakhir)   |         99,5% |            87,2% |     0,70 |

</div>

Variasi yang ditambahkan dipilih agar tetap realistis untuk rontgen dada: posisi pasien sedikit miring atau bergeser, dan paparan sinar-X yang berbeda.

**Hipotesis:** augmentasi yang lebih bervariasi mengurangi overfitting dan menurunkan false positive (baseline: 19 citra normal ditebak pneumonia), sehingga accuracy dan precision naik.

## 2. Rancangan Eksperimen

### 2.1 Perubahan augmentasi

![Alur E2: augmentasi data latih, contoh tiap augmentasi, dan evaluasi 3 seed](diagram/alur_E2.png)

Arsitektur model sama dengan baseline; yang berubah hanya augmentasi data latih. Contoh tiap augmentasi pada (b) dibuat dengan nilai batas E2b, sedangkan gabungan acak diambil dari keluaran notebook. Citra: Kermany dkk. (2018), CC BY 4.0. Sumber diagram: [alur_E2.drawio](diagram/alur_E2.drawio).

| Parameter                                 | Baseline                                                              | E2a (ringan) | E2b (sedang) |
| ----------------------------------------- | --------------------------------------------------------------------- | ------------ | ------------ |
| `zoom_range`                              | 0,1                                                                   | 0,1          | 0,1          |
| `rotation_range`                          | –                                                                     | 5            | 10           |
| `width_shift_range`, `height_shift_range` | –                                                                     | 0,05         | 0,1          |
| `brightness_range`                        | –                                                                     | (0,95; 1,05) | (0,9; 1,1)   |
| `horizontal_flip`                         | `False`                                                               | `False`      | `False`      |
| Lainnya                                   | MobileNetV2, 53 layer beku, Adam lr 0,001, batch 32, callback penulis | sama         | sama         |

Augmentasi hanya untuk data latih; data uji tidak diubah. Dua tingkat kekuatan (ablasi) dipakai untuk melihat arah pengaruhnya.

### 2.2 Augmentasi yang sengaja tidak dipakai

| Augmentasi             | Alasan                                                 |
| ---------------------- | ------------------------------------------------------ |
| Flip horizontal        | Jantung pindah ke sisi kanan, tidak mirip rontgen asli |
| Flip vertikal          | Citra terbalik                                         |
| Rotasi besar dan shear | Mengubah bentuk anatomi paru                           |

### 2.3 Protokol evaluasi

1. **Hasil utama:** E2a dan E2b dengan seed 42 dan pembagian data baseline, sesuai aturan kelompok.
2. **Evaluasi 3 seed:** E2a dijalankan dua kali dengan seed 42 dan hasilnya berbeda (93,75% dan 93,43%), sehingga satu run tidak cukup. Baseline dan E2b dilatih dengan seed 42, 43, dan 44 memakai notebook yang sama (`VARIAN = 'baseline'` atau `'E2b'`), lalu dilaporkan rata-rata ± simpangan baku. Baseline seed 42 memakai hasil di [baseline/hasil/](../../baseline/hasil/).
3. **Test-Time Augmentation (TTA):** setiap citra uji diprediksi 1 kali tanpa augmentasi dan 5 kali dengan augmentasi ringan (setara E2a), lalu probabilitasnya dirata-rata. Ditambah **diagnosis TTA**: setiap jenis augmentasi diuji sendiri, ditambah kontrol tanpa augmentasi untuk memastikan kode TTA-nya benar. TTA dilaporkan terpisah, bukan angka utama.

## 3. Cara Menjalankan

1. Buka `eksperimen/E2/E2.ipynb` di Google Colab (File → Open notebook → GitHub).
2. **Runtime → Change runtime type → T4 GPU**.
3. Isi kredensial Kaggle: upload `kaggle.json`, atau tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di menu Secrets.
4. Di sel import, pilih `VARIAN` (`'baseline'`, `'E2a'`, atau `'E2b'`) dan `SEED` (42, 43, atau 44).
5. **Runtime → Run all** (±35 menit untuk E2a/E2b, ±15 menit untuk baseline). Hasil tersimpan di `MyDrive/hasil/E2/<VARIAN>_seed<SEED>/`.
6. Salin berkas JSON, CSV, dan PNG ke `hasil/<VARIAN>_seed<SEED>/`. File model `.keras` tetap di Drive.

Run yang dibutuhkan: `E2a_seed42`, `E2b_seed42`, `E2b_seed43`, `E2b_seed44`, `baseline_seed43`, `baseline_seed44`.

## 4. Hasil

### 4.1 Metrik test set (624 citra)

| Model                               |      Accuracy |     Precision |         Recall |            F1 |    AUC (prob) |    FP / FN | Epoch terbaik |
| ----------------------------------- | ------------: | ------------: | -------------: | ------------: | ------------: | ---------: | ------------: |
| Paper (Ihongbe dkk.)                |        91,03% |        88,13% |         98,97% |        93,24% |             - |          - |             - |
| Baseline seed 42                    |        94,55% |        95,18% |         96,15% |        95,66% |        98,70% |    19 / 15 |      2 dari 5 |
| Baseline seed 43                    |        90,71% |        87,56% |         99,23% |        93,03% |        98,48% |     55 / 3 |      6 dari 9 |
| Baseline seed 44                    |        92,95% |        93,47% |         95,38% |        94,42% |        97,66% |    26 / 18 |      3 dari 6 |
| Baseline rata-rata ± std            | 92,74 ± 1,93% | 92,07 ± 4,00% |  96,92 ± 2,04% | 94,37 ± 1,32% | 98,28 ± 0,55% |          - |             - |
| E2a seed 42                         |        93,43% |        94,63% |         94,87% |        94,75% |        98,40% |    21 / 20 |     9 dari 12 |
| **E2b seed 42**                     |    **93,59%** |    **92,07%** |     **98,21%** |    **95,04%** |    **98,58%** | **33 / 7** |    10 dari 13 |
| E2b seed 43                         |        80,29% |        97,85% |         70,00% |        81,61% |        97,16% |    6 / 117 |      2 dari 5 |
| E2b seed 44                         |        92,63% |        93,22% |         95,13% |        94,16% |        96,90% |    27 / 19 |      1 dari 4 |
| E2b rata-rata ± std                 | 88,84 ± 7,42% | 94,38 ± 3,06% | 87,78 ± 15,47% | 90,27 ± 7,51% | 97,55 ± 0,91% |          - |             - |
| Selisih E2b vs baseline (seed 42)   |         −0,96 |         −3,11 |          +2,06 |         −0,62 |         −0,12 |          - |             - |
| Selisih E2b vs baseline (rata-rata) |         −3,90 |         +2,31 |          −9,15 |         −4,10 |         −0,73 |          - |             - |

Capaian terhadap paper: E2b seed 42 accuracy 102,81%, precision 104,47%, recall 99,23%, F1 101,93%; E2b rata-rata 3 seed accuracy 97,59%, precision 107,09%, recall 88,69%, F1 96,81%. Satu citra uji bernilai 0,16 poin; selisih di bawah 1 poin (±6 citra) belum boleh disebut perbaikan.

E2b dipilih sebagai varian terbaik pada seed 42: F1 dan recall lebih tinggi dari E2a, dan val_loss terbaik paling rendah (baseline 0,309; E2a 0,261; E2b 0,244).

### 4.2 Metrik per kelas (E2b seed 42)

<div align="center">

| Kelas     | Precision | Recall |     F1 | Jumlah |
| --------- | --------: | -----: | -----: | -----: |
| NORMAL    |    96,63% | 85,90% | 90,95% |    234 |
| PNEUMONIA |    92,07% | 98,21% | 95,04% |    390 |

</div>

### 4.3 Test-Time Augmentation

<div align="center">

| Model                 | Accuracy | Precision | Recall |     F1 | FP / FN |
| --------------------- | -------: | --------: | -----: | -----: | ------: |
| E2a seed 42 tanpa TTA |   93,43% |    94,63% | 94,87% | 94,75% | 21 / 20 |
| E2a seed 42 + TTA     |   89,26% |    85,34% |   100% | 92,09% |  67 / 0 |
| E2b seed 42 tanpa TTA |   93,59% |    92,07% | 98,21% | 95,04% |  33 / 7 |
| E2b seed 42 + TTA     |   85,26% |    80,91% |   100% | 89,45% |  92 / 0 |

</div>

Diagnosis TTA: jumlah FP saat citra uji diaugmentasi satu kali per jenis augmentasi.

<div align="center">

| Model            | Kontrol | Kecerahan | Rotasi 5° | Geser 0,05 | Zoom 0,1 |
| ---------------- | ------: | --------: | --------: | ---------: | -------: |
| Baseline seed 43 |      55 |        54 |        98 |        107 |      103 |
| Baseline seed 44 |      26 |        24 |        64 |         73 |       71 |
| E2b seed 42      |      33 |        33 |        87 |         90 |      107 |
| E2b seed 43      |       6 |         6 |        25 |         32 |       32 |
| E2b seed 44      |      27 |        28 |        56 |         59 |       58 |

</div>

### 4.4 Kurva pelatihan dan contoh augmentasi

![val_loss dan val_accuracy baseline dan E2b untuk tiga seed](hasil/kurva_3seed.png)

![Contoh augmentasi E2b pada satu citra latih](hasil/E2b_seed42/contoh_augmentasi_E2b.png)

## 5. Analisis

### 5.1 Pengaruh augmentasi

Pada seed 42, E2b setara dengan baseline (accuracy −0,96 poin, F1 −0,62 poin). Pada rata-rata 3 seed, E2b lebih rendah (accuracy 88,84% vs 92,74%) dan jauh kurang stabil (simpangan baku 7,42 vs 1,93 poin). **Hipotesis tidak terbukti.**

Hal-hal yang terlihat pada seed 42 tidak bertahan pada seed lain:

| Pengamatan pada seed 42                                         | Pada 3 seed                                                                                                      |
| --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| val_loss terbaik E2b (0,244) lebih rendah dari baseline (0,309) | val_loss terbaik E2b seed 43 dan 44 justru 1,41 dan 0,75                                                         |
| Recall E2b naik 2,06 poin (FN 15 → 7)                           | Recall rata-rata E2b turun 9,15 poin                                                                             |
| FP diharapkan turun                                             | Seed 42: FP naik (19 → 33). Rata-rata FP memang lebih rendah (22 vs 33), tetapi karena seed 43 condong ke NORMAL |

Baseline seed 42 ternyata seed terbaik dari tiga seed baseline (94,55% vs rata-rata 92,74%). Angka ini dipakai seluruh kelompok sebagai acuan, sehingga perbandingan satu seed terhadapnya cenderung merugikan eksperimen.

### 5.2 Ketidakstabilan protokol pelatihan

<div align="center">

| Run              | val_loss per epoch                                   | Akibat                                                   |
| ---------------- | ---------------------------------------------------- | -------------------------------------------------------- |
| E2b seed 42      | 2,40 → 1,56 → 1,60 → **2,59** → 1,14 → … → **0,244** | lr dipotong, val_loss terus membaik, terbaik di epoch 10 |
| E2b seed 43      | 2,96 → **1,41** → 5,97 → 4,44 → 2,03                 | berhenti di epoch 5, memakai bobot epoch 2               |
| E2b seed 44      | **0,75** → 11,34 → 7,86 → 4,47                       | berhenti di epoch 4, memakai bobot epoch 1               |
| Baseline seed 43 | 2,20 → 4,05 → 1,05 → 0,69 → 0,85 → **0,64** → …      | melonjak, lalu pulih                                     |

</div>

Penyebabnya adalah kombinasi callback dari kode penulis: learning rate awal 0,001 membuat val_loss di epoch-epoch awal naik-turun tajam, `ReduceLROnPlateau` (patience 1) memotong learning rate lima kali lipat, dan `EarlyStopping` (patience 3) menghentikan pelatihan sebelum model pulih. Augmentasi yang lebih kuat membuat fase awal ini lebih bergejolak, sehingga peluang terhenti di bobot yang buruk lebih besar. Baseline juga bergejolak, tetapi lebih ringan.

### 5.3 Ambang keputusan

AUC dari probabilitas hampir sama (baseline 98,28%, E2b 97,55%). E2b seed 43 punya AUC 97,16% walaupun accuracy-nya 80,29%: model masih bisa memisahkan kelas, tetapi probabilitasnya condong ke NORMAL sehingga 117 pneumonia terlewat pada ambang 0,5. Kesalahan utama berasal dari bobot yang dipilih saat pelatihan terhenti, bukan dari kemampuan model memisahkan kelas.

### 5.4 Prediksi berubah saat citra uji diputar, digeser, atau di-zoom

Kelima model yang diuji, termasuk baseline yang hanya dilatih dengan zoom, mulai salah menebak citra normal sebagai pneumonia ketika citra uji sedikit diputar, digeser, atau di-zoom: jumlah FP naik 2–5 kali lipat. Mengubah kecerahan tidak berpengaruh. Hasil kontrol (citra tanpa augmentasi) selalu sama dengan hasil tanpa TTA, jadi kode TTA-nya benar. Karena baseline juga mengalaminya, masalah ini tidak disebabkan oleh augmentasi E2.

Dugaan penyebab (belum diuji):

- Saat citra diputar, digeser, atau di-zoom, nilai piksel dihitung ulang dari piksel di sekitarnya, sehingga citra menjadi sedikit buram. Saat digeser, bagian tepi yang kosong diisi dengan mengulang piksel paling pinggir (`fill_mode='nearest'`), sehingga muncul garis-garis di tepi citra (terlihat pada contoh augmentasi di atas). Paru normal yang agak buram bisa terlihat mirip paru pneumonia yang tampak berkabut.
- Citra NORMAL di test set mungkin berbeda dari citra NORMAL di data latih, sehingga tebakan model untuk kelas ini mudah berubah.

Akibatnya, TTA justru menurunkan hasil model yang sudah bagus (E2b seed 42: 93,59% → 85,26%). Pada E2b seed 43, TTA malah menaikkan accuracy (80,29% → 91,35%). Model ini sebelumnya terlalu sering menebak NORMAL, dan TTA kebetulan menggeser tebakannya ke arah pneumonia. Ini kebetulan, bukan perbaikan yang bisa diandalkan.

### 5.5 Overfitting

Akurasi latih E2a dan E2b tetap mencapai 99,4–99,6%, hampir sama dengan baseline (99,5%). Augmentasi yang lebih kuat tidak mencegah model menghafal data latih; yang berubah hanya lamanya pelatihan (12–13 epoch pada seed 42, baseline 5 epoch).

## 6. Eksperimen Pendukung

| Varian                                   | Tujuan                        | Hasil                                                          | Kesimpulan                                                                                             |
| ---------------------------------------- | ----------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| E2a run 1 dan run 2 (seed 42, kode sama) | Mengulang hasil               | 93,75% dan 93,43%                                              | Satu run tidak dapat diulang persis; dasar evaluasi 3 seed                                             |
| E2a ringan vs E2b sedang (seed 42)       | Ablasi kekuatan augmentasi    | E2a 93,43% / F1 94,75%; E2b 93,59% / F1 95,04%                 | Selisih di bawah 1 poin; val_loss terbaik turun seiring kekuatan augmentasi, tetapi hanya pada seed 42 |
| TTA (1 asli + 5 augmentasi ringan)       | Menstabilkan prediksi         | E2a dan E2b turun 4–8 poin; FN menjadi 0                       | TTA geometrik tidak cocok untuk model ini                                                              |
| Diagnosis TTA per jenis augmentasi       | Mencari penyebab TTA memburuk | Rotasi/geser/zoom menaikkan FP 2–5 kali lipat; kecerahan tidak | Model, termasuk baseline, mudah salah ketika citra uji sedikit diputar, digeser, atau di-zoom          |

## 7. Kesimpulan

1. E2b seed 42 mencapai akurasi 93,59% dan F1 95,04%, melampaui paper (91,03% / 93,24%), tetapi setara dengan baseline.
2. Augmentasi yang lebih bervariasi tidak terbukti meningkatkan kinerja: pada rata-rata 3 seed, E2b lebih rendah dan jauh kurang stabil dari baseline.
3. Protokol pelatihan penulis tidak stabil: early stopping dapat menghentikan pelatihan saat val_loss masih bergejolak, dan augmentasi yang lebih kuat memperparah hal ini.
4. Evaluasi 3 seed mengubah kesimpulan: dari seed 42 saja, E2b tampak menaikkan recall dan mengurangi overfitting.
5. Model mudah salah ketika citra uji sedikit diputar, digeser, atau di-zoom, sehingga TTA dengan augmentasi tersebut menurunkan hasil.

## 8. Keterbatasan

- Validasi memakai test set (mengikuti kode penulis), sehingga pemilihan epoch dan penurunan learning rate ikut dipengaruhi test set.
- Hanya tiga seed; estimasi simpangan baku masih kasar. E2a tidak dievaluasi dengan 3 seed.
- Pelatihan di GPU tidak sepenuhnya deterministik, sehingga seed yang sama dapat memberi hasil berbeda. Hasil E2a yang dilaporkan adalah run kedua.
- Penyebab pelatihan yang tidak stabil dan penyebab model mudah salah pada citra yang diputar atau digeser belum diuji; penjelasan di atas masih dugaan.

**Usulan lanjutan (tidak dikerjakan):**

- Pelatihan yang lebih stabil: naikkan patience early stopping atau turunkan learning rate awal (mis. 0,0001), lalu ulangi evaluasi 3 seed. Tidak dikerjakan karena mengubah protokol pelatihan, bukan augmentasi.
- `fill_mode='constant'` (tepi diisi hitam) sebagai pengganti `'nearest'`.
- Oversampling kelas NORMAL dengan augmentasi (1.341 NORMAL vs 3.875 PNEUMONIA). Tidak dikerjakan karena juga mengubah keseimbangan kelas.

## Berkas Hasil

Setiap folder `hasil/<VARIAN>_seed<SEED>/` (`E2a_seed42`, `E2b_seed42`, `E2b_seed43`, `E2b_seed44`, `baseline_seed43`, `baseline_seed44`) berisi:

| Berkas                                               | Isi                                                                             |
| ---------------------------------------------------- | ------------------------------------------------------------------------------- |
| `metrics.json`                                       | Accuracy, precision, recall, F1, AUC (dari label dan probabilitas), TN/FP/FN/TP |
| `history.csv`                                        | Loss, akurasi, val_loss, val_accuracy, dan learning rate per epoch              |
| `tta_metrics.json`                                   | Metrik setelah TTA                                                              |
| `tta_diagnosis.csv`                                  | Diagnosis TTA per jenis augmentasi (tidak ada di `E2a_seed42`)                  |
| `kurva_latih.png`, `confusion_matrix.png`, `roc.png` | Gambar hasil pelatihan dan evaluasi                                             |
| `contoh_augmentasi_<VARIAN>.png`                     | Contoh hasil augmentasi pada satu citra latih                                   |

Di luar folder tersebut: `hasil/kurva_3seed.png` (val_loss dan val_accuracy baseline dan E2b untuk tiga seed, dibuat dari `history.csv`).

## Rujukan

- Ihongbe, I. E., Fouad, S., Mahmoud, T. F., Rajasekaran, A., & Bhatia, B. (2024). Evaluating explainable artificial intelligence (XAI) techniques in chest radiology imaging through a human-centered lens. _PLOS ONE_, 19(10), e0308758. <https://doi.org/10.1371/journal.pone.0308758>
- Kermany, D., Zhang, K., & Goldbaum, M. (2018). Labeled optical coherence tomography (OCT) and chest X-ray images for classification. _Mendeley Data_, v2. <https://data.mendeley.com/datasets/rscbjbr9sj/2>
- Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. _Journal of Big Data_, 6, 60. <https://doi.org/10.1186/s40537-019-0197-0>

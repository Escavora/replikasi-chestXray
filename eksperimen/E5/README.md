# E5: Bobot Kelas (Class Weight) pada MobileNetV2, Evaluasi 3 Seed

| | |
|---|---|
| PIC | Juliani Leony Putri Melati Manalu (123140029) |
| Notebook | [E5.ipynb](E5.ipynb) |
| Hasil | [hasil/](hasil/) (dari `MyDrive/hasil/E5_cw_longgar/`), tanpa file model |
| Perubahan dari baseline | Loss latih diberi bobot kelas (`class_weight` pada `model.fit`); callback diberi patience lebih besar (profil `longgar`) |

## Ringkasan

Loss latih diberi bobot per kelas karena data latih tidak seimbang (74,3% PNEUMONIA). Model dilatih dengan tiga seed (42, 43, 44).

| Hasil | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| E5 rata-rata ± std (3 seed) | 92,95 ± 1,69% | 94,95 ± 3,50% | 93,93 ± 5,63% | 94,30 ± 1,58% |
| Baseline rata-rata ± std (3 seed) | 92,74 ± 1,93% | 92,07 ± 4,00% | 96,92 ± 2,04% | 94,37 ± 1,32% |
| Paper | 91,03% | 88,13% | 98,97% | 93,24% |

- Terhadap paper, rata-rata E5 lebih tinggi pada accuracy (+1,92 poin), precision (+6,82), dan F1 (+1,06), tetapi lebih rendah pada recall (−5,04). Capaian accuracy 102,11% (**tercapai**), recall 94,91%. Angka paper berasal dari satu run, sedangkan E5 adalah rata-rata 3 seed.
- Terhadap baseline, selisih rata-rata semuanya lebih kecil daripada simpangan baku antar-seed (accuracy +0,21, F1 −0,07 poin). Efek class weight **belum terbukti**.
- Total kesalahan bergeser (FP 100 → 61, FN 36 → 71), tetapi pergeseran ini hampir seluruhnya berasal dari seed 43. Pada seed 42 dan 44 arahnya justru berlawanan dengan hipotesis (lihat 5.1).
- E5 memakai callback `longgar`, sedangkan baseline memakai callback penulis, sehingga perbandingan dengan baseline tidak mengubah satu hal saja (lihat keterbatasan).

## 1. Latar Belakang dan Hipotesis

Data latih tidak seimbang: 1.341 citra NORMAL (25,7%) dan 3.875 PNEUMONIA (74,3%). Tanpa penyeimbangan, kelas mayoritas menguasai loss, dan model cenderung memilih PNEUMONIA. Gejalanya terlihat di Tabel 1 Ihongbe dkk. (2024): precision 88,13% jauh di bawah recall 98,97%, artinya banyak citra normal yang dinyatakan pneumonia (false positive).

Buda dkk. (2018) menunjukkan bahwa ketidakseimbangan kelas menurunkan kinerja CNN. Studi itu membandingkan oversampling, undersampling, two-phase training, dan thresholding; bobot kelas tidak termasuk di dalamnya, sehingga E5 diperlakukan sebagai uji empiris pada dataset ini.

**Hipotesis:** dengan bobot kelas, jumlah false positive turun dan precision naik; recall boleh turun sedikit. Akurasi dan F1 belum tentu naik.

**Hipotesis tambahan (callback):** dengan patience yang lebih besar, learning rate tidak turun terlalu cepat dan pelatihan tidak berhenti sebelum model pulih dari lonjakan `val_loss`, sehingga hasil antar-seed lebih stabil. Ini perubahan kedua pada E5 (lihat 2.4); eksperimen ini tidak dirancang untuk mengujinya secara terpisah.

## 2. Rancangan Eksperimen

### 2.1 Perubahan dibanding baseline

![Arsitektur E5: (a) model dengan loss berbobot kelas, (b) detail bobot kelas, (c) evaluasi 3 seed](diagram/arsitektur_E5.png)

| | Baseline | E5 |
|---|---|---|
| Arsitektur | MobileNetV2 → GAP → Dropout 0,5 → Dense 256 → Dropout 0,5 → Softmax | sama |
| Parameter dilatih | 2.496.834 dari 2.586.434 | sama |
| Bobot kelas | tidak ada | NORMAL 1,945; PNEUMONIA 0,673 |
| Callback | `ReduceLROnPlateau` patience 1, `EarlyStopping` patience 3 | patience 2 dan 5 (profil `longgar`) |
| Lainnya | 53 layer beku, Adam lr 0,001, batch 32, maksimal 20 epoch | sama |

Bobot dihitung dari data latih dengan rumus `n / (2 × jumlah kelas)`: 5.216 / (2 × 1.341) dan 5.216 / (2 × 3.875). Bobot hanya memengaruhi loss latih. `val_loss` yang dipantau callback tidak diberi bobot.

### 2.2 Profil callback

Paper hanya menyebut `ReduceLROnPlateau` dan early stopping tanpa nilai patience; angka baseline berasal dari kode penulis. Notebook menyediakan dua profil:

| | `penulis` (baseline) | `longgar` (dipakai E5) |
|---|---:|---:|
| `ReduceLROnPlateau.patience` | 1 | 2 |
| `EarlyStopping.patience` | 3 | 5 |

Parameter lain sama: monitor `val_loss`, faktor 0,2, `min_delta` 0,0001, `restore_best_weights=True`, maksimal 20 epoch. Dengan patience 1 dan faktor 0,2, learning rate turun 5× setiap satu epoch tidak membaik, dan early stopping patience 3 hanya menyisakan dua epoch setelah pemotongan pertama. Profil `longgar` memberi model lebih banyak ruang untuk pulih. Nilai 2 dan 5 adalah pilihan yang diuji, bukan hasil tuning.

Notebook juga mencatat tiga kolom diagnostik yang tidak memengaruhi pelatihan: `reg_l2` (suku regularisasi L2 yang ikut terhitung dalam `loss` dan `val_loss` Keras), `val_ce` (= `val_loss` − `reg_l2`, cross-entropy murni), dan durasi per epoch. Bobot epoch terbaik disimpan dengan `ModelCheckpoint`, dimuat ulang setelah pelatihan, lalu dievaluasi ulang sebagai pemeriksaan (selisih `val_loss` 0,00000 pada ketiga seed).

### 2.3 Pembagian data dan protokol evaluasi

Mengikuti `PAPER_TO_CODE.md`: `train/` (5.216 citra) untuk melatih, `test/` (624 citra) sebagai data validasi dan pengujian. Konsekuensinya, test set ikut menentukan epoch terbaik, penurunan learning rate, dan early stopping (lihat keterbatasan).

1. Model dilatih tiga kali dengan seed 42, 43, dan 44. Setiap seed memakai model, generator, dan seed acak yang dibuat ulang dari awal.
2. Dilaporkan hasil tiap seed serta rata-rata ± simpangan baku (n − 1).
3. Pembanding adalah baseline 3 seed: seed 42 dari [baseline/hasil/](../../baseline/hasil/), seed 43 dan 44 dari [E2/hasil/](../E2/hasil/). Tidak ada ensemble.

### 2.4 Dua perubahan sekaligus

Aturan tugas meminta satu perubahan per eksperimen. E5 mengubah dua hal: (1) bobot kelas, dan (2) profil callback `longgar` (patience 2 dan 5 menggantikan 1 dan 3 pada baseline). Perubahan kedua dipilih karena paper tidak menyebut nilai patience, sedangkan nilai di kode penulis (1 dan 3) memotong learning rate lima kali lipat setiap satu epoch tidak membaik.

Akibatnya, selisih E5 terhadap baseline tidak dapat dikaitkan hanya pada bobot kelas. Run tanpa class weight dengan callback `longgar` (atau run dengan class weight dan callback penulis) tidak dijalankan, sehingga kedua efek tidak dapat dipisahkan. Selisih terhadap baseline dibaca sebagai efek gabungan kedua perubahan.

## 3. Cara Menjalankan

1. Buka `eksperimen/E5/E5.ipynb` di Google Colab (File → Open notebook → GitHub).
2. **Runtime → Change runtime type → T4 GPU**.
3. Isi kredensial Kaggle: upload `kaggle.json`, atau tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di menu Secrets.
4. Di sel konfigurasi pastikan `USE_CLASS_WEIGHT = True` dan `CALLBACK_PROFILE = 'longgar'`.
5. **Runtime → Run all** (sekitar 1,5 jam untuk tiga seed; 25–31 menit per seed). Hasil tersimpan di `MyDrive/hasil/E5_cw_longgar/`.
6. Salin berkas JSON, CSV, dan PNG ke folder `hasil/`. File model `.keras` dan `.h5` tetap di Drive.

## 4. Hasil

### 4.1 Metrik test set (624 citra)

| Model | Accuracy | Precision | Recall | F1 | AUC (prob) | FP / FN | Epoch terbaik |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper (Ihongbe dkk., 2024) | 91,03% | 88,13% | 98,97% | 93,24% | - | - | - |
| Baseline seed 42 | 94,55% | 95,18% | 96,15% | 95,66% | 98,70% | 19 / 15 | 2 dari 5 |
| Baseline seed 43 | 90,71% | 87,56% | 99,23% | 93,03% | 98,48% | 55 / 3 | 6 dari 9 |
| Baseline seed 44 | 92,95% | 93,47% | 95,38% | 94,42% | 97,66% | 26 / 18 | 3 dari 6 |
| Baseline rata-rata ± std | 92,74 ± 1,93% | 92,07 ± 4,00% | 96,92 ± 2,04% | 94,37 ± 1,32% | 98,28 ± 0,55% | 100 / 36 (total) | - |
| E5 seed 42 | 94,71% | 94,74% | 96,92% | 95,82% | 98,52% | 21 / 12 | 8 dari 13 |
| E5 seed 43 | 91,35% | 98,55% | 87,44% | 92,66% | 98,34% | 5 / 49 | 6 dari 11 |
| E5 seed 44 | 92,79% | 91,57% | 97,44% | 94,41% | 98,09% | 35 / 10 | 8 dari 13 |
| **E5 rata-rata ± std** | **92,95 ± 1,69%** | **94,95 ± 3,50%** | **93,93 ± 5,63%** | **94,30 ± 1,58%** | **98,32 ± 0,21%** | **61 / 71 (total)** | - |
| Selisih E5 vs baseline (rata-rata, poin) | +0,21 | +2,88 | −2,99 | −0,07 | +0,04 | - | - |

Capaian terhadap paper (rata-rata E5): accuracy 102,11%, precision 107,74%, recall 94,91%, F1 101,13%. Satu citra uji setara 0,16 poin akurasi; selisih yang lebih kecil daripada simpangan baku antar-seed tidak dianggap perbaikan.

![Tabel metrik E5](hasil/tabel_metrik.png)

### 4.2 Perbandingan per seed dengan baseline

| Seed | Accuracy (baseline → E5) | FP (baseline → E5) | FN (baseline → E5) |
|---|---|---|---|
| 42 | 94,55% → 94,71% | 19 → 21 | 15 → 12 |
| 43 | 90,71% → 91,35% | 55 → 5 | 3 → 49 |
| 44 | 92,95% → 92,79% | 26 → 35 | 18 → 10 |
| Total | - | 100 → 61 | 36 → 71 |

### 4.3 Kurva pelatihan dan confusion matrix

Kurva menampilkan `val_loss` dan `val_ce`, akurasi latih dan validasi, learning rate, serta suku L2 per epoch untuk tiga seed.

![Kurva pelatihan E5, tiga seed](hasil/kurva_cw_longgar.png)

![Confusion matrix E5, tiga seed](hasil/confusion_matrix_cw_longgar.png)

### 4.4 Jalannya pelatihan

| Seed | `val_loss` epoch 1 | `val_loss` tertinggi | `val_loss` terbaik (epoch) | Learning rate saat terbaik | Berhenti di epoch | Learning rate akhir |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 5,249 | 5,249 (epoch 1) | 0,290 (8) | 2,0e-4 | 13 | 8,0e-6 |
| 43 | 1,553 | 5,595 (epoch 3, `val_acc` 0,586) | 0,518 (6) | 2,0e-4 | 11 | 8,0e-6 |
| 44 | 2,765 | 2,765 (epoch 1) | 0,377 (8) | 4,0e-5 | 13 | 1,6e-6 |

## 5. Analisis

### 5.1 Pengaruh bobot kelas

Rata-rata E5 hampir sama dengan baseline: accuracy 92,95% lawan 92,74% (+0,21 poin) dan F1 94,30% lawan 94,37% (−0,07 poin). Precision naik 2,88 poin dan recall turun 2,99 poin, tetapi keduanya lebih kecil daripada simpangan baku antar-seed (3,50 dan 5,63 poin untuk E5), sehingga belum dapat dibedakan dari variasi antar-run.

Total kesalahan memang bergeser ke arah yang diperkirakan: false positive turun dari 100 menjadi 61, false negative naik dari 36 menjadi 71. Namun tabel 4.2 menunjukkan pergeseran ini hampir seluruhnya berasal dari seed 43 (FP 55 → 5, FN 3 → 49). Pada seed 42 dan 44, false positive justru naik sedikit (19 → 21 dan 26 → 35) dan false negative turun (15 → 12 dan 18 → 10), berlawanan dengan hipotesis. Baseline seed 43 sendiri sudah ekstrem (FP 55), dan hasil yang sangat berbeda antar-seed pada konfigurasi yang sama menunjukkan bahwa epoch yang terpilih memengaruhi hasil sebanyak bobot kelas. **Hipotesis tidak terbukti secara konsisten.**

### 5.2 Perbandingan dengan paper

Rata-rata E5 melampaui paper pada accuracy, precision, dan F1, tetapi recall lebih rendah (93,93% lawan 98,97%). Baseline tanpa class weight sudah melampaui paper pada accuracy (92,74% lawan 91,03%), sehingga keunggulan atas paper tidak bisa dikaitkan dengan bobot kelas. Perlu diingat bahwa angka paper berasal dari satu run, sedangkan angka E5 adalah rata-rata tiga seed dengan test set yang juga memilih epoch.

### 5.3 Ketidakstabilan `val_loss` dan peran callback

Pada fase learning rate 1e-3, `val_loss` dan `val_accuracy` berayun besar di semua seed. Contohnya seed 43 mencapai `val_loss` 5,595 dengan `val_accuracy` 0,586 di epoch 3, dan seed 42 turun ke `val_accuracy` 0,684 di epoch 4. Setelah learning rate diturunkan, kurva lebih halus, dan ketiga epoch terbaik (8, 6, dan 8) terjadi sesudah learning rate diturunkan minimal satu kali. Dengan profil `longgar`, learning rate pertama turun di akhir epoch 3 sampai 5 dan pelatihan berlangsung 11 sampai 13 epoch, dibanding 5 sampai 9 epoch pada baseline.

Ini adalah pengamatan, bukan bukti sebab-akibat: E5 tidak memiliki run dengan callback yang sama tanpa class weight, dan tidak menguji learning rate atau pengaturan lain. Ketidakstabilan antar-seed tetap ada meskipun callback dilonggarkan, terlihat dari rentang akurasi 91,35% sampai 94,71% dan recall 87,44% sampai 97,44%.

### 5.4 Peran regularisasi L2

`val_loss` yang dilaporkan Keras sudah termasuk suku L2. Suku ini berukuran 0,45 sampai 0,53 di epoch 1 dan turun di bawah 0,05 pada epoch 3. Karena itu tingginya `val_loss` di epoch awal (1,55 sampai 5,25) sebagian besar berasal dari cross-entropy (`val_ce` 1,09 sampai 4,72), bukan dari regularisasi.

### 5.5 Overfitting

Akurasi latih mencapai 99,9% di akhir pelatihan, sedangkan akurasi validasi sekitar 89 sampai 90%, selisih sekitar 10 poin. Pada epoch terbaik selisihnya 4,8 poin (seed 42), 8,3 poin (seed 43), dan 7,0 poin (seed 44). Akurasi latih dihitung dalam mode latih dengan augmentasi dan dropout, dan sebagian selisih juga berasal dari perbedaan distribusi antara data latih dan test (NORMAL 25,7% di data latih, 37,5% di test).

### 5.6 Yang dapat dan tidak dapat disimpulkan

Karena E5 mengubah bobot kelas dan callback sekaligus, tidak semua pertanyaan dapat dijawab dari hasil ini.

| Pernyataan | Dapat disimpulkan? | Dasar |
|---|---|---|
| E5 (gabungan kedua perubahan) melampaui paper pada accuracy, precision, dan F1 | Ya, dengan catatan angka paper hanya satu run | Capaian 102,11%, 107,74%, dan 101,13% |
| E5 berbeda dari baseline pada accuracy atau F1 | Tidak | +0,21 dan −0,07 poin, lebih kecil daripada simpangan baku |
| Bobot kelas menurunkan false positive | Tidak konsisten | Hanya terjadi pada seed 43 (lihat 5.1) |
| Callback `longgar` membuat hasil antar-seed lebih stabil | Tidak terlihat | Simpangan baku accuracy 1,69 (E5) lawan 1,93 (baseline), selisih terlalu kecil untuk dibedakan |
| Efek bobot kelas saja | Tidak dapat dipisahkan | Dua perubahan sekaligus, tanpa run kontrol |

## 6. Kesimpulan

1. Rata-rata tiga seed E5 mencapai accuracy 92,95% dan F1 94,30%, melampaui paper (91,03% dan 93,24%), tetapi recall (93,93%) berada di bawah paper (98,97%).
2. Bobot kelas belum terbukti memperbaiki kinerja dibanding baseline: selisih accuracy dan F1 (+0,21 dan −0,07 poin) lebih kecil daripada variasi antar-seed.
3. Total false positive turun dan false negative naik, tetapi arah ini tidak konsisten antar-seed dan sebagian besar berasal dari seed 43.
4. Pelatihan tetap tidak stabil pada learning rate 1e-3 meskipun callback dilonggarkan, dan efek callback tidak dapat dipisahkan dari efek bobot kelas pada eksperimen ini.
5. Untuk memisahkan kedua efek diperlukan run kontrol (lihat Pekerjaan Lanjutan); ini belum dilakukan.

## 7. Keterbatasan

- E5 memakai callback `longgar`, sedangkan baseline memakai callback penulis. Run tanpa class weight pada callback yang sama tidak dijalankan, sehingga efek bobot kelas tidak dapat dipisahkan dari efek callback.
- Test set juga berfungsi sebagai data validasi (mengikuti kode penulis), sehingga pemilihan epoch dan pemotongan learning rate dipengaruhi data uji. Profil `longgar` memberi lebih banyak kesempatan memilih epoch, jadi angka mutlak cenderung optimistis.
- Hanya tiga seed, sehingga simpangan baku masih kasar.
- Pelatihan di GPU tidak sepenuhnya deterministik; seed yang sama dapat memberi hasil sedikit berbeda.
- Bobot "balanced" mengandaikan kelas 50:50, sedangkan test set berisi 37,5% NORMAL. Skema bobot lain (misalnya oversampling) tidak diuji.
- Validasi per epoch memakai 608 dari 624 citra (19 langkah × batch 32, mengikuti kode penulis), sedangkan evaluasi akhir memakai 624 citra.

## Pekerjaan Lanjutan

Untuk memisahkan efek bobot kelas dari efek callback, notebook yang sama dapat dijalankan ulang dengan salah satu pengaturan di sel konfigurasi:

- `USE_CLASS_WEIGHT = False` dan `CALLBACK_PROFILE = 'longgar'`: kontrol tanpa bobot kelas pada callback yang sama (hasil tersimpan di `MyDrive/hasil/E5_nocw_longgar/`). Dibandingkan dengan E5, selisihnya adalah efek bobot kelas.
- `USE_CLASS_WEIGHT = True` dan `CALLBACK_PROFILE = 'penulis'`: bobot kelas dengan callback baseline. Dibandingkan dengan baseline, selisihnya adalah efek bobot kelas.

## Berkas Hasil

| Berkas | Isi |
|---|---|
| `hasil_E5_cw_longgar_3seed.json` | Pengaturan, hasil tiap seed, rata-rata, std, selisih vs baseline, capaian terhadap paper |
| `history_E5_cw_longgar_seed{42,43,44}.csv` | Loss, akurasi, learning rate, `reg_l2`, `val_ce`, dan durasi per epoch |
| `prediksi_test_E5_cw_longgar.csv` | Probabilitas PNEUMONIA tiap citra uji dari ketiga seed |
| `kurva_cw_longgar.png`, `confusion_matrix_cw_longgar.png` | Gambar untuk laporan |
| `tabel_metrik.png` | Gambar tabel metrik untuk laporan |
| `diagram/arsitektur_E5.png` | Diagram arsitektur, detail bobot kelas, dan alur evaluasi 3 seed (di folder `E5/`, di luar `hasil/`) |

## Rujukan

- Buda, M., Maki, A., & Mazurowski, M. A. (2018). A systematic study of the class imbalance problem in convolutional neural networks. *Neural Networks*, 106, 249–259. <https://doi.org/10.1016/j.neunet.2018.07.011>
- Ihongbe, I. E., Fouad, S., Mahmoud, T. F., Rajasekaran, A., & Bhatia, B. (2024). Evaluating explainable artificial intelligence (XAI) techniques in chest radiology imaging through a human-centered lens. *PLOS ONE*, 19(10), e0308758. <https://doi.org/10.1371/journal.pone.0308758>

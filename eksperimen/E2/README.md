# E2: Augmentasi Geometrik dan Kecerahan untuk Mengurangi Overfitting

|          |                                                     |
| -------- | --------------------------------------------------- |
| PIC      | Mohd.Musyaffa Alief Athallah - 123140184            |
| Notebook | [E2.ipynb](E2.ipynb)                                |
| Hasil    | [hasil/](hasil/) (disalin dari `MyDrive/hasil/E2/`) |

## Rancangan

**Yang dilakukan baseline:** augmentasi hanya zoom 0,1, tanpa flip (`ImageDataGenerator(zoom_range=0.1, horizontal_flip=False)`).

**Perubahan:** kebijakan augmentasi data latih ditambah rotasi, geser, dan kecerahan. Diuji dua tingkat kekuatan (ablasi), bagian lain sama dengan baseline:

| Parameter                                 | Baseline | E2a (ringan) | E2b (sedang) |
| ----------------------------------------- | -------- | ------------ | ------------ |
| `zoom_range`                              | 0,1      | 0,1          | 0,1          |
| `rotation_range`                          | –        | 5            | 10           |
| `width_shift_range`, `height_shift_range` | –        | 0,05         | 0,1          |
| `brightness_range`                        | –        | (0,95; 1,05) | (0,9; 1,1)   |
| `horizontal_flip`                         | `False`  | `False`      | `False`      |

Augmentasi yang sengaja tidak dipakai:

- **Flip horizontal/vertikal:** jantung pindah ke sisi kanan atau citra terbalik, tidak mirip rontgen asli.
- **Rotasi besar dan shear:** mengubah bentuk anatomi paru.

**Alasan / hipotesis:** baseline overfitting. Akurasi latih naik dari 97,3% (epoch 2) ke 99,5% (epoch 5), sementara akurasi validasi turun dari 94,6% ke 87,2% dan loss validasi naik dari 0,31 ke 0,70. Augmentasi yang lebih bervariasi, tetapi tetap realistis untuk rontgen (posisi pasien agak miring atau bergeser, paparan berbeda), diharapkan:

- mengurangi selisih kurva latih dan validasi;
- menurunkan false positive (baseline: 19 citra normal ditebak pneumonia), sehingga precision dan accuracy naik.

Ablasi dua tingkat dipakai untuk melihat arah pengaruhnya: apakah augmentasi yang lebih kuat makin membantu, atau justru merusak.

### Analisis tambahan: Test-Time Augmentation (TTA)

Bukan bagian dari perubahan utama dan dilaporkan terpisah. Setelah pelatihan, setiap citra uji diprediksi 1 kali tanpa augmentasi dan 5 kali dengan augmentasi ringan (setara E2a), lalu probabilitasnya dirata-rata. Tidak perlu training ulang. Tujuannya melihat apakah prediksi lebih stabil terhadap variasi kecil pada citra.

Karena hasil TTA janggal (lihat analisis), ditambah sel **diagnosis TTA**: setiap jenis augmentasi diuji sendiri, satu kali prediksi tanpa dirata-rata, ditambah kontrol tanpa augmentasi untuk memastikan pipeline-nya benar.

### Analisis tambahan: evaluasi 3 seed

Hasil utama tetap memakai seed 42 dan pembagian data baseline, sesuai aturan kelompok. Karena pelatihan di GPU tidak deterministik dan selisih E2 terhadap baseline kecil, baseline dan E2b masing-masing dijalankan ulang dengan seed **42, 43, dan 44** memakai notebook yang sama (`VARIAN = 'baseline'` atau `'E2b'`). Pembagian data tetap seperti baseline (test set juga sebagai validasi). Yang dilaporkan: rata-rata ± simpangan baku dari 3 seed.

Baseline seed 42 memakai hasil di [baseline/hasil/](../../baseline/hasil/), karena `VARIAN = 'baseline'` sama persis dengan notebook baseline.

### Usulan lanjutan (tidak dikerjakan)

- **Oversampling kelas NORMAL dengan augmentasi** (1.341 NORMAL vs 3.875 PNEUMONIA). Tidak dikerjakan karena juga mengubah keseimbangan kelas, sehingga bukan lagi satu perubahan.
- **Pelatihan yang lebih stabil**: naikkan patience early stopping atau turunkan learning rate awal (mis. 0,0001), lalu ulangi evaluasi 3 seed. Tidak dikerjakan karena mengubah protokol pelatihan, bukan augmentasi.
- **`fill_mode='constant'` (tepi diisi hitam)** sebagai pengganti `'nearest'`, yang menghasilkan pita "coretan" di tepi citra saat digeser.

## Cara menjalankan

1. Buka `eksperimen/E2/E2.ipynb` di Google Colab (File → Open notebook → GitHub).
2. **Runtime → Change runtime type → T4 GPU**.
3. Isi kredensial Kaggle: upload `kaggle.json`, atau tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di menu Secrets.
4. Di sel import, pilih `VARIAN` (`'baseline'`, `'E2a'`, atau `'E2b'`) dan `SEED` (42, 43, atau 44).
5. **Runtime → Run all** (sekitar 35 menit untuk E2a/E2b, 15 menit untuk baseline). Hasil tersimpan di `MyDrive/hasil/E2/<VARIAN>_seed<SEED>/`.
6. Salin isinya ke `hasil/<VARIAN>_seed<SEED>/` di sini (tanpa file model). Ulangi langkah 4–6 untuk kombinasi lain.

Run yang dibutuhkan: `E2a_seed42`, `E2b_seed42`, `E2b_seed43`, `E2b_seed44`, `baseline_seed43`, `baseline_seed44`.

## Hasil

### Hasil utama (seed 42, sesuai aturan kelompok)

Test set 624 citra, satu kali pelatihan per varian.

| Model                         | Accuracy | Precision | Recall |     F1 |  FP |  FN | Val loss terbaik (epoch) |
| ----------------------------- | -------: | --------: | -----: | -----: | --: | --: | -----------------------: |
| Baseline                      |   94,55% |    95,18% | 96,15% | 95,66% |  19 |  15 |         0,309 (2 dari 5) |
| E2a (ringan)                  |   93,43% |    94,63% | 94,87% | 94,75% |  21 |  20 |        0,261 (9 dari 12) |
| **E2b (sedang)**              |   93,59% |    92,07% | 98,21% | 95,04% |  33 |   7 |       0,244 (10 dari 13) |
| Selisih E2b − baseline (poin) |    −0,96 |     −3,11 |  +2,06 |  −0,62 | +14 |  −8 |                   −0,065 |

E2b dipilih sebagai E2 terbaik pada seed 42: F1 dan recall lebih tinggi dari E2a, dan val loss paling rendah. Hasil ini **tidak konsisten** pada seed lain (lihat evaluasi 3 seed).

Satu citra uji bernilai 0,16 poin. Selisih di bawah 1 poin (±6 citra) belum boleh disebut perbaikan.

Rincian: [E2a/metrics.json](hasil/E2a_seed42/metrics.json), [E2b/metrics.json](hasil/E2b_seed42/metrics.json), kurva latih di [E2a](hasil/E2a_seed42/kurva_latih.png) dan [E2b](hasil/E2b_seed42/kurva_latih.png), contoh augmentasi di [E2a](hasil/E2a_seed42/contoh_augmentasi_E2a.png) dan [E2b](hasil/E2b_seed42/contoh_augmentasi_E2b.png).

### Evaluasi 3 seed (analisis tambahan)

Rata-rata ± simpangan baku (sampel) dari seed 42, 43, dan 44, dalam persen.

| Model    |     Accuracy |    Precision |        Recall |           F1 |   AUC (prob) |
| -------- | -----------: | -----------: | ------------: | -----------: | -----------: |
| Baseline | 92,74 ± 1,93 | 92,07 ± 4,00 |  96,92 ± 2,04 | 94,37 ± 1,32 | 98,28 ± 0,55 |
| E2b      | 88,84 ± 7,42 | 94,38 ± 3,06 | 87,78 ± 15,47 | 90,27 ± 7,51 | 97,55 ± 0,91 |
| Selisih  |        −3,90 |        +2,31 |         −9,15 |        −4,10 |        −0,73 |

Per seed:

| Run              | Accuracy | Precision | Recall |     F1 |  FP |  FN | Epoch terbaik / total | Val loss terbaik |
| ---------------- | -------: | --------: | -----: | -----: | --: | --: | --------------------: | ---------------: |
| Baseline seed 42 |   94,55% |    95,18% | 96,15% | 95,66% |  19 |  15 |                 2 / 5 |            0,309 |
| Baseline seed 43 |   90,71% |    87,56% | 99,23% | 93,03% |  55 |   3 |                 6 / 9 |            0,643 |
| Baseline seed 44 |   92,95% |    93,47% | 95,38% | 94,42% |  26 |  18 |                 3 / 6 |            0,572 |
| E2b seed 42      |   93,59% |    92,07% | 98,21% | 95,04% |  33 |   7 |               10 / 13 |            0,244 |
| E2b seed 43      |   80,29% |    97,85% | 70,00% | 81,61% |   6 | 117 |                 2 / 5 |            1,413 |
| E2b seed 44      |   92,63% |    93,22% | 95,13% | 94,16% |  27 |  19 |                 1 / 4 |            0,751 |

Baseline seed 42 diambil dari [baseline/hasil/](../../baseline/hasil/); run lain di `hasil/<VARIAN>_seed<SEED>/`.

### TTA (analisis tambahan, bukan angka utama)

| Model         | Accuracy | Precision | Recall |     F1 |  FP |  FN |
| ------------- | -------: | --------: | -----: | -----: | --: | --: |
| E2a tanpa TTA |   93,43% |    94,63% | 94,87% | 94,75% |  21 |  20 |
| E2a + TTA     |   89,26% |    85,34% |   100% | 92,09% |  67 |   0 |
| E2b tanpa TTA |   93,59% |    92,07% | 98,21% | 95,04% |  33 |   7 |
| E2b + TTA     |   85,26% |    80,91% |   100% | 89,45% |  92 |   0 |

Diagnosis TTA: FP saat citra uji diaugmentasi satu kali per jenis augmentasi ([contoh: tta_diagnosis.csv E2b seed 42](hasil/E2b_seed42/tta_diagnosis.csv)).

| Model            | Kontrol | Kecerahan | Rotasi 5° | Geser 0,05 | Zoom 0,1 |
| ---------------- | ------: | --------: | --------: | ---------: | -------: |
| Baseline seed 43 |      55 |        54 |        98 |        107 |      103 |
| Baseline seed 44 |      26 |        24 |        64 |         73 |       71 |
| E2b seed 42      |      33 |        33 |        87 |         90 |      107 |
| E2b seed 43      |       6 |         6 |        25 |         32 |       32 |
| E2b seed 44      |      27 |        28 |        56 |         59 |       58 |

## Analisis dan keterbatasan

**Kesimpulan utama: augmentasi yang lebih bervariasi tidak meningkatkan kinerja.** Pada seed 42, E2b setara dengan baseline (accuracy −0,96 poin, F1 −0,62 poin). Pada rata-rata 3 seed, E2b lebih rendah (accuracy 88,84% vs 92,74%, F1 90,27% vs 94,37%) dan jauh kurang stabil (simpangan baku accuracy 7,42 vs 1,93 poin).

**Penyebab: pelatihan berhenti sebelum stabil.** Dengan learning rate awal 0,001, val loss di epoch-epoch awal naik-turun tajam (E2b seed 44: 0,75 → 11,3 dalam satu epoch). Early stopping (patience 3, dari kode penulis) lalu menghentikan pelatihan dan mengembalikan bobot dari epoch awal:

- E2b seed 43 berhenti di epoch 5 dengan bobot epoch 2 (val loss 1,41), sehingga model terlalu condong ke NORMAL: 117 pneumonia terlewat, recall 70%.
- E2b seed 44 berhenti di epoch 4 dengan bobot epoch 1.
- E2b seed 42 sempat mengalami lonjakan yang sama, tetapi val loss masih membaik setelah `ReduceLROnPlateau` menurunkan learning rate, sehingga pelatihan berlanjut sampai epoch 13.

Augmentasi yang lebih kuat membuat fase awal ini lebih bergejolak, sehingga peluang terhenti di bobot yang buruk lebih besar. Baseline juga bergejolak (seed 43 hanya 90,71%), tetapi lebih ringan.

**Model yang gagal masih bisa membedakan kelas.** AUC berbasis probabilitas hampir sama (baseline 98,28%, E2b 97,55%); E2b seed 43 punya AUC 97,16% walaupun accuracy-nya 80,29%. Masalahnya ada pada posisi ambang keputusan (0,5) di bobot yang dipilih, bukan pada kemampuan model memisahkan kelas.

**Hipotesis yang terlihat pada seed 42 tidak bertahan.**

- "Overfitting berkurang": val loss terbaik E2b seed 42 (0,244) memang lebih rendah dari baseline (0,309), tetapi pada seed 43 dan 44 val loss terbaik E2b justru lebih tinggi (1,41 dan 0,75).
- "E2b menukar precision dengan recall" (recall +2,06 poin pada seed 42): pada rata-rata 3 seed recall E2b turun 9,15 poin.
- "False positive turun": tidak terjadi pada seed 42 (19 → 33); pada rata-rata 3 seed FP memang lebih rendah (22 vs 33), tetapi itu karena model seed 43 condong ke NORMAL, bukan karena lebih baik.

**Baseline seed 42 adalah seed terbaik dari tiga seed baseline.** Accuracy 94,55% berada di atas rata-rata baseline 3 seed (92,74 ± 1,93%). Angka ini dipakai seluruh kelompok sebagai acuan, sehingga perbandingan satu seed terhadapnya cenderung merugikan eksperimen.

**Model rapuh terhadap transformasi geometrik saat uji, tetapi ini bukan akibat augmentasi E2.** Pada kelima model yang didiagnosis, termasuk baseline yang hanya dilatih dengan zoom, rotasi/geser/zoom kecil pada citra uji menaikkan FP 2–5 kali lipat, sedangkan kecerahan tidak berpengaruh. Kontrol selalu sama dengan hasil tanpa TTA, jadi pipeline TTA tidak bermasalah. Dugaan penyebab (belum diuji):

- Transformasi geometrik melibatkan interpolasi yang sedikit mengaburkan tekstur paru, ditambah artefak tepi dari `fill_mode='nearest'` (terlihat jelas di contoh augmentasi E2b). Paru normal yang agak buram bisa mirip opasitas berkabut pada pneumonia.
- Citra NORMAL di test set mungkin berbeda karakter dari data latih, sehingga keputusan model untuk kelas ini mudah bergeser.

Akibatnya TTA dengan augmentasi geometrik memperburuk model yang sudah baik (E2b seed 42: accuracy 93,59% → 85,26%). Pada E2b seed 43 TTA justru menaikkan accuracy (80,29% → 91,35%), karena dorongan ke pneumonia kebetulan mengimbangi model yang terlalu condong ke NORMAL; ini bukan perbaikan yang bisa diandalkan.

**Evaluasi 3 seed mengubah kesimpulan.** Dari seed 42 saja, E2b tampak setara dengan baseline dan menaikkan recall. Dengan 3 seed terlihat bahwa hasil sangat bergantung pada seed, dan kesimpulan dari satu seed tidak bisa dipegang.

Keterbatasan:

- **Hanya 3 seed**, dan pelatihan di GPU tidak deterministik: E2a dijalankan dua kali dengan seed 42 dan hasilnya berbeda (accuracy 93,75% dan 93,43%). Yang dilaporkan adalah run kedua. E2a tidak dievaluasi dengan 3 seed.
- **Test set juga dipakai sebagai data validasi** (early stopping dan pemilihan bobot terbaik), seperti baseline, sehingga angka cenderung optimistis.
- **Penyebab ketidakstabilan dan kerapuhan geometrik belum diuji**; penjelasan di atas masih dugaan.

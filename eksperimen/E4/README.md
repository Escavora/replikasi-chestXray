# E4: Kedalaman fine-tuning (jumlah layer MobileNetV2 yang dibekukan)

| | |
|---|---|
| PIC | Memory Simanjuntak, 123140095 |
| Notebook | [E4.ipynb](E4.ipynb) |
| Hasil | [hasil/](hasil/) (disalin dari `MyDrive/hasil/finetune_mobilenetv2/`) |

## Rancangan

**Yang dilakukan baseline:** 53 layer pertama dari 159 layer model dibekukan (`model.layers[:53]`). Angka 53 diambil dari kode penulis untuk MobileNetV1. Pada MobileNetV2 angka ini sekitar 33% jumlah layer, tetapi hanya sekitar 2% parameternya: parameter yang dilatih 2.496.834, dibanding 2.552.322 kalau tidak ada layer yang dibekukan.

**Perubahan:** jumlah layer pertama yang dibekukan diganti menjadi 0, 53 (baseline), 100, dan 154 (seluruh layer dasar MobileNetV2; hanya kepala model yang dilatih). Perubahan ini ada di `FREEZE_LAYERS`. Preprocessing, arsitektur kepala, optimizer, dan callback sama dengan baseline.

Beda kecil yang menyangkut cara mengukur, bukan variabel eksperimen: (1) generator latih diberi `seed`; (2) `ModelCheckpoint` dibuang karena bobot terbaik sudah dipulihkan oleh `restore_best_weights`; (3) evaluasi lewat generator test, bukan memuat gambar satu per satu; (4) tiap konfigurasi dijalankan 3 seed (42, 43, 44).

**Alasan / hipotesis:** paper hanya menulis bahwa model pralatih di-fine-tune, tanpa jumlah layer (Ihongbe dkk., 2024, hlm. 6), sedangkan angka 53 di baseline berasal dari MobileNetV1. Dugaan awal sebelum dijalankan: konfigurasi 0 dan 53 hampir sama, karena selisih parameternya hanya sekitar 2%; membekukan lebih banyak (100, 154) mengurangi kemampuan model menyesuaikan diri dengan citra X-ray sehingga metrik turun. Metrik yang diamati: akurasi, spesifisitas, dan recall.

## Cara menjalankan

1. Buka `eksperimen/E4/E4.ipynb` di Google Colab (File → Open notebook → GitHub).
2. **Runtime → Change runtime type → T4 GPU**.
3. Isi kredensial Kaggle: upload `kaggle.json`, atau tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di menu Secrets.
4. **Runtime → Run all**. Hasil tersimpan di `MyDrive/hasil/finetune_mobilenetv2/`. Total 12 run memakan sekitar 3 jam 10 menit (sekitar 9–18 menit per run). Kalau Colab terputus, jalankan ulang sel pelatihan: run yang sudah selesai dilewati.
5. Salin `runs.csv`, `ringkasan.csv`, `selisih_vs_baseline.csv`, `history_freeze*_seed*.csv`, dan `akurasi_vs_freeze.png` ke folder `hasil/` di sini (tanpa file model).

## Hasil

Test set 624 citra. E4: 3 seed (42, 43, 44), nilai rata-rata ± simpangan baku antar seed. Baseline asli: satu kali pelatihan, seed 42.

| Model | Accuracy | Precision | Recall | F1 | Spesifisitas |
|-------|---------:|----------:|-------:|---:|-------------:|
| Baseline asli (notebook baseline, 1 run) | 94,55% | 95,18% | 96,15% | 95,66% | - |
| E4, beku 0 layer | 92,90 ± 0,76% | 92,28 ± 1,43% | 96,75 ± 0,59% | 94,45 ± 0,54% | 86,47 ± 2,78% |
| E4, beku 53 layer (baseline, 3 seed) | 92,68 ± 0,61% | 94,38 ± 2,05% | 93,93 ± 1,41% | 94,14 ± 0,39% | 90,60 ± 3,80% |
| E4, beku 100 layer | 89,48 ± 3,37% | 88,06 ± 6,03% | 96,75 ± 2,44% | 92,07 ± 2,19% | 77,35 ± 13,04% |
| E4, beku 154 layer | 86,06 ± 0,97% | 82,74 ± 1,22% | 98,21 ± 0,26% | 89,80 ± 0,62% | 65,81 ± 2,96% |

Akurasi per seed (42 / 43 / 44): beku 0 = 92,63 / 93,75 / 92,31; beku 53 = 93,11 / 92,95 / 91,99; beku 100 = 86,22 / 92,95 / 89,26; beku 154 = 85,42 / 85,58 / 87,18.

Selisih akurasi terhadap beku 53 layer pada seed yang sama:

| Konfigurasi | Rata-rata selisih (poin) | Std selisih | Seed lebih baik / lebih buruk |
|---|---:|---:|---:|
| Beku 0 | +0,21 | 0,65 | 2 / 1 |
| Beku 100 | -3,21 | 3,47 | 0 / 2 (1 sama) |
| Beku 154 | -6,62 | 1,58 | 0 / 3 |

Satu citra uji bernilai 0,16 poin. Selisih di bawah 1 poin (±6 citra) belum boleh disebut perbaikan.

Capaian terhadap angka paper (akurasi 91,03%, Tabel 1 hlm. 6), dari rata-rata 3 seed: beku 0 = 102,0%; beku 53 = 101,8%; beku 100 = 98,3%; beku 154 = 94,5% (Mendekati).

![Akurasi test vs jumlah layer dibekukan](hasil/finetune_mobilenetv2/akurasi_vs_freeze.png)

Kurva latih tiap run ada di `hasil/history_freeze_seed.csv`.

## Analisis dan keterbatasan

**Hipotesis terbukti sebagian.**
- *Beku 0 vs 53:* tidak ada perbedaan yang jelas. Selisih rata-rata +0,21 poin lebih kecil dari simpangan bakunya (0,65), dan hanya 2 dari 3 seed yang lebih baik. Ini sesuai dugaan awal bahwa selisih parameter 2% kecil dampaknya. Jadi angka 53 dari MobileNetV1 tidak terbukti buruk untuk MobileNetV2, dan tidak terbukti bisa diperbaiki dengan membuka layer.
- *Beku 100 dan 154:* lebih buruk. Beku 154 buruk konsisten di ketiga seed (-6,62 poin), dengan spesifisitas hanya sekitar 66% dan recall 98%: model cenderung menebak "pneumonia". Beku 100 tidak stabil (akurasi 86,22 sampai 92,95; spesifisitas 64,53 sampai 90,60; pada seed 42 epoch terbaik adalah epoch 1).

**Dugaan penyebab (belum diuji):** fitur ImageNet yang dibekukan tidak cukup menyesuaikan diri dengan citra X-ray, sehingga kelas NORMAL sering salah. Penyebab lain, misalnya learning rate 0,001 yang mungkin terlalu besar untuk fine-tuning, tidak dipisahkan dari efek jumlah layer.

**Kaitan dengan paper (dugaan, bukan bukti).** Angka paper (akurasi 91,03%, precision 88,13%, recall 98,97%) punya pola recall tinggi dan precision lebih rendah, mirip konfigurasi yang banyak dibekukan (beku 100: 89,48% / 88,06% / 96,75%). Paper tidak menyebut jumlah layer, jadi ini tidak membuktikan apa pun tentang pengaturan penulis. AUC yang dihitung dari probabilitas di eksperimen ini 96,07% sampai 98,13%, jauh di atas AUC 0,88 di paper, yang dihitung dari label tebakan.

**Selisih dengan baseline asli.** Baseline asli mendapat 94,55% (1 run), sedangkan konfigurasi yang sama (beku 53) di E4 hanya 92,68 ± 0,61% (3 seed). Selisihnya sekitar 1,9 poin, kira-kira 3 kali simpangan baku E4 (perkiraan kasar, karena hanya 3 seed). Dugaan: baseline asli kebetulan mendapat seed yang beruntung, atau ada perbedaan kecil cara kerja (generator diberi seed, evaluasi lewat generator). Dua kemungkinan ini tidak diuji. Karena itu pembanding yang adil untuk E4 adalah beku 53 layer dengan 3 seed, bukan 94,55% saja.

**Keterbatasan:**
- Seperti baseline dan kode penulis, folder `test/` dipakai sebagai data validasi untuk early stopping dan pemilihan epoch, jadi semua angka cenderung sedikit optimistis.
- 3 seed masih sedikit; simpangan baku dari 3 data hanyalah perkiraan kasar.
- Hanya 4 titik jumlah layer (0, 53, 100, 154) dan satu dataset; hyperparameter lain (learning rate, dropout) tidak diubah.
- Test set hanya 624 citra, jadi selisih kecil bisa kebetulan.

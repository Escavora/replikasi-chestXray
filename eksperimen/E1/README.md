# E1: (isi judul eksperimen)

| | |
|---|---|
| PIC | Romualdus Hary Prabowo, 123140083 |
| Notebook | [E1.ipynb](E1.ipynb) |
| Hasil | [hasil/](hasil/) (disalin dari `MyDrive/hasil/E1/`) |

## Rancangan

**Yang dilakukan baseline:** (Menggunakan inputan citra dengan 3 channel RGB identik satu sama lain, dan normalisasi menggunakan mean & std ImageNet)

**Perubahan:** (Mengubah inputan citra menjadi 1 channel, dan normalisasi menggunakan mean & std dari dataset target. Dilakukan perhitungan mean & std terlebih dahulu pada dataset train)

**Alasan / hipotesis:** (melakukan dua penyesuaian preprocessing. Pertama, mengubah input menjadi satu channel karena citra CXR merupakan citra grayscale, sehingga penggunaan tiga channel dengan informasi identik berpotensi menimbulkan redundansi. Kedua, saya menggunakan statistik mean dan standard deviation dari dataset target karena karakteristik distribusi citra CXR berbeda dengan ImageNet. Saya ingin menguji apakah penyesuaian representasi input dan normalisasi terhadap domain target dapat meningkatkan performa klasifikas)

## Cara menjalankan

1. Buka `eksperimen/E1/E1.ipynb` di Google Colab (File → Open notebook → GitHub).
2. **Runtime → Change runtime type → T4 GPU**.
3. Isi kredensial Kaggle: upload `kaggle.json`, atau tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di menu Secrets.
4. **Runtime → Run all**. Hasil tersimpan di `MyDrive/hasil/E1/`.
5. Salin `metrics.json`, `history.csv`, dan gambar `.png` ke folder `hasil/` di sini (tanpa file model).

## Hasil

Test set 624 citra, seed 42, satu kali pelatihan.

| Model | Accuracy | Precision | Recall | F1 |
|-------|---------:|----------:|-------:|---:|
| Baseline | 94,55% | 95,18% | 96,15% | 95,66% |
| E1 | (isi) | (isi) | (isi) | (isi) |
| Selisih | (isi) | (isi) | (isi) | (isi) |

Satu citra uji bernilai 0,16 poin. Selisih di bawah 1 poin (±6 citra) belum boleh disebut perbaikan.

## Analisis dan keterbatasan

(isi: apakah hipotesis terbukti, dugaan penyebabnya, kurva latih, dan keterbatasan eksperimen)

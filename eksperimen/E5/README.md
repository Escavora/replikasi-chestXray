# E5: (isi judul eksperimen)

| | |
|---|---|
| PIC | (isi nama), (isi NIM) |
| Notebook | [E5.ipynb](E5.ipynb) |
| Hasil | [hasil/](hasil/) (disalin dari `MyDrive/hasil/E5/`) |

## Rancangan

**Yang dilakukan baseline:** (isi pengaturan baseline yang akan diubah, mis. "augmentasi hanya zoom 0,1")

**Perubahan:** (isi tepatnya apa yang diganti beserta nilai parameternya; satu hal saja)

**Alasan / hipotesis:** (isi masalah di baseline yang ingin diperbaiki, metrik yang diharapkan naik, dan rujukannya)

## Cara menjalankan

1. Buka `eksperimen/E5/E5.ipynb` di Google Colab (File → Open notebook → GitHub).
2. **Runtime → Change runtime type → T4 GPU**.
3. Isi kredensial Kaggle: upload `kaggle.json`, atau tambahkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` di menu Secrets.
4. **Runtime → Run all**. Hasil tersimpan di `MyDrive/hasil/E5/`.
5. Salin `metrics.json`, `history.csv`, dan gambar `.png` ke folder `hasil/` di sini (tanpa file model).

## Hasil

Test set 624 citra, seed 42, satu kali pelatihan.

| Model | Accuracy | Precision | Recall | F1 |
|-------|---------:|----------:|-------:|---:|
| Baseline | 94,55% | 95,18% | 96,15% | 95,66% |
| E5 | (isi) | (isi) | (isi) | (isi) |
| Selisih | (isi) | (isi) | (isi) | (isi) |

Satu citra uji bernilai 0,16 poin. Selisih di bawah 1 poin (±6 citra) belum boleh disebut perbaikan.

## Analisis dan keterbatasan

(isi: apakah hipotesis terbukti, dugaan penyebabnya, kurva latih, dan keterbatasan eksperimen)

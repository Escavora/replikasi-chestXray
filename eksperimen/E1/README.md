## Hasil

Test set 624 citra, seed 42, satu kali pelatihan.

| Model | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline | 94,55% | 95,18% | 96,15% | 95,66% |
| E1 | 91,99% | 89,53% | 98,72% | 93,90% |
| Selisih | -2,56% | -5,65% | +2,57% | -1,76% |

Satu citra uji bernilai 0,16 poin. Selisih di bawah 1 poin (±6 citra) belum boleh disebut perbaikan.

### Metrik Tambahan & Confusion Matrix (E1)

* **AUC (Label):** `0.8974358974358975` (`89,74%`)
* **AUC (Prob):** `0.9797939951786105` (`97,98%`)
* **True Positive (TP):** 385
* **True Negative (TN):** 189
* **False Positive (FP):** 45
* **False Negative (FN):** 5
* **Total Sampel Uji:** 624 ($385 + 189 + 45 + 5$)

## Analisis dan keterbatasan

* **Status Hipotesis:** Berdasarkan hasil evaluasi pada 624 citra uji, **E1 belum menunjukkan perbaikan keseluruhan** dibandingkan Baseline. Meskipun **Recall** naik sebesar **+2,57 poin** (10 citra, FN turun dari 15 ke 5), **Accuracy** turun **-2,56 poin** (16 citra), **Precision** turun **-5,65 poin** (FP naik 26 citra, dari 19 ke 45), dan **F1-score** turun **-1,76 poin**.
* **Dugaan Penyebab:** Model E1 cenderung lebih agresif memprediksi kelas positif sehingga menghasilkan **TP tinggi (385)** dan **FN sangat rendah (5)**, namun dibarengi lonjakan **FP (45)** yang menurunkan Precision dan keseluruhan F1/Accuracy. Tingginya `auc_prob` (`0.9798`) dibanding `auc_label` (`0.8974`) juga mengindikasikan pemilihan *threshold* klasifikasi atau kalibrasi probabilitas pada E1 masih dapat dioptimalkan.
* **Kurva Latih:** *Validation loss* terendah E1 adalah 0,34 pada epoch ke-19 dari 20, sedangkan baseline mencapai 0,31 pada epoch ke-2 dari 5. *Training accuracy* E1 mencapai 99,6%, sedangkan *validation accuracy* tertinggi 93,3% pada epoch ke-7.

  ![Kurva loss dan accuracy latih dan validasi E1](hasil/kurva_latih.png)

* **Keterbatasan Eksperimen:** Evaluasi ini hanya dilakukan pada **satu kali pelatihan (`seed 42`)** pada **satu test set (624 citra)**, sehingga variansi antar-*seed* atau *split* data belum terukur. Selain itu, analisis *threshold* tuning dan *error analysis* pada 45 kasus *false positive* belum dilakukan secara mendalam.

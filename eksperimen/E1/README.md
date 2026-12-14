## Hasil

Test set 624 citra, seed 42, satu kali pelatihan[cite: 2].

| Model | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline | 94,55% | 95,18% | 96,15% | 95,66% |
| E1 | 91,99% | 89,53% | 98,72% | 93,90% |
| Selisih | -2,56% | -5,65% | +2,57% | -1,76% |

Satu citra uji bernilai 0,16 poin. Selisih di bawah 1 poin (±6 citra) belum boleh disebut perbaikan[cite: 2].

### Metrik Tambahan & Confusion Matrix (E1)

* **AUC (Label):** `0.8974358974358975` (`89,74%`)[cite: 1]
* **AUC (Prob):** `0.9797939951786105` (`97,98%`)[cite: 1]
* **True Positive (TP):** 385[cite: 1]
* **True Negative (TN):** 189[cite: 1]
* **False Positive (FP):** 45[cite: 1]
* **False Negative (FN):** 5[cite: 1]
* **Total Sampel Uji:** 624 ($385 + 189 + 45 + 5$)[cite: 1, 2]

## Analisis dan keterbatasan

* **Status Hipotesis:** Berdasarkan hasil evaluasi pada 624 citra uji, **E1 belum menunjukkan perbaikan keseluruhan** dibandingkan Baseline. Meskipun **Recall** naik sebesar **+2,57 poin** (±16 citra, melampaui ambang 1 poin), **Accuracy** turun **-2,56 poin** (±16 citra), **Precision** turun **-5,65 poin** (±35 citra), dan **F1-score** turun **-1,76 poin** (±11 citra)[cite: 1, 2].
* **Dugaan Penyebab:** Model E1 cenderung lebih agresif memprediksi kelas positif sehingga menghasilkan **TP tinggi (385)** dan **FN sangat rendah (5)**, namun dibarengi lonjakan **FP (45)** yang menurunkan Precision dan keseluruhan F1/Accuracy[cite: 1, 2]. Tingginya `auc_prob` (`0.9798`) dibanding `auc_label` (`0.8974`) juga mengindikasikan pemilihan *threshold* klasifikasi atau kalibrasi probabilitas pada E1 masih dapat dioptimalkan[cite: 1].
* **Kurva Latih:** *(Lampirkan grafik/catatan kurva loss dan metrik pelatihan E1 vs Baseline di sini)*[cite: 2].
* **Keterbatasan Eksperimen:** Evaluasi ini hanya dilakukan pada **satu kali pelatihan (`seed 42`)** pada **satu test set (624 citra)**, sehingga variansi antar-*seed* atau *split* data belum terukur[cite: 2]. Selain itu, analisis *threshold* tuning dan *error analysis* pada 45 kasus *false positive* belum dilakukan secara mendalam[cite: 1, 2].
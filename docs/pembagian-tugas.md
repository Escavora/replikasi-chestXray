# Pembagian Tugas dan Kontrak Kode

Tugas Besar Pembelajaran Mendalam (IF25-40401). Tim beranggotakan lima orang.
Pengumpulan akhir **Senin, 14 Desember 2026, 23.59 WIB**; presentasi **Rabu, 16 Desember**.

Dokumen ini adalah **acuan utama**. Versi PDF dibuat dari berkas `.md`; kalau keduanya berbeda, yang berlaku berkas `.md`.

## 1. Anggota

Isi nama dan username, lalu pakai huruf perannya di seluruh dokumen.

| Peran | Nama | Username GitHub | Pemeriksa kodenya | Pengganti bila berhalangan |
|----------------|------------|------------|--------|--------|
| A: Data | | | C | E |
| B: Model | | | D | C |
| C: Pelatihan | | | E | B |
| D: Evaluasi dan XAI | | | A | E |
| E: Protokol dan integrasi | | | B | D |

Pemeriksa membaca commit pemilik, menjalankan cek lulusnya, dan memberi tahu pemilik kalau ada yang salah. Pemeriksa **tidak** mengubah file itu sendiri. Pengganti baru boleh mengubah file jika pemilik menyetujui di grup, atau pemilik tidak bisa dihubungi sampai melewati tenggat.

## 2. Tugas per orang

Setiap orang memegang: satu bagian kode, satu pekerjaan tambahan, satu bagian laporan, slide, dan bagian video sendiri.

| Peran | File milik sendiri | Pekerjaan tambahan | Bagian laporan | Topik tanya jawab utama |
|----|------------------|--------------|--------------|--------------|
| A | `src/data.py`, `notebooks/e2_augmentasi.ipynb` | E2: augmentasi lebih kaya | Dataset dan pra-pemrosesan | Data sampai siap dilatih |
| B | `src/model.py`, `notebooks/e3_mobilenetv2.ipynb` | E3: MobileNetV2 | Metode | Definisi model |
| C | `src/train.py`, `notebooks/e1_class_weight.ipynb` | E1: class weight | Pengaturan pelatihan | Pelatihan dan validasi |
| D | `src/evaluate.py`, `src/xai.py`, `notebooks/xai.ipynb` | Grad-CAM (dan LIME bila wajib) | Hasil dan analisis kesalahan | Pengujian model |
| E | `src/summary.py`, `notebooks/main.ipynb`, `README.md`, `PAPER_TO_CODE.md`, `requirements.txt` | Baseline dua protokol, folder bersama Drive | Abstrak, pendahuluan, pembahasan, kesimpulan | Protokol agar sebanding dengan paper |

Aturan kepemilikan: **hanya pemilik yang mengubah filenya.** Butuh perubahan di file orang lain? Minta ke pemiliknya.

Topik "modifikasi untuk peningkatan kinerja" dipegang bersama oleh A, B, dan C. Semua anggota tetap bisa ditanya bagian mana pun.

`CHANGELOG.md` diubah semua orang, hanya dengan menambah baris miliknya sendiri.

## 3. Eksperimen

Semua eksperimen berangkat dari `baseline_split` dan **hanya mengubah satu hal**.

| Nama run | Arsitektur | Validasi | Augmentasi | Class weight | Oleh |
|--------------|------------|------------|--------|--------|----|
| `baseline_author` | MobileNetV1 | `author` (test) | `paper` | tidak | E |
| `baseline_split` | MobileNetV1 | `split` (dari train) | `paper` | tidak | E |
| `e1_class_weight` | MobileNetV1 | `split` | `paper` | **ya** | C |
| `e2_augment` | MobileNetV1 | `split` | **`rich`** | tidak | A |
| `e3_mobilenetv2` | **MobileNetV2** | `split` | `paper` | tidak | B |

Aturan semua run:

- Seed 42. Kalau waktu cukup, ulangi dengan seed 43 dan 44, nama run diberi akhiran, mis. `e1_class_weight_s43`. Seed juga mengubah pembagian validasi.
- Pemilik run menjalankan pelatihan **dan** evaluasinya lewat notebook masing-masing. D memeriksa hasilnya.
- Semua run resmi memakai ZIP tim di Colab dengan GPU T4, bukan dataset Kaggle.
- Test set tidak dipakai untuk memilih apa pun, kecuali pada `baseline_author` yang sengaja meniru kode penulis.
- Pilihan V1 dan dua protokol validasi masih menunggu konfirmasi dosen.

### Pertanyaan dan hipotesis tiap eksperimen

| Run | Pertanyaan | Dugaan | Yang dilihat |
|--------------|------------------|------------------|----------------|
| `e1_class_weight` | Apakah bobot kelas mengurangi normal yang ditebak pneumonia? | precision naik, recall bisa turun | precision, recall, fp, fn |
| `e2_augment` | Apakah variasi data latih yang lebih kaya membantu di test? | accuracy dan F1 naik | accuracy, F1, jarak loss latih dan validasi |
| `e3_mobilenetv2` | Apakah V2, yang disebut paper, lebih baik daripada V1? | belum ada dugaan | accuracy, F1, jumlah parameter |

### Cara menyimpulkan hasil

- Bandingkan dengan `baseline_split`, bukan dengan angka paper.
- Satu citra test setara 0,16 poin persentase (624 citra). Dengan satu seed, selisih sekitar 1–2 poin bisa berasal dari kebetulan: tulis "belum dapat disimpulkan", jangan "lebih baik".
- Hasil yang tidak naik tetap dilaporkan, dengan dugaan penyebabnya.
- `baseline_author` dan `baseline_split` berbeda dalam **dua** hal: data validasi, dan jumlah data latih (5.232 lawan 4.682 citra). Sebutkan keduanya saat membandingkan.

## 4. Kontrak antar-file

Nama, argumen, dan nilai balik di bawah ini **disepakati di awal**. Kalau perlu diubah: usulkan di grup, tunggu persetujuan semua pemakainya, E memperbarui dokumen ini, baru pemilik mengubah kodenya.

### Aliran

```
data.py  --+
           +--> train.py --> results/<run>/ --> evaluate.py --> summary.py
model.py --+                      |
                                  +--> xai.py
```

### Ketetapan bersama

- Label: `0 = NORMAL`, `1 = PNEUMONIA`. Kelas positif adalah pneumonia.
- Citra: RGB, 224 × 224. Label: one-hot dua kolom.
- Konstanta didefinisikan sekali di `data.py`, file lain mengimpornya.
- Nilai argumen yang tidak dikenal (mis. `augment="kaya"`) harus memunculkan `ValueError`, bukan diam-diam memakai nilai lain.
- Jalur citra yang disimpan di file hasil bersifat relatif terhadap `DATA_DIR` dengan garis miring biasa, mis. `test/NORMAL/IM-0001-0001.jpeg`.

### `src/data.py` (A)

```python
DATA_DIR: Path
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
CLASS_NAMES = ("NORMAL", "PNEUMONIA")

def list_files(split: str) -> list[tuple[Path, int]]:
    """split: "train" atau "test". Daftar (path, label), terurut."""

def patient_id(path: Path) -> str:
    """"person1954_bacteria_4886.jpeg" -> "person1954";
    "NORMAL2-IM-1427-0001.jpeg" -> "NORMAL2-IM-1427"."""

def split_by_patient(items, val_fraction: float = 0.1, seed: int = SEED):
    """-> (train_items, val_items). Satu pasien hanya ada di satu sisi.

    val_fraction dihitung dari jumlah pasien, terpisah untuk tiap kelas.
    Seed yang sama harus menghasilkan pembagian yang sama persis.
    """

def make_dataset(items, preprocess, augment: str = "none", shuffle: bool = False,
                 batch_size: int = BATCH_SIZE, seed: int = SEED) -> tf.data.Dataset:
    """augment: "none", "paper" (zoom 0,1), atau "rich" (E2).
    Menghasilkan (gambar [B,224,224,3] sudah di-preprocess, label [B,2])."""

def load_datasets(preprocess, val_mode: str = "split", augment: str = "paper",
                  batch_size: int = BATCH_SIZE, seed: int = SEED) -> dict:
    """val_mode: "split" (validasi dari train) atau "author" (validasi = test).

    Kunci hasil:
      "train", "val", "test"  tf.data.Dataset; val dan test tanpa augmentasi dan tanpa diacak
      "train_labels"          list[int], untuk class weight
      "test_items"            list[(path, label)], urutannya sama dengan "test"
    """
```

**Rincian `list_files`**

- Hanya file `*.jpeg` di `DATA_DIR/<split>/NORMAL` dan `.../PNEUMONIA`.
- Urutan: NORMAL dulu lalu PNEUMONIA, masing-masing diurutkan berdasarkan nama file. Urutan ini harus sama di Windows dan Colab.

**Rincian `patient_id`**

- Pneumonia: bagian `person<angka>` di awal nama.
- Normal: `IM-<angka>` atau `NORMAL2-IM-<angka>`. Contoh: `IM-0001-0001.jpeg` menjadi `IM-0001`.
- Nama di luar pola itu memunculkan `ValueError`.

**Rincian `split_by_patient`** (ikuti persis supaya angkanya sama)

1. Buat satu `random.Random(seed)`.
2. Untuk label 0 lalu label 1: kumpulkan id pasien unik, urutkan, kocok dengan objek acak tadi.
3. Ambil `round(jumlah_pasien * val_fraction)` pasien pertama sebagai validasi.
4. Kembalikan kedua daftar dalam urutan aslinya.

**Rincian `make_dataset`**, urutan operasi:

1. Baca file, decode menjadi 3 kanal.
2. Ubah ukuran ke 224 × 224 dengan interpolasi `nearest`.
3. Augmentasi (hanya bila diminta), pada nilai piksel 0–255.
4. Terapkan `preprocess`.
5. Label menjadi one-hot, lalu batch. Batch terakhir yang tidak penuh tetap dipakai.

Jika `shuffle=True`: kocok seluruh daftar, berbeda tiap epoch, dengan `seed`.

**Nilai augmentasi**

| `augment` | Operasi |
|--------|------------------------------|
| `none` | tidak ada |
| `paper` | `RandomZoom((-0.1, 0.1), (-0.1, 0.1), fill_mode="nearest")` |
| `rich` | `paper`, ditambah `RandomRotation(10/360)`, `RandomTranslation(0.1, 0.1)`, `RandomBrightness(0.1, value_range=(0, 255))`; semua `fill_mode="nearest"` bila tersedia |

Tanpa pembalikan horizontal: letak jantung punya arti. Nilai `rich` adalah usulan awal; A boleh mengubahnya sampai 10 Des, **sebelum** E2 dilatih, lalu memperbarui tabel ini.

**Rincian `load_datasets`**

| `val_mode` | Data latih | Data validasi | Test |
|--------|------------------|------------------|--------|
| `split` | hasil `split_by_patient` | hasil `split_by_patient` | 624 |
| `author` | seluruh `train/` (5.232) | sama dengan test (624) | 624 |

Hanya data latih yang dikocok dan diaugmentasi.

**Cek lulus A**

- `list_files("train")` berisi 5.232 item (1.349 normal, 3.883 pneumonia); `list_files("test")` berisi 624 (234 dan 390).
- Seed 42, mode `split`: latih **4.682** citra (1.209 normal, 3.473 pneumonia), validasi **550** (140 dan 410). Pasien validasi: 122 dari 1.219 (normal), 164 dari 1.642 (pneumonia).
- Tidak ada pasien yang muncul di latih dan validasi.
- Satu batch: gambar `(32, 224, 224, 3)` float32 dalam rentang -1 sampai 1, label `(32, 2)`.

### `src/model.py` (B)

```python
ARCHS = ("mobilenet_v1", "mobilenet_v2")

def get_preprocess(arch: str):
    """Fungsi preprocess_input milik arsitektur tersebut."""

def build_model(arch: str = "mobilenet_v1", weights: str | None = "imagenet") -> keras.Model:
    """Model belum di-compile. Input (224, 224, 3), output (2,) softmax."""
```

**Rincian**

- `get_preprocess` mengembalikan `preprocess_input` dari modul `keras.applications.mobilenet` (V1) atau `keras.applications.mobilenet_v2` (V2).
- Dasar: `MobileNet` atau `MobileNetV2` dengan `include_top=False`, `input_shape=(224, 224, 3)`, `weights=weights`.
- Head: GlobalAveragePooling2D → Dropout 0,5 → Dense 256 (ReLU, `kernel_regularizer="l2"` yaitu 0,01, `he_normal`) → Dropout 0,5 → Dense 2 softmax.
- Sambungkan head langsung ke `base.output`. **Jangan** membungkus model dasar sebagai satu layer: nomor layer berubah dan Grad-CAM tidak menemukan layernya.
- `weights=None` dipakai untuk uji cepat tanpa mengunduh bobot.

**Pembekuan layer**

| Arsitektur | Dibekukan | Total layer model | Status |
|------------|------------------------|----------|------------|
| V1 | `model.layers[:53]` | 91 | mengikuti kode penulis |
| V2 | `model.layers[:81]` (sampai `block_8_add`) | 159 | **usulan**: setara V1, dilatih mulai blok ke-9 |

Layer setelah batas itu dilatih, termasuk BatchNormalization, seperti kode penulis. B memastikan usulan V2 paling lambat 10 Des dan mencatatnya di `PAPER_TO_CODE.md`.

**Cek lulus B**

- V1: 91 layer, output `(None, 2)`, 53 layer pertama `trainable=False`, sisanya `True`.
- V2: output `(None, 2)`; pembekuan sesuai tabel.
- Layer `conv_pw_13_relu` (V1) dan `out_relu` (V2) bisa diambil dengan `model.get_layer`.

### `src/train.py` (C)

```python
RESULTS_DIR: Path   # <root>/results

def compute_class_weights(labels: list[int]) -> dict[int, float]:
    """Bobot kelas k = jumlah_total / (2 * jumlah_kelas_k).

    Contoh: [0, 0, 0, 1] -> {0: 0.667, 1: 2.0}.
    """

def run(name: str, arch: str = "mobilenet_v1", val_mode: str = "split",
        augment: str = "paper", class_weight: bool = False,
        seed: int = SEED, epochs: int = 20) -> Path:
    """Latih lalu kembalikan folder results/<name>/."""
```

Baris perintah:

```bash
python src/train.py --name baseline_split
python src/train.py --name baseline_author --val-mode author
python src/train.py --name e1_class_weight --class-weight
python src/train.py --name e2_augment --augment rich
python src/train.py --name e3_mobilenetv2 --arch mobilenet_v2
```

**Urutan di dalam `run`**

1. `keras.utils.set_random_seed(seed)`. Hasil di GPU tetap bisa sedikit berbeda antar-pelatihan.
2. `load_datasets(get_preprocess(arch), val_mode, augment, seed=seed)`.
3. `build_model(arch)`.
4. Compile: `Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999)`, loss `categorical_crossentropy`, metrik `accuracy`.
5. `fit` dengan callback di bawah; `class_weight` diisi hanya bila diminta.
6. Tulis `config.json` dan `history.csv`.

| Callback | Pengaturan |
|----------------|------------------------------|
| `ReduceLROnPlateau` | `monitor="val_loss"`, `factor=0.2`, `patience=1`, `min_delta=0.0001` |
| `EarlyStopping` | `monitor="val_loss"`, `patience=3`, `restore_best_weights=True` |
| `ModelCheckpoint` | `model.keras`, `monitor="val_loss"`, `save_best_only=True` |

Isi `results/<name>/` yang ditulis `train.py`:

| File | Isi |
|------------|------------------------------|
| `config.json` | kunci: `name, arch, val_mode, augment, class_weight, seed, epochs` |
| `history.csv` | kolom `epoch, loss, accuracy, val_loss, val_accuracy, lr`; `epoch` mulai dari 1. Keras 3 menamai laju belajar `learning_rate`: ganti menjadi `lr` |
| `model.keras` | model dengan `val_loss` terendah (tidak masuk git) |

Menjalankan ulang dengan nama yang sama akan menimpa isi folder. Jangan memakai ulang nama run yang hasilnya sudah di-commit tanpa memberi tahu grup.

**Cek lulus C**

- `compute_class_weights([0, 0, 0, 1])` menghasilkan `{0: 0.667, 1: 2.0}` (dibulatkan).
- Pada data latih mode `split` seed 42: `{0: 1.9363, 1: 0.6741}`.
- `run("uji", epochs=1)` menghasilkan ketiga file. Hapus `results/uji/` setelahnya.

### `src/evaluate.py` (D)

```python
def predict(run_dir: Path):
    """-> (paths, y_true, prob_pneumonia) pada test set.
    Arsitektur dibaca dari config.json."""

def compute_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """Kunci: accuracy, precision, recall, f1, auc, tn, fp, fn, tp.
    Ditebak pneumonia jika prob > threshold (sama dengan argmax di kode penulis).
    Nilai metrik 0..1. AUC dihitung dari probabilitas."""

def evaluate(run_dir: Path) -> dict:
    """Menulis metrics.json, predictions.csv (path, label, prob_pneumonia),
    confusion_matrix.png, dan roc.png ke run_dir."""
```

```bash
python src/evaluate.py --name baseline_split
```

**Rincian**

- `predict`: muat `run_dir/model.keras`, baca `arch` dari `config.json`, pakai `list_files("test")` dan `make_dataset(..., augment="none", shuffle=False)`. `prob_pneumonia` adalah keluaran indeks 1.
- `compute_metrics`: nilai metrik bertipe `float`, hitungan bertipe `int`. Jika tidak ada tebakan pneumonia, precision bernilai 0.
- `evaluate`: mengembalikan kamus yang sama dengan isi `metrics.json`, dan mencetak empat metrik utama.
- `confusion_matrix.png`: baris = label sebenarnya, kolom = tebakan, dengan nama kelas.
- `roc.png`: kurva ROC dengan nilai AUC di legenda.
- Untuk laporan, hitung juga AUC dari label tebakan (cara penulis) supaya bisa dibandingkan dengan 0,88. Nilai ini tidak masuk `metrics.json`.

**Cek lulus D**

- `compute_metrics([0,0,1,1], [0.1,0.6,0.4,0.9])`: accuracy, precision, recall, F1 = 0,5; AUC = 0,75; tn = fp = fn = tp = 1.
- Probabilitas tepat 0,5 ditebak NORMAL.
- `predictions.csv` berisi 624 baris data, dan `tn + fp + fn + tp = 624`.

### `src/xai.py` (D)

```python
def grad_cam(model, image, class_index: int | None = None,
             layer_name: str = "conv_pw_13_relu"):
    """image: satu citra yang sudah di-preprocess. -> heatmap 2D bernilai 0..1."""

def save_examples(run_dir: Path, n: int = 4) -> None:
    """Simpan contoh Grad-CAM ke run_dir/xai/, termasuk contoh yang salah tebak."""
```

**Rincian**

- `image` berbentuk `(224, 224, 3)`; hasil berbentuk `(224, 224)` (diperbesar dari peta 7 × 7).
- `class_index=None` berarti kelas dengan probabilitas tertinggi.
- Hitung gradien dari skor **sebelum softmax** (muat salinan model, ganti aktivasi layer terakhir menjadi linear). Gradien dari probabilitas mendekati nol saat model sangat yakin.
- Layer: `conv_pw_13_relu` untuk V1, `out_relu` untuk V2.
- `save_examples` membaca `predictions.csv`, jadi `evaluate` harus sudah dijalankan. Untuk `n=4`: satu benar-positif, satu benar-negatif, satu salah-positif, satu salah-negatif, masing-masing yang paling yakin. Kategori kosong dilewati.
- Nama file: `tp_<nama>.png`, `tn_<nama>.png`, `fp_<nama>.png`, `fn_<nama>.png`, berisi heatmap di atas citra asli.
- LIME belum ada di `requirements.txt`. Tambahkan hanya jika dosen mewajibkan.

**Cek lulus D (XAI)**

- Hasil `grad_cam` berukuran `(224, 224)`, nilainya 0 sampai 1, dan sama jika dipanggil dua kali.

### `src/summary.py` (E)

```python
PAPER_METRICS = {"accuracy": 0.9103, "precision": 0.8813, "recall": 0.9897, "f1": 0.9324}

def achievement(value: float, paper: float) -> str:
    """"Tercapai" (>= 95%), "Mendekati" (>= 90%), atau "Belum mencapai ambang"."""

def summarize(results_dir: Path):
    """Gabungkan semua metrics.json -> results/summary.csv dan kembalikan tabelnya."""
```

**Rincian**

- `achievement` memakai rasio `value / paper`.
- `summarize` membaca `results/*/metrics.json`; folder tanpa file itu dilewati.
- Kolom: `run, accuracy, precision, recall, f1, auc, tn, fp, fn, tp, status_accuracy, status_precision, status_recall, status_f1`, diurutkan berdasarkan `run`.

**Cek lulus E**

- Dengan `paper = 0.9103`: nilai 0,87 menjadi "Tercapai" (95,57%), 0,83 "Mendekati" (91,18%), 0,80 "Belum mencapai ambang" (87,88%).
- `summarize` pada folder tanpa run tidak error.

### Bekerja tanpa saling menunggu

- **C** menguji `train.py` dengan dataset acak berbentuk sama sebelum `data.py` jadi.
- **D** menguji `compute_metrics` dengan label dan probabilitas buatan.
- **E** menguji `summary.py` dengan `metrics.json` buatan, lalu menghapusnya.

## 5. Hal teknis yang wajib diperhatikan

| Untuk | Hal |
|------|--------------------------------------------|
| C | Di Keras 3, argumen `decay` pada Adam **diabaikan**, dan `LearningRateSchedule` **tidak bisa digabung** dengan `ReduceLROnPlateau`. Kode penulis memakai keduanya (decay 0,0001). Usulan: tanpa decay, catat sebagai perbedaan di `PAPER_TO_CODE.md`. |
| A, D | Kode penulis mengubah ukuran citra dengan interpolasi `nearest`. Pakai yang sama. |
| A | `ImageDataGenerator` sudah usang. Augmentasi memakai layer Keras; catat bahwa hasilnya tidak identik. |
| A, E | Salinan dataset tim berisi 5.232 citra di `train/`; kode penulis memakai 5.216 (versi Kaggle memisahkan folder `val/`). Paper menyebut total 5.863, salinan tim 5.856. |
| A, E | 170 nomor `person…` pneumonia muncul di `train/` **dan** `test/`. Belum jelas apakah itu pasien yang sama atau penomoran yang diulang. Periksa, dan sebutkan di laporan. |
| D | Penulis menghitung AUC (0,88) dari label hasil tebakan, bukan probabilitas. |
| Semua | Berkas di Colab hilang saat sesi berakhir. Sel terakhir tiap notebook menyalin hasil ke folder bersama `MyDrive/hasil/` (dibuat E, dibagikan ke semua sebagai Editor). |

## 6. Keputusan terbuka

| Hal | Oleh | Batas | Kalau jawabannya lain |
|----------------------|----|------|------------------------------|
| Baseline V1 atau V2 (tanya dosen) | E | 9 Des | Jika V2: `baseline_*` memakai V2 dan E3 menjadi fine-tuning dua tahap |
| Protokol validasi (tanya dosen) | E | 9 Des | Hanya mengubah run mana yang dilaporkan sebagai capaian |
| Metrik utama: satu atau keempatnya (tanya dosen) | E | 9 Des | Mengubah cara menulis kesimpulan |
| XAI wajib atau tidak (tanya dosen) | E | 9 Des | Jika tidak: D mengganti dengan analisis ambang keputusan pada data validasi (perlu fungsi baru, ubah kontrak dulu) |
| Tanpa `decay` pada Adam | C | 9 Des | Catat pengganti yang dipakai |
| Nilai augmentasi `rich` | A | 10 Des | Perbarui tabel di bagian 4 |
| Pembekuan layer V2 | B | 10 Des | Perbarui tabel di bagian 4 |

## 7. Jadwal

| Tanggal | A | B | C | D | E |
|--------|----------|----------|----------|----------|----------|
| 8 Des | `list_files`, `patient_id`, `split_by_patient` | `build_model` V1 | kerangka `run` | `compute_metrics` | kerangka `summary.py`, undang anggota, siapkan Drive |
| 9 Des | `make_dataset`, `load_datasets` | `get_preprocess` | latih 1–2 epoch | `evaluate` | coaching clinic: tanyakan ke dosen |
| 10 Des | augmentasi `rich` | V2 | class weight | Grad-CAM | **baseline selesai** |
| 11 Des | latih E2 | latih E3 | latih E1 | periksa hasil semua run | tabel ringkasan |
| 12 Des | bagian laporan | bagian laporan | bagian laporan | gambar dan XAI | gabungkan laporan |
| 13 Des | slide, rekam | slide, rekam | slide, rekam | slide, rekam | edit video |

- **14 Des:** semua menguji dari clone bersih, beri tag `v1.0`, kumpulkan sebelum 23.59 WIB. Targetkan selesai siang hari.
- **15 Des:** latihan tanya jawab silang.
- **16 Des:** presentasi.

Tertinggal dari jadwal? Kabari grup **hari itu juga**, sebutkan siapa yang ikut tertahan.

## 8. Luaran dan penilaian

| Komponen | Bobot | Nilai penuh bila |
|----------------------|------|--------------------------------------------|
| Reproduksi model | 30% | model sesuai paper, kode lengkap dan bisa dijalankan dari README, capaian ≥ 95% angka paper; selisih dijelaskan dengan bukti |
| Video penjelasan di YouTube | 20% | maksimal 15 menit, setiap anggota tampil menjelaskan bagiannya, jelas, hasil ditafsirkan |
| Laporan teknis dan repository | 20% | lengkap, ringkas, gambar dan tabel informatif, sitasi benar |
| Presentasi dan tanya jawab | 30% | jelas, tepat waktu, tiap anggota mampu menjelaskan kodenya |

- Nilai individu = nilai kelompok × faktor kontribusi (0–1).
- Capaian 90% sampai < 95%: komponen reproduksi maksimal 85%. Di bawah 90%: maksimal 60% dan analisis penyebab wajib.
- Terlambat: −10% per hari, maksimal 3 hari.

### Laporan IEEE (4–6 halaman, target 5)

| Bagian | Penulis | Perkiraan |
|------------------------------|------------|----------|
| Abstrak dan pendahuluan | E | 0,75 hlm |
| Dataset dan pra-pemrosesan | A | 0,75 hlm |
| Metode | B | 0,75 hlm |
| Pengaturan pelatihan | C | 0,5 hlm |
| Hasil dan analisis kesalahan | D | 1 hlm |
| Hasil E1, E2, E3 (satu paragraf per eksperimen) | C, A, B | 0,5 hlm |
| Pembahasan dan kesimpulan | E | 0,5 hlm |
| Referensi | E | 0,25 hlm |

Pakai templat dari dosen. Wajib disitasi: paper rujukan, dataset, dan arsitektur yang dipakai.

### Video (maksimal 15 menit, target 13–14)

Pembuka 30 detik (E), lima bagian masing-masing sekitar 2,5 menit (A, B, C, D, E), penutup 30 detik (E). Rekam dengan layar menampilkan kode dan hasil sendiri.

### Presentasi (5 menit inti, 10 menit tanya jawab)

Satu menit per orang, 1–2 slide per orang. Latih dengan pengatur waktu.

### Persiapan tanya jawab

Tiap orang harus bisa menjawab pertanyaan bagiannya, dan memahami garis besar bagian lain.

| Bagian | Contoh pertanyaan |
|------------|--------------------------------------------|
| Data | Mengapa validasi dipisah per pasien? Mengapa tidak ada pembalikan horizontal? |
| Model | Apa beda MobileNetV1 dan V2? Mengapa 53 layer dibekukan? Apa guna dropout? |
| Pelatihan | Apa yang dilakukan early stopping dan `ReduceLROnPlateau`? Bagaimana bobot kelas dihitung? |
| Evaluasi | Mengapa accuracy saja tidak cukup? Apa beda precision dan recall di sini? |
| Peningkatan | Eksperimen mana yang membantu, dan apa buktinya? |
| Protokol | Mengapa memakai test set sebagai validasi bermasalah? Mengapa hasil kalian berbeda dari paper? |

## 9. Selesai berarti

- [ ] Semua cek lulus untuk fungsi milik sendiri terpenuhi.
- [ ] `PAPER_TO_CODE.md`: baris bagian sendiri berstatus selesai.
- [ ] Kode bisa dijalankan orang lain hanya dengan mengikuti README.
- [ ] Hasil run tersimpan di `results/<run>/` dan sudah di-push (tanpa `model.keras`).
- [ ] Bagian laporan, slide, dan video selesai.
- [ ] Sudah menjelaskan kodenya ke minimal satu anggota lain.

## 10. Cara commit

- Commit langsung ke `main`, dengan akun GitHub masing-masing. Nilai individu bergantung pada kontribusi.
- Format pesan: `<type>(<scope>): <subject>`, bahasa Inggris, mis. `feat(data): add patient-level validation split`.
- Satu commit untuk satu perubahan. Jalankan `git pull --rebase` sebelum push.
- Jika commit memengaruhi hasil, tulis metrik, seed, dan konfigurasi di isi pesannya.
- Setelah commit yang mengubah perilaku, catat di `CHANGELOG.md` lewat commit `docs(changelog): ...`, dengan format ``- `YYYY-MM-DD HH:MM WIB` — <deskripsi> (hash, @username)``.
- Jangan commit dataset, `model.keras`, atau `kaggle.json`.
- Langkah rinci, termasuk cara mengatasi konflik, ada di `docs/alur-kerja.pdf`.

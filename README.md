# GhostNetV2-Depth: Real-Time Monocular Depth Estimation

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<username-github>/<nama-repo>/blob/main/notebooks/GhostNetFinal.ipynb)

Model estimasi kedalaman monokular (*monocular depth estimation*) ultra-ringan berbasis **GhostNetV2**, **Decoupled Fully Connected (DFC) Attention**, dan **Lite-ASPP** yang dilatih pada dataset **NYU Depth V2**. Dirancang agar efisien untuk inferensi *real-time* (sekitar **0,338 juta parameter** pada model usulan), repositori ini dilengkapi skrip demo kamera interaktif dengan *post-processing* **Fast 3-Channel Color Guided Upsampling** untuk menajamkan tepi objek pada resolusi penuh.

---

## Fitur Utama

* **Arsitektur Ultra-Ringan:** Menggabungkan *backbone* GhostNetV2 3-tahap dengan *decoder* kedalaman ringan berbasis *skip connection*, menghasilkan bobot model hanya sekitar **1,4 MB** (`ghostnet_depth_model_aspp.pth`).
* **Pembandingan Ablasi Secara Langsung:** Mendukung pergantian model secara *real-time* (tombol `1`, `2`, `3`) untuk membandingkan langsung performa **Model Usulan (DFCA + Lite-ASPP)**, **Baseline + DFCA**, dan **Baseline (Tanpa DFCA)**.
* **Penajaman Tepi Resolusi Penuh:** Menerapkan **Fast 3-Channel Color Guided Upsampling** (He & Sun, 2015) berbasis warna RGB kamera secara langsung untuk menyelaraskan kontur peta kedalaman tanpa membebani latensi secara signifikan.
* **Pembacaan Jarak Metrik Interaktif:** Klik area mana pun pada layar untuk mengukur jarak objek dalam satuan meter (dihitung dari median *patch* `5×5` piksel pada titik *crosshair* `+`).
* **Dukungan Sumber Kamera Fleksibel:** Dapat dijalankan menggunakan *webcam* bawaan/USB maupun kamera ponsel secara nirkabel melalui **DroidCam**.

---

## Arsitektur Model

Pipeline jaringan menerima citra RGB berukuran `224×224` (skala `[0, 1]`) dan menghasilkan peta kedalaman metrik dalam rentang `0,1–10,0 meter`:

1. **GhostNetV2Backbone:** Terdiri dari 3 tahap ekstraksi fitur (`32 → 64 → 128` kanal) menggunakan `GhostModule` (*primary* `1×1` *conv* + *cheap* `3×3` *depthwise conv*).
2. **DFCAttention:** Modul atensi *depthwise* terpisah horizontal (`1×5`) dan vertikal (`5×1`) untuk menangkap dependensi spasial jarak jauh dengan biaya komputasi rendah.
3. **LiteASPP:** Blok *bottleneck* multi-skala yang menggabungkan konvolusi `1×1`, *dilated convolution* `3×3` (*dilation* = 2), dan *global average pooling* guna memperkaya konteks spasial sebelum tahap *decoding*.
4. **LightweightDepthDecoder:** Melakukan *upsampling bilinear* bertahap (`2×`) yang digabungkan dengan *skip connection* (`f2` dan `f1`) hingga menghasilkan peta kedalaman 1-kanal.

<!-- Opsional: Aktifkan baris di bawah setelah menaruh diagram arsitektur di folder assets/ -->
<!--
<p align="center">
  <img src="assets/architecture.png" alt="Diagram Arsitektur GhostNetV2-Depth" width="85%">
</p>
-->

---

## Hasil Evaluasi & Studi Ablasi (NYU Depth V2)

Perbandingan tiga varian model yang tersedia di folder `weights/` pada data evaluasi NYU Depth V2:

| Varian Model | Berkas Bobot | Ukuran File | Parameter | RMSE (m) ↓ | Abs Rel ↓ | $\delta < 1.25$ ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Tanpa DFCA)** | `ghostnet_baseline_nodfca.pth` | ~444 KB | 0,104M | 1.0027 | 0.3344	 | 47,79% |
| **Baseline + DFCA** | `ghostnet_baseline_dfca.pth` | ~473 KB | 0,107M | 0.9474 | **0.3004** | 51,61% |
| **Usulan (DFCA + Lite-ASPP)** | `ghostnet_depth_model_aspp.pth` | ~1,40 MB | **0,338M** | **0.8683** | 0.3072 | **55,71%** |

<!-- Opsional: Aktifkan baris di bawah untuk menampilkan perbandingan visual RGB vs Ground Truth vs Prediksi -->
<!--
<p align="center">
  <img src="assets/qualitative_comparison.png" alt="Perbandingan Kualitatif NYU Depth V2" width="90%">
</p>
-->

---

## Struktur Repositori

```text
ghostnetv2-depth-estimation/
├── src/
│   ├── GhostNetFinal.ipynb                # Notebook pelatihan, ablasi, dan evaluasi (Colab)
│   └── realtime_webcam_depth.py           # Skrip inferensi kamera real-time
├── weights/
│   ├── ghostnet_depth_model_aspp.pth      # Model Usulan (Baseline + DFCA + Lite-ASPP) [Wajib]
│   ├── ghostnet_baseline_dfca.pth         # Varian Ablasi: Baseline + DFCA [Opsional]
│   └── ghostnet_baseline_nodfca.pth       # Varian Ablasi: Baseline Tanpa DFCA [Opsional]
├── requirements.txt                       # Daftar dependensi Python
├── .gitignore
└── README.md
```

> **Catatan:** Model utama yang dimuat saat program pertama kali berjalan adalah `weights/ghostnet_depth_model_aspp.pth`. Berkas `ghostnet_baseline_dfca.pth` dan `ghostnet_baseline_nodfca.pth` akan otomatis ikut dimuat apabila berada di folder yang sama agar Anda dapat berpindah varian lewat tombol `1`, `2`, dan `3`.

---

## Prasyarat & Instalasi

### Prasyarat
* **Python 3.9 atau lebih baru**
* Kamera *webcam* internal/eksternal **atau** aplikasi **DroidCam** di ponsel
* *(Opsional)* GPU NVIDIA dengan dukungan CUDA untuk inferensi lebih cepat (program otomatis beralih ke CPU jika CUDA tidak tersedia)

### Langkah Instalasi

1. **Clone repositori dan masuk ke direktori proyek:**
   ```bash
   git clone [https://github.com/](https://github.com/)<username-github>/<nama-repo>.git
   cd <nama-repo>
   ```

2. **(Disarankan) Buat dan aktifkan *virtual environment*:**
   * **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   * **Windows (Command Prompt):**
     ```cmd
     python -m venv venv
     venv\Scripts\activate
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Pasang dependensi:**
   * **Untuk CPU:**
     ```bash
     pip install -r requirements.txt
     ```
   * **Untuk GPU NVIDIA (CUDA):**
     Pasang PyTorch sesuai versi CUDA perangkat Anda dari [pytorch.org](https://pytorch.org/get-started/locally/), lalu pasang OpenCV dan NumPy:
     ```bash
     pip install opencv-python numpy
     ```

---

## Cara Menjalankan Demo Real-Time

Periksa seluruh argumen baris perintah (*CLI arguments*) yang didukung dengan perintah:

```bash
python src/realtime_webcam_depth.py --help
```

### Daftar Argumen CLI

| Argumen | Tipe | Default | Keterangan |
| :--- | :---: | :--- | :--- |
| `--weights` | `str` | `weights/ghostnet_depth_model_aspp.pth` | Path ke berkas bobot `.pth` utama (model usulan). |
| `--camera` | `str` | `"0"` | Indeks kamera (`0`, `1`, `2`) atau URL *stream* DroidCam. |
| `--input-size` | `int` | `224` | Resolusi input jaringan dalam piksel (`N×N`). |
| `--mirror` | *flag* | `False` | Mengaktifkan *flip* horizontal (berguna untuk kamera depan laptop). |

### Opsi A: Menggunakan *Webcam* Laptop atau Eksternal

Jalankan dengan pengaturan *default* (kamera indeks `0`):

```bash
python src/realtime_webcam_depth.py
```

Jika menggunakan kamera depan laptop dengan efek cermin (*mirror*) atau *webcam* USB eksternal di indeks `1`:

```bash
python src/realtime_webcam_depth.py --camera 1 --mirror
```

### Opsi B: Menggunakan Kamera HP melalui DroidCam

1. Pasang aplikasi **DroidCam** di ponsel Android/iOS Anda.
2. Hubungkan ponsel dan laptop/PC ke **jaringan Wi-Fi yang sama** (atau *hotspot* dari ponsel).
3. Buka aplikasi DroidCam dan catat alamat **WiFi IP** serta **Port** (umumnya `4747`).
4. Jalankan program dengan memasukkan URL *stream* ke argumen `--camera`:
   ```bash
   python src/realtime_webcam_depth.py --camera http://<IP_DROIDCAM>:4747/video
   ```

### Opsi C: Menggunakan Lokasi Bobot Kustom

```bash
python src/realtime_webcam_depth.py --weights path/ke/ghostnet_depth_model_aspp.pth
```

---

## Kontrol Interaktif (*Keyboard* & *Mouse*)

Saat jendela simulasi aktif, gunakan kontrol berikut:

| Input | Fungsi |
| :--- | :--- |
| **Klik Kiri *Mouse*** | Memindahkan titik ukur *crosshair* (`+`) ke objek mana pun pada panel RGB maupun peta kedalaman. |
| **`1`** | Mengaktifkan **Model Usulan** (`Baseline + DFCA + Lite-ASPP`). |
| **`2`** | Mengaktifkan varian **`Baseline + DFCA`** (jika berkas `.pth` tersedia). |
| **`3`** | Mengaktifkan varian **`Baseline (Tanpa DFCA)`** (jika berkas `.pth` tersedia). |
| **`G`** | Mengaktifkan/menonaktifkan **Fast 3-Channel Color Guided Upsampling** (`Color-GF: ON / OFF`). |
| **`C`** | Mengganti skala warna antara **`Scale: 0-10m`** (skala tetap) dan **`Scale: Auto`** (kontras adaptif). |
| **`M`** | Mengaktifkan/menonaktifkan *flip* horizontal (*mirror*). |
| **`R`** | Mengembalikan posisi titik ukur *crosshair* (`+`) ke tengah layar. |
| **`S`** | Menyimpan tangkapan layar penuh (RGB + Depth + Header + Colorbar) ke berkas `demo_depth_YYYYMMDD_HHMMSS.png`. |
| **`Q`** atau **`ESC`** | Menutup kamera dan menghentikan program. |

> **Tips:** Untuk pengujian dalam ruangan (jarak `1–4 m`), aktifkan **`Scale: Auto`** (`C`) dan **`Color-GF: ON`** (`G`) agar kontur objek serta gradasi kedalaman terlihat paling kontras.

---

## Penjelasan Tampilan Antarmuka

* **Panel Kiri:** Citra RGB kamera dilengkapi tanda `+` berwarna *cyan* dan label estimasi jarak (`X.XX m`).
* **Panel Kanan:** Peta kedalaman hasil prediksi dengan *colormap* **`Magma`** (warna **hitam/ungu gelap** menunjukkan objek **dekat**, sedangkan **oranye/kuning terang** menunjukkan area **jauh**).
* **Bilah *Colorbar* (Kanan):** Legenda skala jarak dalam meter yang menyesuaikan mode `0-10m` atau `Auto`.
* **Bilah *Header* (Atas):** Menampilkan varian model aktif, jarak presisi tiga desimal (`Depth: X.XXX m`), rata-rata *frame rate* (`FPS`), mode skala warna, serta status `Color-GF`.

---

## Pelatihan & Reproduksibilitas

Seluruh proses prapemrosesan data **NYU Depth V2**, definisi arsitektur, pelatihan ketiga varian ablasi, serta evaluasi kuantitatif dan kualitatif tersedia pada notebook [`notebooks/GhostNetFinal.ipynb`](notebooks/GhostNetFinal.ipynb). Notebook dapat dibuka langsung di Google Colab melalui lencana **Open In Colab** di bagian atas halaman ini.

---

## Pemecahan Masalah (*Troubleshooting*)

* **Kamera tidak terbuka / layar hitam:**
  * Pastikan tidak ada aplikasi lain (Zoom, OBS, *browser*, atau DroidCam Client PC) yang sedang mengunci perangkat kamera.
  * Untuk DroidCam, coba akses `http://<IP_DROIDCAM>:4747/video` di *browser* terlebih dahulu untuk memastikan koneksi Wi-Fi tidak terblokir *firewall*.
* **Error `FileNotFoundError` pada berkas `.pth`:**
  * Pastikan perintah dijalankan dari direktori *root* repositori atau arahkan argumen `--weights` ke lokasi berkas `.pth` yang benar.
* **Kecepatan *FPS* terasa lambat di CPU:**
  * Tekan **`G`** untuk menonaktifkan `Color-GF` guna memangkas beban pasca-pemrosesan, atau turunkan resolusi *stream* pada pengaturan DroidCam (misalnya ke `640×480`).
* **Estimasi jarak tertahan di atas `1,0 m` pada objek terlalu dekat:**
  * Perilaku ini merupakan karakteristik dataset **NYU Depth V2** (sensor Kinect v1 memiliki jarak minimum efektif sekitar `0,7–0,8 m` dan mayoritas adegan ruangan berada pada rentang `1,5–5,0 m`). Arahkan kamera ke adegan ruangan dengan perspektif lantai atau furnitur yang jelas untuk hasil terbaik.

---

## Referensi

* Tang, Y., Han, K., Guo, J., Xu, C., Xu, C., & Wang, Y. (2022). *GhostNetV2: Enhance Cheap Operation with Long-Range Attention*. NeurIPS 2022.
* He, K., & Sun, J. (2015). *Fast Guided Filter*. arXiv preprint arXiv:1505.00996.
* Silberman, N., Hoiem, D., Kohli, P., & Fergus, R. (2012). *Indoor Segmentation and Support Inference from RGBD Images (NYU Depth V2)*. ECCV 2012.

---
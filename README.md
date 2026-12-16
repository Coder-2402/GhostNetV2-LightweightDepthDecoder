# Real-Time Monocular Depth Estimation (GhostNetV2-Depth)

Program `realtime_webcam_depth.py` merupakan skrip simulasi inferensi *real-time* untuk model estimasi kedalaman monokular berbasis **GhostNetV2-Depth** (dengan modul **DFCAttention**, **Lite-ASPP**, dan *post-processing* **Fast 3-Channel Color Guided Upsampling**) yang dilatih pada dataset **NYU Depth V2**.

Program ini menampilkan citra RGB kamera secara berdampingan dengan peta kedalaman metrik (*colormap* `Magma`), skala *colorbar*, pembacaan estimasi jarak dalam satuan meter (berdasarkan nilai median *patch* `5x5` piksel pada titik *crosshair* `+`), serta indikator kecepatan inferensi (`FPS`).

---

## 1. Struktur Direktori

Pastikan skrip `realtime_webcam_depth.py` dan berkas bobot model (`.pth`) hasil pelatihan dari *notebook* Google Colab berada di dalam satu folder yang sama:

```text
Kelompok 6.1_Source Code_Comvis C/
├── realtime_webcam_depth.py
├── ghostnet_depth_model_aspp.pth     # Model Usulan (Baseline + DFCA + Lite-ASPP) [Wajib]
├── ghostnet_baseline_dfca.pth        # Varian Ablasi: Baseline + DFCA [Opsional]
├── ghostnet_baseline_nodfca.pth      # Varian Ablasi: Baseline (Tanpa DFCA) [Opsional]
└── README.md
```

> **Catatan:** Model utama yang dimuat saat program pertama kali berjalan adalah `ghostnet_depth_model_aspp.pth`. Berkas `ghostnet_baseline_dfca.pth` dan `ghostnet_baseline_nodfca.pth` diperlukan apabila Anda ingin berpindah-pindah antarvarian secara langsung melalui tombol `1`, `2`, dan `3`.

---

## 2. Prasyarat dan Instalasi Dependensi

### Prasyarat
* **Python 3.9 atau lebih baru**
* Kamera *webcam* internal/eksternal **atau** aplikasi **DroidCam** pada ponsel untuk *streaming* kamera via jaringan lokal
* *(Opsional)* GPU NVIDIA dengan dukungan CUDA untuk inferensi lebih cepat (program otomatis menggunakan CPU jika CUDA tidak tersedia)

### Langkah Instalasi

1. **Buka terminal / Command Prompt** dan arahkan ke direktori proyek:
   ```bash
   cd path/ke/proyek-depth-estimation
   ```

2. **(Disarankan) Buat dan aktifkan *virtual environment*:**
   * **Windows (Command Prompt):**
     ```cmd
     python -m venv venv
     venv\Scripts\activate
     ```
   * **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Pasang pustaka yang diperlukan (`PyTorch`, `OpenCV`, dan `NumPy`):**
   * **Untuk CPU saja:**
     ```bash
     pip install torch opencv-python numpy
     ```
   * **Untuk GPU NVIDIA (CUDA):**
     Unduh perintah instalasi PyTorch sesuai versi CUDA perangkat Anda dari [pytorch.org](https://pytorch.org/get-started/locally/), lalu pasang OpenCV dan NumPy:
     ```bash
     pip install opencv-python numpy
     ```

---

## 3. Cara Menjalankan Program

Sebelum menjalankan, Anda dapat memeriksa seluruh daftar argumen baris perintah (*CLI arguments*) yang didukung skrip dengan perintah:

```bash
python realtime_webcam_depth.py --help
```

### Opsi A: Menggunakan *Webcam* Laptop (Bawaan)

Jalankan skrip secara langsung dengan pengaturan *default* (menggunakan kamera indeks `0` dan bobot `ghostnet_depth_model_aspp.pth`):

```bash
python realtime_webcam_depth.py
```

Jika perangkat memiliki lebih dari satu kamera (misalnya *webcam* USB eksternal pada indeks `1`), arahkan sumber kamera ke indeks tersebut sesuai nama argumen sumber kamera yang tertera pada `--help` (misalnya `--source 1` atau `--camera 1`).

### Opsi B: Menggunakan Kamera HP melalui DroidCam

1. Pasang aplikasi **DroidCam** di ponsel Android/iOS Anda.
2. Pastikan ponsel dan laptop/PC terhubung ke **jaringan Wi-Fi yang sama** (atau *tethering hotspot* dari ponsel ke laptop).
3. Buka aplikasi DroidCam di ponsel dan catat alamat **WiFi IP** serta **DroidCam Port** (umumnya `4747`), misalnya:
   ```text
   http://<IP_DROIDCAM>:<4747>/video
   ```
4. Jalankan program dengan memasukkan URL *stream* DroidCam tersebut pada argumen sumber kamera (sesuaikan nama *flag* dengan keluaran `--help`):
   ```bash
   python realtime_webcam_depth.py --source http://<IP_DROIDCAM>:<4747>/video  
   ```

### Menjalankan dengan Berkas Bobot Kustom

Jika berkas bobot `.pth` disimpan di lokasi atau nama berbeda, tentukan jalurnya melalui argumen `--weights`:

```bash
python realtime_webcam_depth.py --weights path/ke/ghostnet_depth_model_aspp.pth
```

---

## 4. Kontrol Interaktif (*Keyboard* & *Mouse*)

Saat jendela simulasi aktif, gunakan kontrol berikut untuk berinteraksi secara *real-time*:

| Input | Fungsi |
| :--- | :--- |
| **Klik Kiri *Mouse*** | Memindahkan titik ukur *crosshair* (`+`) ke lokasi objek mana pun di jendela RGB maupun peta kedalaman untuk membaca jarak metriknya. |
| **`1`** | Mengaktifkan **Model Usulan** (`Baseline + DFCA + Lite-ASPP`). |
| **`2`** | Mengaktifkan varian **`Baseline + DFCA`** (jika berkas `.pth` tersedia). |
| **`3`** | Mengaktifkan varian **`Baseline (Tanpa DFCA)`** (jika berkas `.pth` tersedia). |
| **`G`** | Mengaktifkan/menonaktifkan *post-processing* **Fast 3-Channel Color Guided Upsampling** (`Color-GF: ON / OFF`). |
| **`C`** | Mengganti rentang skala *colormap* antara **`Scale: Auto`** (adaptif terhadap jarak ruangan, kontras optimal) dan **`Scale: 0-10m`** (skala tetap). |
| **`S`** | Menyimpan tangkapan layar tampilan penuh (RGB + Depth + Header + Colorbar) ke format PNG (`demo_depth_YYYYMMDD_HHMMSS.png`). |
| **`Q`** atau **`ESC`** | Menutup kamera dan menghentikan program. |

> **Tips Penggunaan:** Untuk pengujian dalam ruangan (jarak `1–4 m`), aktifkan **`Scale: Auto`** (tombol `C`) dan **`Color-GF: ON`** (tombol `G`) agar kontur objek serta gradasi kedalaman terlihat paling jelas.

---

## 5. Penjelasan Tampilan Antarmuka

* **Panel Kiri:** Citra asli kamera RGB disertai tanda `+` berwarna *cyan* dan label angka estimasi jarak (`X.XX m`).
* **Panel Kanan:** Peta kedalaman hasil prediksi model yang dipetakan dengan *colormap* **`Magma`** (warna **hitam/ungu gelap** menandakan objek **dekat**, sedangkan **oranye/kuning terang** menandakan area **jauh**).
* **Bilah *Colorbar* (Sisi Paling Kanan):** Legenda skala jarak dalam satuan meter yang menyesuaikan mode `Auto` atau `0-10m`.
* **Bilah *Header* Atas:** Menampilkan nama varian model yang sedang aktif, angka jarak presisi tiga desimal (`Depth: X.XXX m`), kecepatan rata-rata (`FPS`), mode skala warna (`Scale`), dan status filter pemandu warna (`Color-GF`).

---

## 6. Pemecahan Masalah (*Troubleshooting*)

* **Kamera tidak terbuka / layar hitam:**
  * Pastikan tidak ada aplikasi lain (Zoom, OBS, browser, atau DroidCam Client PC) yang sedang mengunci kamera.
  * Untuk DroidCam via URL, coba buka `http://<IP_HP>:4747/video` di *browser* terlebih dahulu untuk memastikan koneksi Wi-Fi tidak terblokir *firewall*.
* **Error `FileNotFoundError` pada berkas `.pth`:**
  * Pastikan nama berkas bobot sesuai (`ghostnet_depth_model_aspp.pth`) dan perintah dijalankan dari direktori yang berisi berkas tersebut.
* **Kecepatan *FPS* terasa lambat di CPU:**
  * Tekan tombol **`G`** untuk mematikan `Color-GF` guna memangkas beban komputasi pasca-pemrosesan sekitar `5–8 ms` per *frame*, atau kecilkan resolusi *stream* pada pengaturan aplikasi DroidCam (misalnya ke `640x480`).
* **Angka estimasi jarak tertahan di atas `1,0 m` pada objek sangat dekat:**
  * Perilaku ini wajar untuk model berbasis dataset **NYU Depth V2** (sensor Kinect v1 memiliki jarak minimum efektif `~0,7–0,8 m` dan mayoritas adegan ruangan berada di `1,5–5,0 m`). Arahkan kamera ke adegan ruangan dengan perspektif lantai/furnitur yang jelas untuk hasil estimasi terbaik.
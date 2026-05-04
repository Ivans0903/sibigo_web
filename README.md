# SIBIGO - Sistem Isyarat Bahasa Indonesia (Web Deployment V9) 🤟

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-2.0+-green.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-orange.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Latest-cyan.svg)

**SIBIGO** adalah sistem pengenalan Sistem Isyarat Bahasa Indonesia (SIBI) berbasis web yang menggunakan pipeline kamera lokal. Sistem ini mengintegrasikan MediaPipe untuk ekstraksi landmark tubuh dan Keras untuk klasifikasi gestur secara *real-time*.

---

## 🚀 Fitur Utama
- **Localhost Camera Pipeline**: Kamera diakses langsung dari backend Python (OpenCV) untuk performa lebih stabil.
- **Inference Real-time**: Menggunakan model Keras yang dioptimasi untuk CPU/GPU.
- **Dukungan Multi-Model**: Mendukung pengenalan **Abjad**, **Angka**, dan **Benda**.
- **Personal Memory & Kalibrasi**: Fitur untuk menyesuaikan akurasi berdasarkan pengguna spesifik.
- **UI Interaktif**: Frontend berbasis vanilla HTML/JS yang responsif.

---

## 🛠️ Persiapan Lingkungan (Environment)

Disarankan menggunakan Python 3.9 atau lebih baru. Ikuti langkah berikut untuk membuat *virtual environment*:

### 1. Buat Virtual Environment
Buka terminal di folder project ini, lalu jalankan:
```bash
# Untuk Linux/macOS
python3 -m venv venv

# Untuk Windows
python -m venv venv
```

### 2. Aktifkan Virtual Environment
```bash
# Untuk Linux/macOS
source venv/bin/activate

# Untuk Windows
venv\Scripts\activate
```

---

## 📦 Instalasi Dependency

Setelah virtual environment aktif, instal pustaka yang dibutuhkan:

```bash
pip install -r requirements.txt
```

Isi dari `requirements.txt` meliputi:
- `flask` & `flask-cors`: Web server dan API.
- `opencv-python`: Pengolahan gambar dan akses kamera.
- `mediapipe`: Ekstraksi landmark (tangan, wajah, pose).
- `numpy`: Komputasi numerik.
- `tensorflow`: *Engine* untuk menjalankan model `.keras`.

---

## 🏃 Cara Menjalankan Aplikasi

Pastikan kamera web Anda terhubung dan tidak sedang digunakan oleh aplikasi lain.

### 1. Jalankan Backend API
```bash
python api.py
```
Server akan berjalan di `http://127.0.0.1:8000`.

### 2. Akses Aplikasi
Buka browser Anda (disarankan Chrome atau Edge) dan akses alamat:
```
http://127.0.0.1:8000
```
Aplikasi akan memuat antarmuka pengguna dan memulai aliran video dari kamera.

---

## 📁 Struktur Folder Penting
- `api.py`: Backend Flask dan pipeline pengolahan video.
- `index.html`: Antarmuka utama aplikasi.
- `script.js` & `styles.css`: Logika frontend dan styling.
- `model/`: Berisi file model `.keras` dan konfigurasi label.
- `personal_memory/`: Folder penyimpanan data kalibrasi personal.
- `assets/`: Gambar dan ikon aplikasi.

---

## ⚙️ Konfigurasi Environment (Opsional)
Anda dapat mengatur beberapa parameter melalui variabel lingkungan (Environment Variables):
- `PORT`: Mengubah port server (default: 8000).
- `CAMERA_INDEX`: Mengubah indeks kamera (default: 0).
- `SIBIGO_ACCELERATOR`: `auto`, `cpu`, atau `gpu`.

Contoh menjalankan di port berbeda:
```bash
PORT=8080 python api.py
```

---

## 📄 Lisensi
Project ini dikembangkan untuk keperluan pengenalan SIBI. Silakan gunakan dan kembangkan lebih lanjut!

---
**Made with ❤️ for SIBI Recognition**

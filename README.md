---
title: Detektor Poster AI
emoji: 🖼️
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# Detektor Poster AI vs Non-AI (v2)

Aplikasi web untuk memperkirakan apakah sebuah poster dibuat dengan AI generatif.
Proyek IS794 Deep Learning, Universitas Multimedia Nusantara, Kelompok Pong.

**Model:** ResNet50 pretrained ImageNet yang dipotong di lapisan tengah `conv4_block6_out`
(bobot konvolusi dibekukan), ditambah classification head yang dilatih pada 598 poster
(287 AI, 311 Non-AI). Akurasi data uji 90,8% (n = 120, AUC 0,960).
Setiap prediksi disertai Grad-CAM yang menunjukkan area poster paling berpengaruh.

**Preprocessing** sama dengan saat training: koreksi orientasi EXIF, RGB, center crop rasio 2:3,
resize 256 × 384 (LANCZOS), simpan ulang JPEG kualitas 85, lalu `resnet50.preprocess_input`.
Prediksi memakai rata-rata gambar asli dan flip horizontal.

| File | Isi |
|---|---|
| `app.py` | Aplikasi Gradio (preprocessing, prediksi, Grad-CAM) |
| `detektor_poster_ai.keras` | Model hasil training notebook v2 |
| `ringkasan_hasil.json` | Arsitektur, lapisan potong, dan metrik yang ditampilkan di halaman |
| `requirements.txt` | Library yang dibutuhkan |

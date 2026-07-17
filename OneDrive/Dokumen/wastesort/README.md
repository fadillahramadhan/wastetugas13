# WasteSort — Klasifikasi Jenis Sampah dengan Transfer Learning MobileNetV2

Tugas 13 — Penerapan Transfer Learning MobileNet pada Aplikasi Berbasis Web Menggunakan Flask
**Muhammad Fadillah Ramadhan — 301240051**

Aplikasi web yang mengklasifikasikan foto sampah ke dalam 6 kategori: `cardboard`, `glass`,
`metal`, `paper`, `plastic`, `trash`, menggunakan transfer learning MobileNetV2 (ImageNet
pretrained) yang di-fine-tune, lalu disajikan lewat backend Flask dan UI Bootstrap 5.

## Struktur Proyek

```
wastesort/
├── app.py                 # Backend Flask (routing, load model, prediksi)
├── train_model.py         # Script training transfer learning MobileNetV2
├── requirements.txt
├── Procfile                # Untuk Railway/Render/Heroku
├── railway.json
├── runtime.txt
├── templates/
│   ├── base.html
│   ├── index.html          # Halaman upload gambar
│   └── result.html         # Halaman hasil klasifikasi
├── static/
│   ├── css/style.css
│   └── uploads/             # Gambar yang diunggah user (runtime)
├── model/
│   ├── mobilenet_waste.h5      # (dihasilkan setelah training)
│   └── class_indices.json      # (dihasilkan setelah training)
└── dataset/                 # Taruh dataset di sini sebelum training (tidak di-commit)
```

## 1. Persiapan Dataset

Unduh salah satu dataset publik berikut dari Kaggle (butuh akun Kaggle gratis):

- **Garbage Classification** — 6 kelas (cardboard, glass, metal, paper, plastic, trash),
  ± 2.500 gambar. Cari di Kaggle dengan kata kunci "Garbage Classification 6 classes".

Ekstrak dataset sehingga strukturnya menjadi:

```
dataset/
  cardboard/
  glass/
  metal/
  paper/
  plastic/
  trash/
```

## 2. Instalasi & Training (Lokal)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python train_model.py
```

Script akan:
1. Membangun `ImageDataGenerator` dengan augmentasi (rotasi, flip, zoom, shift) dan
   `validation_split=0.2`.
2. **Stage 1** — melatih classification head baru (GlobalAveragePooling → Dense 256 →
   Dropout → Dense softmax) di atas base MobileNetV2 yang dibekukan (frozen).
3. **Stage 2** — fine-tuning: membuka 30 layer teratas MobileNetV2 dan melatih ulang
   dengan learning rate kecil (1e-5).
4. Menyimpan model terbaik ke `model/mobilenet_waste.h5` dan mapping kelas ke
   `model/class_indices.json`.

Training di CPU cukup lambat; disarankan pakai Google Colab (GPU gratis) lalu unduh
file `.h5` dan `class_indices.json` hasilnya ke folder `model/` proyek ini.

## 3. Menjalankan Aplikasi Secara Lokal

```bash
python app.py
```

Buka `http://localhost:5000` di browser. Jika `model/mobilenet_waste.h5` belum ada,
halaman akan menampilkan peringatan dan tombol klasifikasi dinonaktifkan.

## 4. Deployment (Railway / Render — Gratis)

**Railway:**
1. Push proyek ini ke GitHub.
2. Buat project baru di [railway.app](https://railway.app), pilih "Deploy from GitHub repo".
3. Railway otomatis mendeteksi `Procfile`/`railway.json` dan menjalankan
   `gunicorn app:app`.
4. Set variable `PORT` biasanya otomatis di-set oleh Railway.

**Render:**
1. Buat "Web Service" baru, hubungkan ke repo GitHub.
2. Build command: `pip install -r requirements.txt`
3. Start command: `gunicorn app:app --bind 0.0.0.0:$PORT`

> Catatan: file model (`.h5`) perlu ikut di-push ke GitHub agar tersedia saat deploy
> (ukurannya biasanya di bawah 100 MB sehingga masih diperbolehkan GitHub tanpa Git LFS).

## 5. Checklist Pengumpulan Tugas

- [ ] Kode lengkap diupload ke GitHub (public repo)
- [ ] Aplikasi sudah dideploy dan bisa diakses online
- [ ] Model sudah dilatih dan disertakan / linknya dilampirkan
- [ ] Jurnal (`JURNAL_TUGAS13_KLASIFIKASI_SAMPAH_MUHAMMAD_FADILLAH_RAMADHAN_301240051.docx`)
      sudah dicek AI detector
- [ ] Video presentasi diupload ke YouTube (unlisted/public) — demonstrasikan upload
      gambar dan hasil klasifikasi live

## Teknologi

- **Model:** MobileNetV2 (Keras Applications), transfer learning 2 tahap (feature
  extraction → fine-tuning)
- **Backend:** Flask 3
- **Frontend:** Bootstrap 5 + Bootstrap Icons
- **Deployment:** Gunicorn + Railway/Render

"""
app.py - WasteSort
Aplikasi web klasifikasi jenis sampah menggunakan Transfer Learning MobileNetV2.
Tugas 13 - AI - Muhammad Fadillah Ramadhan (301240051)
"""

import os
import json
import uuid
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image

# ---------------------------------------------------------------------------
# Konfigurasi Flask
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "wastesort-secret-key-change-in-production"
app.config["UPLOAD_FOLDER"] = os.path.join("static", "uploads")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MODEL_PATH = os.path.join("model", "mobilenet_waste.h5")
CLASS_INDEX_PATH = os.path.join("model", "class_indices.json")
IMG_SIZE = (224, 224)

# label -> info tambahan (kategori & saran penanganan) ditampilkan di hasil
LABEL_INFO = {
    "cardboard": {
        "nama": "Kardus / Karton",
        "kategori": "Daur Ulang (Anorganik)",
        "saran": "Lipat dan pastikan kering sebelum dibuang ke tempat sampah daur ulang kertas.",
    },
    "glass": {
        "nama": "Kaca",
        "kategori": "Daur Ulang (Anorganik)",
        "saran": "Pisahkan dari sampah lain agar tidak melukai petugas, bilas jika terkena sisa makanan.",
    },
    "metal": {
        "nama": "Logam",
        "kategori": "Daur Ulang (Anorganik)",
        "saran": "Kumpulkan kaleng/logam terpisah, bisa dijual ke pengepul barang bekas.",
    },
    "paper": {
        "nama": "Kertas",
        "kategori": "Daur Ulang (Anorganik)",
        "saran": "Pastikan kertas tidak basah atau terkontaminasi minyak sebelum didaur ulang.",
    },
    "plastic": {
        "nama": "Plastik",
        "kategori": "Daur Ulang (Anorganik)",
        "saran": "Bilas wadah plastik dan periksa kode daur ulang di bagian bawah kemasan.",
    },
    "trash": {
        "nama": "Sampah Umum",
        "kategori": "Non Daur Ulang",
        "saran": "Buang ke tempat sampah umum karena tidak dapat didaur ulang.",
    },
}

# ---------------------------------------------------------------------------
# Load model & mapping kelas sekali saat aplikasi start
# ---------------------------------------------------------------------------
model = None
idx_to_class = {}


def load_artifacts():
    global model, idx_to_class
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
    if os.path.exists(CLASS_INDEX_PATH):
        with open(CLASS_INDEX_PATH) as f:
            raw = json.load(f)
            idx_to_class = {int(k): v for k, v in raw.items()}


load_artifacts()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(filepath):
    img = keras_image.load_img(filepath, target_size=IMG_SIZE)
    arr = keras_image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)

    preds = model.predict(arr)[0]
    top_idx = int(np.argmax(preds))
    label = idx_to_class.get(top_idx, f"class_{top_idx}")

    # susun semua probabilitas untuk ditampilkan sebagai bar chart di UI
    all_probs = [
        {"label": idx_to_class.get(i, f"class_{i}"), "prob": float(p) * 100}
        for i, p in enumerate(preds)
    ]
    all_probs.sort(key=lambda x: x["prob"], reverse=True)

    return label, float(preds[top_idx]) * 100, all_probs


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_ready=model is not None)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        flash("Model belum tersedia. Jalankan train_model.py terlebih dahulu.")
        return redirect(url_for("index"))

    if "file" not in request.files:
        flash("Tidak ada file yang diunggah.")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("Silakan pilih gambar terlebih dahulu.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Format file tidak didukung. Gunakan PNG/JPG/JPEG/WEBP.")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(filepath)

    label, confidence, all_probs = predict_image(filepath)
    info = LABEL_INFO.get(label, {"nama": label, "kategori": "-", "saran": "-"})

    return render_template(
        "result.html",
        image_path=filepath,
        label=label,
        info=info,
        confidence=round(confidence, 2),
        all_probs=all_probs,
    )


@app.route("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

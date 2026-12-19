"""CekAsli: demo deteksi gambar buatan AI (model E4: CLIP ViT-L/14 beku + linear head + augmentasi)."""
import os
import time

import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

import cekasli_infer as ci


def setting(name, default=None):
    """Baca dari environment (HF Spaces: Variables/Secrets) atau st.secrets (Streamlit Cloud)."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets.get(name, default)
    except Exception:  # tidak ada secrets.toml
        return default


HEAD_REPO = setting("HEAD_REPO", "GANTI_USERNAME/cekasli-e4-head")
HEAD_FILENAME = setting("HEAD_FILENAME", "clip_head_e4_best.pt")
HEAD_SHA256 = setting("HEAD_SHA256")  # opsional: checkpoint_sha256 dari registry e4_clip_vitl14_aug.json
HF_TOKEN = setting("HF_TOKEN")  # hanya perlu bila model repo dibuat private
MAX_PATCHES = int(setting("MAX_PATCHES", 60))

st.set_page_config(page_title="CekAsli: deteksi gambar AI", page_icon="🔍", layout="centered")


@st.cache_resource(show_spinner="Memuat model (pertama kali bisa 1–3 menit)...")
def load_detector():
    torch.set_num_threads(ci.default_threads())
    head_path = hf_hub_download(HEAD_REPO, HEAD_FILENAME, token=HF_TOKEN)
    head = ci.load_head(head_path, HEAD_SHA256)
    vision = ci.load_clip_vision(token=HF_TOKEN)
    return ci.Detector(vision, head)


st.title("🔍 CekAsli")
st.write("Unggah sebuah gambar. Model akan memperkirakan seberapa besar kemungkinan gambar itu **dibuat AI**.")

with st.expander("⚠️ Baca dulu: batasan model", expanded=False):
    st.markdown(
        """
- Ini **prototipe tugas kuliah**, bukan alat bukti. Hasilnya bisa salah ke dua arah.
- **Alarm palsu:** pada foto asli dari test set, sekitar **1 dari 9** foto asli dianggap AI (specificity 0,89).
- **Lolos:** sekitar **1 dari 4** gambar dari generator yang tidak dilihat saat training tidak tertangkap,
  dan lebih banyak lagi bila gambarnya sudah dikompres. Generator seperti **Flux 1.1 Pro** dan **Recraft v3**
  paling sering lolos (hanya sekitar 33–39% tertangkap).
- Model dilatih pada dataset OpenFake (gambar umum dan Reddit). Gambar jenis lain (dokumen, tangkapan layar,
  gambar yang sudah diedit) belum diuji.
- Gambar yang diunggah hanya diproses di memori dan tidak disimpan.
"""
    )

uploaded = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp", "bmp", "heic", "heif"], max_upload_size=20)

if uploaded is not None:
    data = uploaded.getvalue()
    try:
        img = ci.decode(data)
    except Image.DecompressionBombError:
        st.error("Gambar terlalu besar (lebih dari 80 megapiksel).")
        st.stop()
    except Exception:
        st.error("File ini tidak bisa dibaca sebagai gambar.")
        st.stop()

    n = ci.count_patches(*img.size)
    if n > MAX_PATCHES:
        st.error(
            f"Rasio aspek gambar terlalu ekstrem ({img.size[0]}×{img.size[1]} → {n} patch, batas {MAX_PATCHES}). "
            "Potong gambar agar lebih mendekati persegi, lalu coba lagi."
        )
        st.stop()

    st.image(img, caption=f"{uploaded.name} · {img.size[0]}×{img.size[1]} px", width="stretch")

    detector = load_detector()
    t0 = time.perf_counter()
    with st.spinner(f"Menganalisis {n} patch..."):
        result = detector.predict_image(img, img.size)
    elapsed = time.perf_counter() - t0

    p = result.p_fake
    label = ci.verdict(p)
    pct = round(p * 100)
    if label == "ai":
        st.error(f"### Kemungkinan dibuat AI\nKemungkinan dibuat AI: **{pct}%**")
    elif label == "real":
        st.success(f"### Kemungkinan foto asli\nKemungkinan dibuat AI: **{pct}%**")
    else:
        st.warning(f"### Tidak yakin\nKemungkinan dibuat AI: **{pct}%**. Model tidak cukup yakin ke salah satu arah.")
    st.progress(min(max(p, 0.0), 1.0))
    st.caption(
        "Keputusan model saat evaluasi memakai batas 50%. Label tiga tingkat di sini (di bawah 35%, 35–65%, di atas 65%) "
        "hanya untuk tampilan dan tidak divalidasi terpisah."
    )

    with st.expander("Detail teknis"):
        st.markdown(
            f"""
- Model: **E4** = CLIP ViT-L/14 beku (`{ci.CLIP_ID}`, revisi `{ci.CLIP_REVISION[:8]}`) + linear head (1.538 parameter), dilatih dengan augmentasi resize, blur dan JPEG.
- Ukuran setelah standardisasi (sisi pendek 512): {result.size_standardized[0]}×{result.size_standardized[1]} px
- Jumlah patch 224×224: {result.n_patches}
- p(fake) per patch: min {result.patch_p_fake.min():.2f} · median {float(sorted(result.patch_p_fake)[result.n_patches // 2]):.2f} · maks {result.patch_p_fake.max():.2f}
- Skor gambar = rata-rata p(fake) semua patch = {p:.4f}
- Waktu analisis: {elapsed:.1f} detik (CPU)
"""
        )

st.divider()
st.caption("CekAsli · Final Project COMP6826001 Deep Learning · BINUS University")

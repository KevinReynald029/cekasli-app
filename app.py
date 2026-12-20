"""Check AI or Real: deteksi gambar buatan AI (model E4: CLIP ViT-L/14 beku + linear head + augmentasi)."""
import os
import time

import numpy as np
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

st.set_page_config(page_title="Check AI or Real", page_icon="🔎", layout="wide")

VERDICTS = {
    "real": {"title": "Kemungkinan foto asli", "color": "#5FB37E", "soft": "#1B3326", "icon": "✓",
             "text": "Model tidak menemukan cukup tanda gambar buatan AI."},
    "uncertain": {"title": "Tidak yakin", "color": "#D9B44A", "soft": "#352E17", "icon": "?",
                  "text": "Skornya di tengah. Model tidak cukup yakin ke salah satu arah."},
    "ai": {"title": "Kemungkinan dibuat AI", "color": "#E0675E", "soft": "#3A1F1D", "icon": "!",
           "text": "Model menemukan banyak tanda yang mirip gambar buatan generator AI."},
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');
:root { --ink: #E6ECE8; --muted: #9AA9A2; --card: #172320; --paper: #0F1614; --linen: #1C2926; --sand: #3E5A50;
        --accent: #6FBF9F; --moss: #4F7A5A; --line: #2A3A35; }
html, body, [class*="css"], .stMarkdown, .stButton, .stFileUploader { font-family: 'Inter', sans-serif; color: var(--ink); }
.block-container { max-width: 1080px; padding-top: 2rem; padding-bottom: 3rem; }
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }

.hero { padding: 2.2rem 0 1.6rem; margin-bottom: 1.2rem; border-bottom: 1px solid var(--line); }
.hero .kicker { font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: var(--accent); }
.hero h1 { font-family: 'Fraunces', Georgia, serif; font-size: 3rem; font-weight: 700; margin: .35rem 0 .5rem;
           color: var(--ink) !important; letter-spacing: -.01em; line-height: 1.1; padding: 0 !important; }
.hero h1 span { color: var(--ink) !important; }
.hero h1 .accent { color: var(--accent) !important; font-style: normal; }
.hero p { font-size: 1.05rem; margin: 0; color: var(--muted); max-width: 620px; line-height: 1.6; }
.chips { display: flex; gap: .5rem; flex-wrap: wrap; margin-top: 1.1rem; }
.chip { background: var(--linen); border: 1px solid var(--line); color: var(--ink);
        padding: .3rem .75rem; border-radius: 999px; font-size: .8rem; font-weight: 600; }

.card { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 1.4rem 1.5rem; }

.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-top: 1.4rem; }
.step { background: var(--linen); border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.2rem; }
.step .num { font-family: 'Fraunces', Georgia, serif; font-size: 1.6rem; font-weight: 700; color: var(--accent);
             line-height: 1; margin-bottom: .5rem; }
.step h4 { margin: 0 0 .3rem; font-size: .98rem; color: var(--ink); }
.step p { margin: 0; font-size: .88rem; color: var(--muted); line-height: 1.5; }

.result { text-align: center; }
.gauge { position: relative; width: 200px; height: 200px; margin: .4rem auto 1rem; }
.gauge svg { transform: rotate(-90deg); }
.gauge .val { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.gauge .pct { font-family: 'Fraunces', Georgia, serif; font-size: 3rem; font-weight: 700; line-height: 1; }
.gauge .sub { font-size: .78rem; color: var(--muted); margin-top: .35rem; font-weight: 600; }
.badge { display: inline-flex; align-items: center; gap: .5rem; padding: .45rem .95rem; border-radius: 999px;
         font-weight: 700; font-size: 1rem; }
.badge .ic { width: 22px; height: 22px; border-radius: 50%; color: #0F1614; font-weight: 800; display: inline-flex; align-items: center;
             justify-content: center; font-size: .8rem; }
.verdict-text { color: var(--muted); font-size: .92rem; margin: .8rem auto 0; max-width: 360px; line-height: 1.5; }

.scale { margin: 1.3rem 0 .3rem; }
.scale .bar { position: relative; height: 8px; border-radius: 999px;
              background: linear-gradient(90deg, #5FB37E 0%, #5FB37E 35%, #D9B44A 35%, #D9B44A 65%, #E0675E 65%, #E0675E 100%); }
.scale .marker { position: absolute; top: -6px; width: 20px; height: 20px; border-radius: 50%; background: var(--card);
                 border: 4px solid var(--ink); transform: translateX(-50%); }
.scale .labels { display: flex; justify-content: space-between; font-size: .75rem; color: var(--muted); margin-top: .45rem; font-weight: 600; }

.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: .6rem; margin-top: 1.1rem; }
.stat { background: var(--linen); border-radius: 12px; padding: .7rem .5rem; }
.stat b { display: block; font-size: 1.1rem; color: var(--ink); }
.stat span { font-size: .75rem; color: var(--muted); font-weight: 600; }

.note { font-size: .78rem; color: #7E8C86; margin-top: 1rem; line-height: 1.5; }
.legend { display: flex; align-items: center; gap: .6rem; font-size: .78rem; color: var(--muted); margin-top: .4rem; }
.legend .grad { flex: 1; height: 8px; border-radius: 999px; background: linear-gradient(90deg, #5FB37E, #D9B44A, #E0675E); }

[data-testid="stFileUploaderDropzone"] { border: 2px dashed var(--sand); background: var(--linen); border-radius: 14px; padding: 1.6rem; }
[data-testid="stTabs"] button p { font-weight: 600; }
@media (max-width: 760px) { .steps { grid-template-columns: 1fr; } .hero h1 { font-size: 2.2rem; } }
</style>
"""


@st.cache_resource(show_spinner="Menyiapkan model. Pertama kali bisa 1–3 menit...")
def load_detector():
    torch.set_num_threads(ci.default_threads())
    head_path = hf_hub_download(HEAD_REPO, HEAD_FILENAME, token=HF_TOKEN)
    head = ci.load_head(head_path, HEAD_SHA256)
    vision = ci.load_clip_vision(token=HF_TOKEN)
    return ci.Detector(vision, head)


def html(markup: str):
    st.markdown(markup, unsafe_allow_html=True)


def gauge(p: float, color: str) -> str:
    r, c = 88, 2 * np.pi * 88
    return f"""
<div class="gauge">
  <svg width="210" height="210" viewBox="0 0 210 210">
    <circle cx="105" cy="105" r="{r}" fill="none" stroke="#24332F" stroke-width="18"/>
    <circle cx="105" cy="105" r="{r}" fill="none" stroke="{color}" stroke-width="18" stroke-linecap="round"
            stroke-dasharray="{c * p:.1f} {c:.1f}"/>
  </svg>
  <div class="val"><div class="pct" style="color:{color}">{round(p * 100)}%</div>
  <div class="sub">kemungkinan dibuat AI</div></div>
</div>"""


def patch_map(std_img: Image.Image, coords, probs) -> Image.Image:
    """Hanya untuk tampilan: rata-rata p(fake) patch yang menutupi tiap piksel, ditumpuk di atas gambar."""
    w, h = std_img.size
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for (x, y), p in zip(coords, probs):
        acc[y:y + ci.PATCH, x:x + ci.PATCH] += p
        cnt[y:y + ci.PATCH, x:x + ci.PATCH] += 1
    m = acc / np.maximum(cnt, 1)
    stops = np.array([[95, 179, 126], [217, 180, 74], [224, 103, 94]], np.float32)  # hijau, mustard, merah bata
    t = np.clip(m, 0, 1)[..., None] * 2
    low = stops[0] + (stops[1] - stops[0]) * np.clip(t, 0, 1)
    high = stops[1] + (stops[2] - stops[1]) * np.clip(t - 1, 0, 1)
    color = np.where(t <= 1, low, high)
    gray = np.asarray(std_img.convert("L"), np.float32)[..., None].repeat(3, 2)
    return Image.fromarray((gray * 0.55 + color * 0.45).astype(np.uint8))


html(CSS)
html("""
<div class="hero">
  <div class="kicker">Deteksi gambar buatan AI</div>
  <h1>Check <em class="accent">AI</em> or Real</h1>
  <p>Unggah sebuah gambar dan lihat seberapa besar kemungkinan gambar itu dibuat oleh AI.
  Gambar dianalisis per bagian kecil, lalu hasilnya digabungkan.</p>
  <div class="chips">
    <span class="chip">CLIP ViT-L/14</span><span class="chip">Tahan kompresi JPEG</span>
    <span class="chip">Dianalisis per patch</span><span class="chip">Gambar tidak disimpan</span>
  </div>
</div>""")

uploaded = st.file_uploader(
    "Seret gambar ke sini atau klik untuk memilih (JPG, PNG, WebP, HEIC · maks. 20 MB)",
    type=["jpg", "jpeg", "png", "webp", "bmp", "heic", "heif"], max_upload_size=20,
)

if uploaded is None:
    html("""
<div class="steps">
  <div class="step"><div class="num">1</div><h4>Unggah gambar</h4>
    <p>Foto, ilustrasi atau gambar dari media sosial. Gambar hanya diproses di memori.</p></div>
  <div class="step"><div class="num">2</div><h4>Dipotong per bagian</h4>
    <p>Gambar diseragamkan lalu dipotong menjadi patch 224 × 224 piksel tanpa diperkecil, agar jejak halus generator tidak hilang.</p></div>
  <div class="step"><div class="num">3</div><h4>Dinilai CLIP</h4>
    <p>Setiap patch dinilai oleh CLIP ViT-L/14 dan linear head. Skor akhir adalah rata-rata semua patch.</p></div>
</div>""")
else:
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

    detector = load_detector()
    t0 = time.perf_counter()
    with st.spinner(f"Menganalisis {n} patch... biasanya 10–20 detik"):
        result = detector.predict_image(img, img.size)
    elapsed = time.perf_counter() - t0

    p = result.p_fake
    v = VERDICTS[ci.verdict(p)]
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        tab_img, tab_map = st.tabs(["Gambar", "Peta per bagian"])
        with tab_img:
            st.image(img, width="stretch")
            st.caption(f"{img.size[0]}×{img.size[1]} px")
        with tab_map:
            st.image(patch_map(ci.standardize(img), result.coords, result.patch_p_fake), width="stretch")
            html('<div class="legend"><span>asli</span><div class="grad"></div><span>AI</span></div>')
            st.caption("Warna menunjukkan skor rata-rata patch yang menutupi area itu. Ini alat bantu baca, "
                       "bukan penanda lokasi editan.")

    with right:
        html(f"""
<div class="card result">
  {gauge(p, v["color"])}
  <span class="badge" style="background:{v["soft"]};color:{v["color"]}">
    <span class="ic" style="background:{v["color"]}">{v["icon"]}</span>{v["title"]}</span>
  <div class="verdict-text">{v["text"]}</div>
  <div class="scale">
    <div class="bar"><div class="marker" style="left:{p * 100:.1f}%"></div></div>
    <div class="labels"><span>Asli</span><span>Tidak yakin</span><span>AI</span></div>
  </div>
  <div class="stats">
    <div class="stat"><b>{result.n_patches}</b><span>patch</span></div>
    <div class="stat"><b>{result.patch_p_fake.max() * 100:.0f}%</b><span>patch tertinggi</span></div>
    <div class="stat"><b>{elapsed:.1f} dtk</b><span>waktu analisis</span></div>
  </div>
  <div class="note">Batas keputusan model saat evaluasi adalah 50%. Pembagian tiga warna
  (di bawah 35%, 35–65%, di atas 65%) hanya untuk memudahkan membaca hasil.</div>
</div>""")

    with st.expander("Detail teknis"):
        st.markdown(
            f"""
- Model **E4**: CLIP ViT-L/14 beku (`{ci.CLIP_ID}`, revisi `{ci.CLIP_REVISION[:8]}`) + linear head (1.538 parameter), dilatih dengan augmentasi resize, blur dan JPEG.
- Ukuran setelah standardisasi (sisi pendek 512): {result.size_standardized[0]}×{result.size_standardized[1]} px
- p(fake) per patch: min {result.patch_p_fake.min():.2f} · median {float(np.median(result.patch_p_fake)):.2f} · maks {result.patch_p_fake.max():.2f}
- Skor gambar = rata-rata p(fake) semua patch = {p:.4f}
"""
        )

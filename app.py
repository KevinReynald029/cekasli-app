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

# Warna dan font mengikuti Primer, design system GitHub (tema dark, @primer/primitives).
VERDICTS = {
    "real": {"title": "Likely real", "color": "#3fb950"},
    "uncertain": {"title": "Uncertain", "color": "#d29922"},
    "ai": {"title": "Likely AI-generated", "color": "#f85149"},
}
ZONES = [("real", "Real"), ("uncertain", "Uncertain"), ("ai", "AI")]  # lebar 35 / 30 / 35, sama dengan ci.verdict()

CSS = """
<style>
:root { --fg: #f0f6fc; --muted: #9198a1; --canvas: #0d1117; --subtle: #151b23; --border: #3d444d;
        --accent: #4493f8; --radius: 6px;
        --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif;
        --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace; }
html, body, [class*="css"], .stMarkdown, .stButton, .stFileUploader, [data-testid="stTabs"] button p { font-family: var(--sans); }
.block-container { max-width: 1012px; padding-top: 0; padding-bottom: 3rem; }
#MainMenu, footer, header[data-testid="stHeader"] { display: none; }

.topbar { display: flex; align-items: center; justify-content: space-between; padding: 16px 0; margin-bottom: 24px;
          border-bottom: 1px solid var(--border); }
.topbar .name { font-size: 16px; font-weight: 600; color: var(--fg); }
.topbar .meta { font-size: 12px; color: var(--muted); font-family: var(--mono); }
.pagehead h2 { font-size: 24px; font-weight: 600; color: var(--fg); margin: 0 0 4px; padding: 0; line-height: 1.25; }
.pagehead p { font-size: 14px; color: var(--muted); margin: 0 0 16px; }

.box { border: 1px solid var(--border); border-radius: var(--radius); background: var(--canvas); overflow: hidden; }
.box-header { background: var(--subtle); border-bottom: 1px solid var(--border); padding: 12px 16px;
              font-size: 14px; font-weight: 600; color: var(--fg); }
.box-row { padding: 12px 16px; border-top: 1px solid var(--border); font-size: 14px; color: var(--fg);
           display: flex; justify-content: space-between; gap: 16px; }
.box-row:first-of-type { border-top: 0; }
.box-row .k { color: var(--muted); }
.box-row .v { font-family: var(--mono); font-size: 13px; }
.box-body { padding: 24px 20px 20px; text-align: center; }
.how .box-row { display: block; }
.how .box-row b { font-weight: 600; }
.how .box-row span { color: var(--muted); }

.verdict { font-size: 20px; font-weight: 600; line-height: 1.3; }
.score { font-size: 64px; font-weight: 600; color: var(--fg); line-height: 1; margin: 16px 0 8px; letter-spacing: -.02em;
         font-variant-numeric: tabular-nums; }
.score small { font-size: 28px; font-weight: 400; color: var(--muted); margin-left: 2px; letter-spacing: 0; }
.score-sub { font-size: 14px; color: var(--muted); }
.meter { position: relative; display: grid; grid-template-columns: 35fr 30fr 35fr; gap: 3px; margin: 32px 0 0; }
.meter .seg { height: 6px; background: #2a313c; }
.meter .seg:first-child { border-radius: 3px 0 0 3px; }
.meter .seg.last { border-radius: 0 3px 3px 0; }
.meter .zone { font-size: 12px; color: var(--muted); padding-top: 5px; }
.meter .zone.on { color: var(--fg); font-weight: 600; }
.meter .pin { position: absolute; top: -5px; width: 4px; height: 16px; border-radius: 2px; background: var(--fg);
              box-shadow: 0 0 0 3px var(--canvas); transform: translateX(-50%); }
.loading { font-size: 14px; color: var(--fg); }
.loading .track { position: relative; height: 6px; margin: 14px 0 4px; border-radius: 3px; background: #2a313c; overflow: hidden; }
.loading .track span { display: block; height: 100%; border-radius: 3px; background: var(--accent); transition: width .4s; }
.loading .track .slide { position: absolute; left: -30%; width: 30%; animation: slide 1.4s ease-in-out infinite; }
@keyframes slide { to { left: 100%; } }
@media (prefers-reduced-motion: reduce) { .loading .track .slide { animation: none; left: 0; width: 100%; opacity: .5; } }
.note { font-size: 12px; color: var(--muted); margin: 12px 0 16px; line-height: 1.5; }
.legend { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); margin-top: 6px; }
.legend .grad { flex: 1; height: 6px; border-radius: 3px; background: linear-gradient(90deg, #3fb950, #d29922, #f85149); }

[data-testid="stFileUploaderDropzone"] { border: 1px dashed var(--border); background: var(--subtle); border-radius: var(--radius); }
[data-testid="stExpander"] details { border-radius: var(--radius); }
[data-testid="stImage"] img { border-radius: var(--radius); }
</style>
"""


@st.cache_resource(show_spinner=False)
def load_detector():
    torch.set_num_threads(ci.default_threads())
    head_path = hf_hub_download(HEAD_REPO, HEAD_FILENAME, token=HF_TOKEN)
    head = ci.load_head(head_path, HEAD_SHA256)
    vision = ci.load_clip_vision(token=HF_TOKEN)
    return ci.Detector(vision, head)


def html(markup: str):
    st.markdown(markup, unsafe_allow_html=True)


def loading_box(text: str, done: float | None = None) -> str:
    """Kotak Result saat menunggu. done = 0..1 untuk bar kemajuan, None untuk bar berjalan."""
    bar = '<span class="slide"></span>' if done is None else f'<span style="width:{max(done, 0.03) * 100:.0f}%"></span>'
    return (f'<div class="box"><div class="box-header">Result</div><div class="box-body loading" role="status">'
            f'{text}<div class="track">{bar}</div></div></div>')


def meter(p: float, active: str) -> str:
    """Skala 0-100 dengan tiga zona; zona hasil diberi warna dan penanda menunjuk skor."""
    segs = "".join(
        f'<div class="seg{" last" if key == "ai" else ""}"'
        + (f' style="background:{VERDICTS[key]["color"]}"' if key == active else "") + "></div>"
        for key, _ in ZONES
    )
    names = "".join(f'<div class="zone{" on" if key == active else ""}">{name}</div>' for key, name in ZONES)
    return f'<div class="meter">{segs}{names}<div class="pin" style="left:{min(max(p, 0.01), 0.99) * 100:.1f}%"></div></div>'


def patch_map(std_img: Image.Image, coords, probs) -> Image.Image:
    """Hanya untuk tampilan: rata-rata p(fake) patch yang menutupi tiap piksel, ditumpuk di atas gambar."""
    w, h = std_img.size
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for (x, y), p in zip(coords, probs):
        acc[y:y + ci.PATCH, x:x + ci.PATCH] += p
        cnt[y:y + ci.PATCH, x:x + ci.PATCH] += 1
    m = acc / np.maximum(cnt, 1)
    stops = np.array([[63, 185, 80], [210, 153, 34], [248, 81, 73]], np.float32)  # success, attention, danger
    t = np.clip(m, 0, 1)[..., None] * 2
    low = stops[0] + (stops[1] - stops[0]) * np.clip(t, 0, 1)
    high = stops[1] + (stops[2] - stops[1]) * np.clip(t - 1, 0, 1)
    color = np.where(t <= 1, low, high)
    gray = np.asarray(std_img.convert("L"), np.float32)[..., None].repeat(3, 2)
    return Image.fromarray((gray * 0.55 + color * 0.45).astype(np.uint8))


html(CSS)
html("""
<div class="topbar"><span class="name">Check AI or Real</span>
<span class="meta">E4 · CLIP ViT-L/14 + linear head</span></div>
<div class="pagehead"><h2>Check an image</h2>
<p>Upload an image to see how likely it is to be AI-generated.</p></div>
""")

uploaded = st.file_uploader(
    "Image (JPG, PNG, WebP, HEIC, max 20 MB)",
    type=["jpg", "jpeg", "png", "webp", "bmp", "heic", "heif"], max_upload_size=20,
)

if uploaded is None:
    html("""
<div class="box how" style="margin-top:16px">
  <div class="box-header">How it works</div>
  <div class="box-row"><b>1. Standardize.</b> <span>The short side is resized to 512 pixels, the same as the training data.</span></div>
  <div class="box-row"><b>2. Split into patches.</b> <span>The image is cut into 224 × 224 pixel patches without further resizing,
  so fine generator traces are kept.</span></div>
  <div class="box-row"><b>3. Score.</b> <span>CLIP ViT-L/14 and a linear head score each patch. The final score is
  the average of all patches.</span></div>
  <div class="box-row"><span>Images are processed in memory only and are not saved.</span></div>
</div>""")
else:
    data = uploaded.getvalue()
    try:
        img = ci.decode(data)
    except Image.DecompressionBombError:
        st.error("The image is too large (over 80 megapixels).")
        st.stop()
    except Exception:
        st.error("This file can’t be read as an image.")
        st.stop()

    # Gambar tampil dulu supaya pengguna bisa langsung memastikan file yang diunggah sudah benar.
    left, right = st.columns([1.35, 1], gap="medium")
    with left:
        tab_img, tab_map = st.tabs(["Image", "Patch map"])
        preview = img.copy()
        preview.thumbnail((1400, 1400))
        tab_img.image(preview, width="stretch")
        map_slot = tab_map.empty()
        map_slot.caption("The patch map appears here when the analysis is done.")
    result_slot = right.empty()

    n = ci.count_patches(*img.size)
    if n > MAX_PATCHES:
        result_slot.error(
            f"The image is too long or too wide ({img.size[0]}×{img.size[1]} → {n} patches, limit {MAX_PATCHES}). "
            "Crop it closer to a square, then try again."
        )
        st.stop()

    def show(text, done=None):
        # Pembaruan ini juga memberi Streamlit kesempatan menghentikan analisis bila pengguna mengganti gambar.
        result_slot.markdown(loading_box(text, done), unsafe_allow_html=True)

    show("Loading the model. The first run can take 1–3 minutes...")
    detector = load_detector()
    show(f"Analyzing {n} patches...", 0)
    t0 = time.perf_counter()
    result = detector.predict_image(
        img, img.size, on_progress=lambda done, total: show(f"Analyzing patches: {done} of {total}", done / total)
    )
    elapsed = time.perf_counter() - t0

    p = result.p_fake
    key = ci.verdict(p)
    v = VERDICTS[key]

    with map_slot.container():
        st.image(patch_map(ci.standardize(img), result.coords, result.patch_p_fake), width="stretch")
        html('<div class="legend"><span>real</span><div class="grad"></div><span>AI</span></div>')
        st.caption("Colors show the average score of the patches covering each area. This does not locate edits.")

    with result_slot.container():
        w, h = result.size_standardized
        html(f"""
<div class="box">
  <div class="box-header">Result</div>
  <div class="box-body">
    <div class="verdict" style="color:{v["color"]}">{v["title"]}</div>
    <div class="score">{p * 100:.0f}<small>%</small></div>
    <div class="score-sub">chance this image is AI-generated</div>
    {meter(p, key)}
  </div>
  <div class="box-row" style="border-top:1px solid var(--border)"><span class="k">Original size</span><span class="v">{img.size[0]}×{img.size[1]}</span></div>
  <div class="box-row"><span class="k">Standardized size</span><span class="v">{w}×{h}</span></div>
  <div class="box-row"><span class="k">Patches</span><span class="v">{result.n_patches}</span></div>
  <div class="box-row"><span class="k">Highest patch score</span><span class="v">{result.patch_p_fake.max() * 100:.0f}%</span></div>
  <div class="box-row"><span class="k">Analysis time</span><span class="v">{elapsed:.1f} s</span></div>
</div>
<div class="note">The model was evaluated with a 50% decision threshold. The &lt;35 / 35–65 / &gt;65 ranges are only a reading aid.</div>
""")

    with st.expander("Technical details"):
        st.markdown(
            f"""
- Model **E4**: frozen CLIP ViT-L/14 (`{ci.CLIP_ID}`, revision `{ci.CLIP_REVISION[:8]}`) + linear head (1,538 parameters), trained with resize, blur and JPEG augmentation.
- p(fake) per patch: min {result.patch_p_fake.min():.2f} · median {float(np.median(result.patch_p_fake)):.2f} · max {result.patch_p_fake.max():.2f}
- Image score = mean p(fake) over all patches = {p:.4f}
"""
        )

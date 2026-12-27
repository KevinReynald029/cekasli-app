"""CekAsli E4: alur inferensi yang sama dengan FINAL_EVALUATION_E4.

Urutan per gambar (sama dengan data preparation + evaluasi):
1. Decode seperti 01_siapkan_dataset_revisi4: PIL (mode P -> RGBA -> RGB), fallback OpenCV.
2. Standardisasi: sisi pendek diskalakan ke 512 px (bicubic, juga untuk gambar kecil),
   lalu disimpan sebagai JPEG kualitas 95 dan dibaca ulang (sama seperti file di dataset).
3. Grid patch 224 x 224 pada resolusi asli, langkah maksimum 144 px, posisi tersebar merata.
4. Patch RGB / 255 -> normalisasi CLIP -> CLIP ViT-L/14 beku
   (pooler_output -> visual_projection) -> normalisasi L2 (FP32).
5. z-score dengan feature_mean dan feature_std E4 -> head linear 768 -> 2 -> softmax.
6. Skor gambar = rata-rata p(fake) semua patch. Threshold evaluasi 0,5.

File ini tidak bergantung pada Streamlit, jadi bisa diuji terpisah.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

try:  # foto HEIC dari iPhone; data preparation juga memakai ini bila tersedia
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

CLIP_ID = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"  # revisi yang sama dengan E1/E4 dan FINAL_EVALUATION
SHORT_SIDE = 512
JPEG_QUALITY = 95
PATCH = 224
MAX_STRIDE = 144
THRESHOLD = 0.5
CLIP_MEAN = torch.tensor([0.48145466, 0.45782750, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

# Batas keamanan untuk aplikasi publik (data preparation tidak membatasi karena datasetnya tepercaya).
MAX_PIXELS = 80_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


# ---------------------------------------------------------------- gambar
def decode(data: bytes) -> Image.Image:
    """Sama dengan decode() di 01_siapkan_dataset_revisi4 (tanpa koreksi orientasi EXIF)."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        if img.mode == "P":
            img = img.convert("RGBA")
        return img.convert("RGB")
    except Image.DecompressionBombError:
        raise
    except Exception:
        import cv2

        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise ValueError("File tidak bisa dibaca sebagai gambar.")
        return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def standardize(img: Image.Image) -> Image.Image:
    """Sisi pendek -> 512 (bicubic), lalu simpan-baca JPEG q95 seperti file dataset."""
    w, h = img.size
    s = SHORT_SIDE / min(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=JPEG_QUALITY)
    buf.seek(0)
    with Image.open(buf) as im:
        return im.convert("RGB")


def positions(length: int) -> list[int]:
    span = length - PATCH
    if span < 0:
        raise ValueError("Gambar lebih kecil dari 224 piksel.")
    n = math.ceil(span / MAX_STRIDE)
    return [0] if n == 0 else [round(i * span / n) for i in range(n + 1)]


def grid(width: int, height: int) -> list[tuple[int, int]]:
    """Urutan y lalu x, sama dengan manifest patch Cell 5B."""
    return [(x, y) for y in positions(height) for x in positions(width)]


def patches(img: Image.Image) -> tuple[np.ndarray, list[tuple[int, int]]]:
    arr = np.asarray(img)
    coords = grid(*img.size)
    return np.stack([arr[y:y + PATCH, x:x + PATCH] for x, y in coords]), coords


# ---------------------------------------------------------------- model
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_head(path: str, expected_sha256: str | None = None) -> dict:
    if expected_sha256:
        actual = sha256_file(path)
        if actual != expected_sha256.strip().lower():
            raise RuntimeError(f"SHA-256 head berbeda dari registry: {actual}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    head = nn.Linear(768, 2)
    head.load_state_dict(ck["model_state_dict"], strict=True)
    if ck.get("label_to_id", {"real": 0, "fake": 1}) != {"real": 0, "fake": 1}:
        raise RuntimeError(f"label_to_id tidak sesuai real=0, fake=1: {ck.get('label_to_id')}")
    return {
        "head": head.float().eval(),
        "standardize": bool(ck["standardize"]),
        "mean": ck["feature_mean"].float(),
        "std": ck["feature_std"].float(),
        "best_epoch": ck.get("best_epoch"),
    }


def load_clip_vision(model_id: str = CLIP_ID, revision: str | None = CLIP_REVISION, token: str | None = None):
    """Hanya encoder gambar + visual_projection (bagian teks CLIP tidak dimuat, hemat RAM)."""
    from transformers import CLIPVisionModelWithProjection

    model = CLIPVisionModelWithProjection.from_pretrained(model_id, revision=revision, token=token, dtype=torch.float32)
    return model.eval()


@dataclass
class Result:
    p_fake: float
    patch_p_fake: np.ndarray
    coords: list
    size_original: tuple
    size_standardized: tuple

    @property
    def n_patches(self) -> int:
        return len(self.patch_p_fake)


class Detector:
    def __init__(self, vision_model, head: dict, chunk: int = 4):
        self.vision = vision_model
        self.head = head
        self.chunk = chunk

    @torch.inference_mode()
    def features(self, u8: np.ndarray, on_progress=None) -> torch.Tensor:
        """on_progress(selesai, total) dipanggil tiap beberapa patch; tidak memengaruhi hasil."""
        x = torch.from_numpy(u8).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - CLIP_MEAN) / CLIP_STD
        out = []
        for part in x.split(self.chunk):
            emb = self.vision(pixel_values=part).image_embeds  # visual_projection(pooler_output)
            out.append(F.normalize(emb.float(), p=2, dim=1))
            if on_progress:
                on_progress(sum(len(o) for o in out), len(u8))
        return torch.cat(out)

    @torch.inference_mode()
    def score_features(self, feats: torch.Tensor) -> np.ndarray:
        h = self.head
        z = (feats - h["mean"]) / h["std"] if h["standardize"] else feats
        return h["head"](z).float().softmax(1)[:, 1].numpy().astype(np.float64)

    def predict_image(self, img: Image.Image, size_original=None, on_progress=None) -> Result:
        std_img = standardize(img)
        u8, coords = patches(std_img)
        p = self.score_features(self.features(u8, on_progress))
        return Result(float(p.mean()), p, coords, size_original or img.size, std_img.size)

    def predict_dataset_file(self, path: str) -> Result:
        """Untuk verifikasi: file dari dataset CekAsli sudah distandardisasi, jadi langsung dipotong patch."""
        with Image.open(path) as im:
            img = im.convert("RGB")
        u8, coords = patches(img)
        p = self.score_features(self.features(u8))
        return Result(float(p.mean()), p, coords, img.size, img.size)

    def predict_bytes(self, data: bytes) -> Result:
        img = decode(data)
        return self.predict_image(img, img.size)


def count_patches(width: int, height: int) -> int:
    s = SHORT_SIDE / min(width, height)
    return len(grid(round(width * s), round(height * s)))


def verdict(p_fake: float, low: float = 0.35, high: float = 0.65) -> str:
    """Label tiga tingkat untuk tampilan. Batas 0,35/0,65 hanya untuk UI, tidak divalidasi."""
    if p_fake >= high:
        return "ai"
    if p_fake <= low:
        return "real"
    return "uncertain"


def default_threads() -> int:
    return max(1, int(os.environ.get("TORCH_THREADS", os.cpu_count() or 1)))

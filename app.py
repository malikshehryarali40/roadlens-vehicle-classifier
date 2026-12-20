"""RoadLens: inference-only Streamlit UI for the assignment's trained CNN."""
from io import BytesIO
from pathlib import Path
import logging

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "vehicle_cnn.pt"
CLASSES = ("bus", "car", "motorcycle", "truck")
SIDE = 96
MAX_MB = 10
MAX_PIXELS = 16_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
LOGGER = logging.getLogger(__name__)


class VehicleCNN(nn.Module):
    """Same architecture and class order as the Colab training notebook."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,24,5,stride=2,padding=2,bias=False), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24,32,3,padding=1,bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,48,3,padding=1,bias=False), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48,72,3,padding=1,bias=False), nn.BatchNorm2d(72), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((3,3)),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(.30), nn.Linear(72*3*3, len(CLASSES)))

    def forward(self, x):
        return self.head(self.features(x))


@st.cache_resource(show_spinner=False)
def load_model(path: str, modified_ns: int) -> nn.Module:
    # Fixed local checkpoint; the uploader never accepts model files.
    # Include mtime in the cache key so replacing the checkpoint invalidates the cache.
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        tuple(checkpoint.get("classes", ())) != CLASSES
        or checkpoint.get("input_size") != SIDE
        or checkpoint.get("normalization") != {"center": .5, "scale": .5}
    ):
        raise ValueError("The checkpoint metadata does not match this model.")
    net = VehicleCNN()
    net.load_state_dict(checkpoint["model_state"], strict=True)
    return net.eval()


def read_photo(data: bytes) -> Image.Image:
    if len(data) > MAX_MB * 1024**2:
        raise ValueError("Choose an image under 10 MB.")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in ALLOWED_FORMATS:
                raise ValueError("Choose a JPEG, PNG, or WebP image.")
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("This image exceeds 16 megapixels. Resize it and try again.")
            if getattr(source, "is_animated", False):
                raise ValueError("Choose a still image, not an animated file.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("This file couldn’t be opened as an image. Try a different photo.") from exc


@torch.inference_mode()
def predict(model: nn.Module, photo: Image.Image) -> list[tuple[str, float]]:
    photo = photo.resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    px = torch.from_numpy(np.array(photo)).permute(2, 0, 1).contiguous().unsqueeze(0)
    px = px.to(torch.float32).div_(255).sub_(.5).div_(.5)
    scores = model(px).softmax(dim=1)[0].tolist()
    return sorted(zip(CLASSES, scores), key=lambda cls: cls[1], reverse=True)


STYLE = """
<style>
:root { --ink:#14253b; --muted:#4e6478; --deep:#0d1b2c; --sea:#087b72; }
.stApp { background:#f3f7fa; }
[data-testid="stHeader"] { background:rgba(243,247,250,.92); }
[data-testid="stMainBlockContainer"] { max-width:1160px; padding-top:4.55rem; }
.rl-mast { display:flex; justify-content:space-between; align-items:center; gap:12px;
  font-family:system-ui,sans-serif; color:var(--ink); margin:0 0 8px; }
.rl-mark { display:inline-flex; align-items:center; gap:10px; font-weight:800; font-size:20px; }
.rl-glyph { display:inline-grid; place-items:center; width:31px; height:31px; border-radius:9px;
  background:#d6f3ef; color:#075e58; font-size:17px; }
.rl-badge { border:1px solid #c8d7e3; border-radius:99px; padding:5px 10px; color:#334e65;
  font-size:11px; font-weight:800; white-space:nowrap; letter-spacing:.07em; }
.rl-hero { position:relative; isolation:isolate; overflow:hidden; border-radius:24px;
  background:linear-gradient(118deg,#101d31 0%,#142a3e 65%,#173e45 100%);
  min-height:238px; padding:29px 34px; color:#fff; font-family:system-ui,sans-serif; }
.rl-hero-content { position:relative; z-index:1; }
.rl-hero::before { content:""; position:absolute; inset:0 0 0 55%;
  background:repeating-linear-gradient(0deg,#80b8b529 0 1px,transparent 1px 24px),
  repeating-linear-gradient(90deg,#80b8b529 0 1px,transparent 1px 24px);
  mask-image:linear-gradient(90deg,transparent,#000); pointer-events:none; }
.rl-hero::after { content:""; position:absolute; width:210px; height:112px;
  right:6%; top:28%; border:1px dashed #7cc8bd; border-radius:16px;
  transform:skewX(-13deg) rotate(-10deg); opacity:.55; pointer-events:none; }
.rl-eyebrow { color:#62e2ca; font-size:11px; letter-spacing:.16em; font-weight:850; }
.rl-hero h1 { color:#fff; font-size:clamp(29px,5vw,47px); line-height:1.08; font-weight:820;
  letter-spacing:-.05em; padding:0; margin:10px 0; }
.rl-hero p { color:#cfdae6; margin:0; max-width:450px; line-height:1.5; }
.rl-chips { display:flex; gap:7px; flex-wrap:wrap; margin-top:17px; }
.rl-chip { background:#233d51; border:1px solid #3d586a; border-radius:40px;
  padding:4px 10px; font-size:11px; font-weight:720; color:#f0f7fd; }
.st-key-photo_panel, .st-key-result_panel { background:#fff; border:1px solid #dbe5ec;
  border-radius:18px; padding:17px; color:#14253b; }
.rl-section { margin:0; color:#14253b; font-family:system-ui,sans-serif; }
.rl-section .rl-kicker { color:#087269; font-weight:800; font-size:11px; letter-spacing:.12em; }
.rl-section h2 { color:#14253b; padding:0; margin:4px 0; font-size:23px; letter-spacing:-.025em; }
.rl-section p { color:#4e6478; margin:0; font-size:13px; }
.st-key-photo_panel [data-testid="stFileUploaderDropzone"] { border:1px dashed #a3c6cd;
  background:#edf8f7; border-radius:12px; }
.st-key-photo_panel [data-testid="stFileUploaderDropzone"] div,
.st-key-photo_panel [data-testid="stFileUploaderFileName"],
.st-key-photo_panel [data-testid="stCaptionContainer"] p,
.st-key-result_panel [data-testid="stCaptionContainer"] p { color:#405b70; }
.st-key-photo_panel [data-testid="stFileUploaderDropzone"] button { background:#fff; color:#075e58;
  border:1px solid #97c2bf; border-radius:9px; font-weight:700; }
.rl-empty { color:#4e6478; border:1px dashed #d3e2e9; background:#f6f9fc; padding:21px 15px;
  border-radius:12px; font:14px/1.5 system-ui,sans-serif; }
.rl-top { display:flex; align-items:center; justify-content:space-between; gap:12px; background:#e7f8f4;
  border:1px solid #c9ebe5; border-radius:12px; padding:12px 14px; font-family:system-ui,sans-serif; }
.rl-top small { display:block; font-size:10px; letter-spacing:.08em; text-transform:uppercase;
  color:#08665e; font-weight:850; }
.rl-top strong { color:#103e3c; font-size:26px; line-height:1.25; }
.rl-score { margin:10px 0 0; font:13px system-ui,sans-serif; color:#344f66; }
.rl-score-label { display:flex; justify-content:space-between; gap:10px; margin-bottom:5px; }
.rl-track { display:block; background:#e5edf3; border-radius:99px; overflow:hidden; height:6px; }
.rl-track span { display:block; height:100%; border-radius:99px; background:#6486a1; }
.rl-score--top .rl-track span { background:#087b72; }
.rl-eval { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:9px;
  font:13px system-ui,sans-serif; }
.rl-eval div { background:#eaf1f6; border-radius:10px; padding:10px 11px; color:#304d62; }
.rl-eval b { display:block; color:#14253b; font-size:18px; }
.stApp [data-testid="stExpander"] details { background:#fff; color:#14253b; }
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] p { color:#304d62; }
.rl-foot { color:#4e6478; font:12px system-ui,sans-serif; margin-top:6px; }
@media (max-width:720px) {
  [data-testid="stMainBlockContainer"] { padding:4.35rem 1rem 1.4rem; }
  .rl-hero { min-height:0; padding:22px 18px; border-radius:17px; }
  .rl-hero::after { display:none; }
  .st-key-photo_panel [data-testid="stImage"] img { max-height:220px; object-fit:contain; }
  [data-testid="stHorizontalBlock"]:has(.st-key-photo_panel) { flex-direction:column; }
  [data-testid="stHorizontalBlock"]:has(.st-key-photo_panel) > [data-testid="stColumn"] {
    width:100% !important; flex:auto !important; }
}
</style>
"""

HERO = """
<div class="rl-mast">
  <span class="rl-mark"><span class="rl-glyph" aria-hidden="true">◈</span> RoadLens</span>
  <span class="rl-badge">COMPUTER VISION</span>
</div>
<section class="rl-hero">
  <div class="rl-hero-content">
    <span class="rl-eyebrow">IMAGE CLASSIFIER</span>
    <h1>Identify a vehicle from a photo</h1>
    <p>Upload a still image with one clearly visible vehicle to see which class the trained CNN predicts.</p>
    <div class="rl-chips"><span class="rl-chip">Bus</span><span class="rl-chip">Car</span>
      <span class="rl-chip">Motorcycle</span><span class="rl-chip">Truck</span></div>
  </div>
</section>
"""


def score_panel(scores: list[tuple[str, float]]) -> str:
    winner, confidence = scores[0]
    rows = []
    for label, score in scores:
        value = score * 100
        row_class = "rl-score rl-score--top" if label == winner else "rl-score"
        rows.append(
            f'<div class="{row_class}"><div class="rl-score-label"><span>{label.title()}</span>'
            f'<b>{value:.1f}%</b></div><div class="rl-track" aria-hidden="true">'
            f'<span style="width:{value:.3f}%"></span></div></div>'
        )
    return (
        f'<div class="rl-top"><div><small>Top prediction</small><strong>{winner.title()}</strong></div>'
        f'<div><small>Model score</small><strong>{confidence:.1%}</strong></div></div>'
        + "".join(rows)
    )


def main():
    st.set_page_config(page_title="RoadLens · Vehicle Classifier", page_icon="🚘", layout="wide")
    st.html(STYLE)
    st.html(HERO)
    left, right = st.columns([1, 1], gap="medium")
    scores = None
    invalid = False
    model_ready = MODEL_FILE.is_file()
    with left:
        with st.container(key="photo_panel"):
            st.html('<section class="rl-section"><span class="rl-kicker">01 / INPUT</span>'
                    '<h2>Vehicle photo</h2><p>Choose a clear photo rather than a full traffic scene.</p></section>')
            photo_file = st.file_uploader("Vehicle photo", type=["jpg", "jpeg", "png", "webp"],
                                          label_visibility="collapsed", max_upload_size=MAX_MB,
                                          disabled=not model_ready)
            if not model_ready:
                st.error("The trained model is missing. Add vehicle_cnn.pt beside app.py.")
            elif photo_file is not None:
                try:
                    photo = read_photo(photo_file.getvalue())
                except ValueError as exc:
                    st.error(str(exc))
                    invalid = True
                else:
                    preview = photo.copy()
                    preview.thumbnail((640, 350), Image.Resampling.LANCZOS)
                    st.image(preview, caption=f"Uploaded photo · {photo.width} × {photo.height} px")
                    try:
                        with st.spinner("Classifying photo…"):
                            net = load_model(str(MODEL_FILE), MODEL_FILE.stat().st_mtime_ns)
                            scores = predict(net, photo)
                    except Exception:
                        LOGGER.exception("Could not load the bundled model or classify the photo")
                        st.error("The model could not run. Check that the original vehicle_cnn.pt is beside app.py.")
                        invalid = True

    with right:
        with st.container(key="result_panel"):
            st.html('<section class="rl-section"><span class="rl-kicker">02 / OUTPUT</span>'
                    '<h2>Classification</h2><p>See how the model scored each of the four classes.</p></section>')
            if scores:
                st.html(score_panel(scores))
                st.caption("Model scores rank the four classes. They are not guarantees of correctness.")
            else:
                hint = ("Choose another photo to see a prediction." if invalid else
                        "Add a photo to see the top prediction and all four model scores.")
                st.html(f'<div class="rl-empty">{hint}</div>')

    with st.expander("Training results and limitations"):
        st.html('<div class="rl-eval"><div><b>99.63%</b>Training accuracy</div>'
                '<div><b>74.14%</b>Validation accuracy</div><div><b>65.52%</b>Test accuracy</div></div>')
        st.markdown("The CNN trained from scratch for **25 epochs**. After deduplication, the split was "
                    "**270 train / 58 validation / 58 test**. The model got **38 of 58** test images correct.")
        st.markdown("The train/validation gap suggests overfitting. This is a classroom model, not a "
                    "traffic-camera detector. It cannot localize or count vehicles or recognize bicycles.")
    st.html('<div class="rl-foot">Shehryar Ali · Vehicle Type Classification with PyTorch · '
            'Uploads are processed in memory by the app.</div>')


if __name__ == "__main__":
    main()

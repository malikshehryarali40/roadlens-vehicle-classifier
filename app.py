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
:root {--rl-bg:#081219;--rl-panel:#10212c;--rl-line:#263e49;--rl-text:#eaf4f7;--rl-muted:#acc1c9;--rl-lime:#b5ee72;--rl-teal:#41d4c2;}
.stApp {background:#081219;color:var(--rl-text);}
[data-testid="stHeader"] {background:rgba(8,18,25,.94);}
[data-testid="stHeader"] button {color:#eaf4f7;}
[data-testid="stMainBlockContainer"] {max-width:1190px;padding-top:4.1rem;padding-bottom:1.8rem;}
.rl-mast {display:flex;justify-content:space-between;align-items:center;gap:12px;margin:0 0 14px;color:var(--rl-text);}
.rl-mark {display:flex;align-items:center;gap:10px;font:800 23px system-ui;letter-spacing:-.035em;}
.rl-glyph {display:grid;place-items:center;width:35px;height:35px;border-radius:10px;background:var(--rl-lime);color:#12221b;font:800 21px monospace;}
.rl-badge {border:1px solid #3b535c;color:#bde5dc;font:800 10px system-ui;letter-spacing:.13em;border-radius:30px;padding:7px 10px;white-space:nowrap;}
.rl-hero {display:grid;grid-template-columns:minmax(0,1.5fr) minmax(190px,1fr);gap:25px;align-items:center;position:relative;
  isolation:isolate;overflow:hidden;background:linear-gradient(115deg,#142a35 0%,#10242c 72%,#123c38);
  border:1px solid #294955;border-radius:23px;padding:31px 36px;}
.rl-hero::before {content:"";position:absolute;inset:0 0 0 54%;background:
  repeating-linear-gradient(90deg,#55d9b71a 0 1px,transparent 1px 25px),
  repeating-linear-gradient(0deg,#55d9b71a 0 1px,transparent 1px 25px);
  mask-image:linear-gradient(90deg,transparent,#000);pointer-events:none;}
.rl-hero-content {z-index:1;}
.rl-eyebrow {color:var(--rl-lime);font:800 11px system-ui;letter-spacing:.16em;}
.rl-hero h1 {font-size:clamp(30px,4.9vw,47px);line-height:1.06;letter-spacing:-.045em;color:#fff;margin:11px 0 11px;padding:0;}
.rl-hero p {font:14px/1.6 system-ui;color:#c3d6dc;margin:0;max-width:470px;}
.rl-chips {display:flex;gap:7px;flex-wrap:wrap;margin-top:17px;}
.rl-chip {background:#203e42;border:1px solid #40615f;border-radius:40px;padding:5px 10px;font:700 11px system-ui;color:#d9f2e9;}
.rl-lens {display:grid;place-items:center;z-index:1;min-height:150px;}
.rl-lens svg {width:100%;max-width:290px;}
.rl-strip {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:0 0 3px;}
.rl-stat {background:#10212c;border:1px solid var(--rl-line);border-radius:14px;padding:12px 14px;}
.rl-stat small {display:block;color:var(--rl-muted);font:11px/1.35 system-ui;}
.rl-stat b {display:block;font:800 20px system-ui;letter-spacing:-.03em;color:#edf6f6;margin:3px 0;}
.rl-stat .rl-over {font:800 9px system-ui;letter-spacing:.11em;color:#92bcae;}
.st-key-photo_panel,.st-key-result_panel {background:var(--rl-panel);border:1px solid var(--rl-line);border-radius:18px;padding:17px;color:var(--rl-text);}
.rl-section {color:var(--rl-text);font-family:system-ui,sans-serif;}
.rl-section .rl-kicker {font:800 10px system-ui;letter-spacing:.13em;color:var(--rl-lime);}
.rl-section h2 {font-size:23px;color:#eaf4f7;letter-spacing:-.035em;margin:5px 0;padding:0;}
.rl-section p {font:13px/1.5 system-ui;color:var(--rl-muted);margin:0;}
.st-key-photo_panel [data-testid="stFileUploaderDropzone"] {border:1px dashed #4d796f;background:#142a33;border-radius:12px;}
.st-key-photo_panel [data-testid="stFileUploaderDropzone"] div,
.st-key-photo_panel [data-testid="stFileUploaderFileName"],.st-key-photo_panel [data-testid="stFileUploaderDropzoneInstructions"],
.st-key-photo_panel [data-testid="stFileUploaderDropzoneInstructions"] small {color:#c8dfe3!important;}
.st-key-photo_panel [data-testid="stFileUploaderDropzone"] button {background:#b5ee72;color:#14261e;border:0;border-radius:9px;font-weight:800;}
.st-key-photo_panel [data-testid="stFileUploader"] button:not([data-testid="stFileUploaderDropzone"] button){color:#d6e9eb;}
.stApp [data-testid="stCaptionContainer"] p {color:#a9c0c7!important;}
.rl-empty {background:#122832;border:1px dashed #3e5861;border-radius:13px;padding:24px 16px;color:#b5c9ce;font:14px/1.6 system-ui;}
.rl-empty strong {color:#edf7f5;}
.rl-photo-guide {padding:12px 14px;border-radius:12px;background:#142a33;color:#c1d3d9;font:12px/1.55 system-ui;}
.rl-photo-guide strong {color:#b5ee72;}
.rl-top {display:flex;justify-content:space-between;align-items:center;gap:12px;padding:15px 16px;border-radius:13px;background:#203a32;border:1px solid #49745b;}
.rl-top small {display:block;text-transform:uppercase;font:800 10px system-ui;color:#b5ee72;letter-spacing:.1em;margin-bottom:3px;}
.rl-top strong {font:800 30px/1.18 system-ui;letter-spacing:-.04em;color:#f5fcf4;}
.rl-score {margin-top:13px;font:13px system-ui;color:#c3d8de;}
.rl-score-label {display:flex;justify-content:space-between;gap:8px;margin-bottom:6px;}
.rl-score-label b {color:#eaf4f7;}
.rl-track {display:block;height:7px;border-radius:99px;background:#29434e;overflow:hidden;}
.rl-track span {display:block;height:100%;border-radius:99px;background:#59999d;}
.rl-score--top .rl-track span {background:#b5ee72;}
.rl-score--top .rl-score-label {color:#e0f8ca;}
.rl-eval {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;}
.rl-eval div {background:#172e38;border:1px solid #2b454e;border-radius:11px;padding:10px 12px;color:#b5c9ce;font:12px/1.35 system-ui;}
.rl-eval b {display:block;color:#eaf4f7;font:800 23px system-ui;}
.stApp [data-testid="stExpander"] details {background:#10212c;color:#eaf4f7;border-color:var(--rl-line);}
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] p,
.stApp [data-testid="stExpander"] strong {color:#c7d8df;}
.rl-foot {color:#93b0b9;font:12px/1.4 system-ui;border-top:1px solid #2a414b;padding-top:9px;}
@media(max-width:750px) {
 [data-testid="stMainBlockContainer"] {padding:3.75rem 1rem 1.4rem;}
 .rl-hero {grid-template-columns:1fr;gap:0;padding:23px 18px;border-radius:17px;}
 .rl-lens {display:none;}
 .rl-strip {grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;}
 .rl-stat {padding:10px 11px;}
 .rl-mark {font-size:19px;}
 .rl-badge {letter-spacing:.05em;font-size:9px;}
 .st-key-photo_panel,.st-key-result_panel {padding:13px;}
 .st-key-photo_panel [data-testid="stImage"] img {max-height:240px;object-fit:contain;}
 [data-testid="stHorizontalBlock"]:has(.st-key-photo_panel){flex-direction:column;}
 [data-testid="stHorizontalBlock"]:has(.st-key-photo_panel)>[data-testid="stColumn"]{width:100%!important;flex:auto!important;}
 .rl-eval div {padding:8px 6px;font-size:10px;}
 .rl-eval b {font-size:17px;}
}
.rl-lens {background-image:url("data:image/svg+xml;charset=UTF-8,%3Csvg%20viewBox%3D%220%200%20307%20170%22%20fill%3D%22none%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%0A%20%20%3Cpath%20d%3D%22M42%2016H20V41M267%2016H289V41M20%20129V154H42M289%20129V154H267%22%20stroke%3D%22%23b5ee72%22%20stroke-width%3D%223%22%20stroke-linecap%3D%22round%22%2F%3E%0A%20%20%3Cpath%20d%3D%22M44%20115L48%2092%20Q64%2077%20102%2073L131%2042%20Q165%2027%20198%2043L231%2074%20Q257%2077%20268%2094L269%20116L240%20116%20Q224%2089%20207%20116H104Q90%2094%2073%20116Z%22%20fill%3D%22%23255657%22%20stroke%3D%22%238db8b5%22%20stroke-width%3D%222%22%2F%3E%0A%20%20%3Cpath%20d%3D%22M110%2073L138%2047Q164%2036%20192%2049L216%2073Z%22%20fill%3D%22%23122c38%22%20stroke%3D%22%23a5d6c6%22%2F%3E%0A%20%20%3Ccircle%20cx%3D%2288%22%20cy%3D%22114%22%20r%3D%2218%22%20fill%3D%22%23102a36%22%20stroke%3D%22%238cb4ad%22%20stroke-width%3D%222%22%2F%3E%3Ccircle%20cx%3D%22223%22%20cy%3D%22114%22%20r%3D%2218%22%20fill%3D%22%23102a36%22%20stroke%3D%22%238cb4ad%22%20stroke-width%3D%222%22%2F%3E%0A%20%20%3Cpath%20d%3D%22M44%2083H268%22%20stroke%3D%22%23b5ee72%22%20stroke-width%3D%221.5%22%20stroke-dasharray%3D%225%205%22%2F%3E%3Ccircle%20cx%3D%22152%22%20cy%3D%2283%22%20r%3D%225%22%20stroke%3D%22%23b5ee72%22%2F%3E%0A%20%3C%2Fsvg%3E");background-size:contain;background-position:center;background-repeat:no-repeat;}
.st-key-photo_panel [data-testid="stFileChip"] {background:#203940!important;color:#e8f2ef!important;border:1px solid #4a706b;}
.st-key-photo_panel [data-testid="stFileChip"] [data-testid="stFileChipName"],.st-key-photo_panel [data-testid="stFileChip"] div,.st-key-photo_panel [data-testid="stFileChip"] p,.st-key-photo_panel [data-testid="stFileChip"] span,.st-key-photo_panel [data-testid="stFileChip"] small {color:#e8f2ef!important;}
.st-key-photo_panel [data-testid="stFileChipDeleteBtn"] button {background:transparent!important;color:#b5ee72!important;}
</style>
"""

HERO = """
<div class="rl-mast"><span class="rl-mark"><span class="rl-glyph" aria-hidden="true">⌖</span> RoadLens Studio</span>
<span class="rl-badge">COMPUTER VISION</span></div>
<section class="rl-hero">
 <div class="rl-hero-content"><span class="rl-eyebrow">VEHICLE CLASSIFICATION LAB</span>
 <h1>One vehicle.<br>Four possible classes.</h1>
 <p>Upload a clear still photo and the saved CNN ranks its four vehicle labels. The original checkpoint runs locally on CPU.</p>
 <div class="rl-chips"><span class="rl-chip">Bus</span><span class="rl-chip">Car</span><span class="rl-chip">Motorcycle</span><span class="rl-chip">Truck</span></div></div>
 <div class="rl-lens" aria-hidden="true">
 </div>
</section>
<div class="rl-strip">
 <div class="rl-stat"><span class="rl-over">MODEL</span><b>4</b><small>Convolution layers</small></div>
 <div class="rl-stat"><span class="rl-over">INPUT</span><b>96 × 96</b><small>Network resolution</small></div>
 <div class="rl-stat"><span class="rl-over">TRAINING</span><b>25</b><small>Completed epochs</small></div>
 <div class="rl-stat"><span class="rl-over">HELD-OUT TEST</span><b>65.52%</b><small>38 / 58 correct</small></div>
</div>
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
        f'<div class="rl-top"><div><small>Top model label</small><strong>{winner.title()}</strong></div>'
        f'<div><small>Model score</small><strong>{confidence:.1%}</strong></div></div>'
        + "".join(rows)
    )


def main():
    st.set_page_config(page_title="RoadLens Studio · Vehicle Classifier", page_icon="🚘", layout="wide")
    st.html(STYLE)
    st.html(HERO)
    left, right = st.columns([1.18, 1], gap="medium")
    scores = None
    invalid = False
    model_ready = MODEL_FILE.is_file()
    with left:
        with st.container(key="photo_panel"):
            st.html('<section class="rl-section"><span class="rl-kicker">01 / IMAGE INPUT</span>'
                    '<h2>Vehicle photo</h2><p>Choose a still image with one prominent vehicle.</p></section>')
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
                    preview.thumbnail((720, 400), Image.Resampling.LANCZOS)
                    st.image(preview, caption=f"Uploaded photo · {photo.width} × {photo.height} px")
                    try:
                        with st.spinner("Classifying photo…"):
                            net = load_model(str(MODEL_FILE), MODEL_FILE.stat().st_mtime_ns)
                            scores = predict(net, photo)
                    except Exception:
                        LOGGER.exception("Could not load the bundled model or classify the photo")
                        st.error("The model could not run. Check that the original vehicle_cnn.pt is beside app.py.")
                        invalid = True
            else:
                st.html('<div class="rl-photo-guide"><strong>Capture guide</strong><br>'
                        'JPEG, PNG or WebP · up to 10 MB and 16 megapixels. '
                        'Use a well-lit, unobstructed photo rather than a full traffic scene.</div>')
    with right:
        with st.container(key="result_panel"):
            st.html('<section class="rl-section"><span class="rl-kicker">02 / MODEL OUTPUT</span>'
                    '<h2>Classification</h2><p>See every model score from the saved four-class CNN.</p></section>')
            if scores:
                st.html(score_panel(scores))
                st.caption("Softmax scores rank the four classes; they are uncalibrated and do not guarantee a correct label.")
            else:
                hint = ("Choose another photo to see a prediction." if invalid else
                        "Upload a photo to see the top model label and all four scores.")
                st.html(f'<div class="rl-empty"><strong>No prediction yet.</strong><br>{hint}</div>')
            st.html('<div class="rl-photo-guide"><strong>Model scope:</strong> bus, car, motorcycle, truck. '
                    'This app does not detect or count multiple vehicles, recognize bicycles or verify vehicle condition.</div>')
    with st.expander("Model card · training results and limitations"):
        st.html('<div class="rl-eval"><div><b>99.63%</b>Training accuracy</div>'
                '<div><b>74.14%</b>Validation accuracy</div><div><b>65.52%</b>Test accuracy</div></div>')
        st.markdown("The original CNN trained from scratch for **25 epochs**. After deduplication, the split was "
                    "**270 train / 58 validation / 58 test**. The model got **38 of 58** test images correct.")
        st.markdown("The train/validation gap suggests overfitting. This is an educational classifier, not a validated "
                    "traffic-camera detector. It cannot localize or count vehicles. Model scores are not calibrated.")
    st.html('<div class="rl-foot">Shehryar Ali · Vehicle Type Classification with PyTorch · '
            'Inference-only; uploads are processed in memory.</div>')


if __name__ == "__main__":
    main()

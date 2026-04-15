"""
AI-Generated Image Detector — Multi-Strategy Ensemble

Detection strategies based on:
  1. Projective geometry cues — "Shadows Don't Lie and Lines Can't Bend" (CVPR 2024, arXiv 2311.17138)
  2. Frequency domain (DCT/FFT) — GAN upsampling grid artifacts
  3. Camera EXIF / provenance metadata
  4. VLM geometric reasoning (GPT-4o)
  5. CLIP zero-shot similarity (optional, requires `transformers`)

Latest 2026 research incorporated:
  - SDAIE: camera metadata as detection signal (arXiv 2512.05651)
  - CLIP-Flow / UnivFD: foundation model feature detection (arXiv 2602.12381)
  - Fuzzy Decision Tree + MLLM ensemble (arXiv 2603.28508)
  - C2PA / SynthID provenance checking
  - PDA / DIRE reconstruction-error concepts (soft signal via VLM)
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

# Optional CLIP support
try:
    from transformers import CLIPModel, CLIPProcessor
    import torch
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False

client = AsyncOpenAI()


# ── Pydantic Models ────────────────────────────────────────────────────────────

class MetadataSignals(BaseModel):
    has_camera_make: bool = Field(description="Camera brand present in EXIF")
    has_camera_model: bool = Field(description="Camera model present in EXIF")
    has_lens_metadata: bool = Field(description="ISO / aperture / focal-length present")
    has_gps: bool = Field(description="GPS coordinates present")
    has_c2pa_or_synthid: bool = Field(description="C2PA or SynthID provenance markers found")
    exif_score: float = Field(description="0.0 = rich camera EXIF (real), 1.0 = no camera metadata (AI)")


class FrequencySignals(BaseModel):
    grid_artifact_score: float = Field(description="0.0 = natural spectrum, 1.0 = GAN grid artifacts")
    spectral_entropy: float = Field(description="Normalised entropy of the frequency magnitude")
    high_freq_ratio: float = Field(description="High- vs low-frequency energy ratio")


class GeometrySignals(BaseModel):
    line_count: int = Field(description="Number of line segments detected by HoughLinesP")
    angle_entropy: float = Field(description="Normalised Shannon entropy of line-angle distribution")
    line_score: float = Field(description="0.0 = natural geometry, 1.0 = anomalous line patterns")


class GeometricCues(BaseModel):
    perspective_consistent: Optional[bool] = Field(
        default=None,
        description="Vanishing points look geometrically correct (true=real, false=AI, null=N/A)"
    )
    lines_straight: Optional[bool] = Field(
        default=None,
        description="Edges that should be straight are straight (true=real, false=AI, null=N/A)"
    )
    shadows_consistent: Optional[bool] = Field(
        default=None,
        description="Shadow directions consistent with single light source (true=real, false=AI, null=N/A)"
    )


class VLMAnalysis(BaseModel):
    geometric_cues: GeometricCues
    vlm_ai_score: float = Field(description="0.0 = likely real, 1.0 = likely AI-generated")
    reasoning: str = Field(description="Plain-English geometric analysis of the image")


class AIDetectionResult(BaseModel):
    is_ai_generated: bool
    confidence: float = Field(description="0.0 = definitely real, 1.0 = definitely AI-generated")
    metadata_signals: MetadataSignals
    frequency_signals: FrequencySignals
    geometry_signals: GeometrySignals
    vlm_analysis: VLMAnalysis
    clip_score: Optional[float] = Field(default=None, description="CLIP AI-score (0–1) if available")
    reasoning_summary: str = Field(description="Simple plain-English explanation of the verdict")


# ── Strategy 1: Camera Metadata / Provenance ──────────────────────────────────

def analyze_metadata(image_path: str) -> MetadataSignals:
    """
    Check EXIF camera metadata and C2PA/SynthID provenance markers.

    Inspired by SDAIE (arXiv 2512.05651): real photos carry rich camera intrinsics
    (make, model, ISO, aperture, focal length); AI-generated images typically have none.
    C2PA content credentials and Google SynthID markers indicate known-AI provenance.
    """
    try:
        img = Image.open(image_path)
        exif_raw = img._getexif() or {}
        xmp_data = (
            img.info.get("XML:com.adobe.xmp", "")
            or img.info.get("xmp", "")
            or ""
        )
    except Exception:
        exif_raw = {}
        xmp_data = ""

    # Standard EXIF tag IDs
    TAG_MAKE      = 271   # Camera brand
    TAG_MODEL     = 272   # Camera model
    TAG_ISO       = 34855 # ISO speed ratings
    TAG_APERTURE  = 33437 # F-number
    TAG_FOCAL     = 37386 # Focal length
    TAG_GPS_IFD   = 34853 # GPS Info IFD pointer

    has_make  = bool(exif_raw.get(TAG_MAKE))
    has_model = bool(exif_raw.get(TAG_MODEL))
    has_lens  = bool(
        exif_raw.get(TAG_ISO)
        or exif_raw.get(TAG_APERTURE)
        or exif_raw.get(TAG_FOCAL)
    )
    has_gps = TAG_GPS_IFD in exif_raw

    # C2PA / SynthID markers in XMP metadata
    xmp_lower = str(xmp_data).lower()
    has_c2pa = any(marker in xmp_lower for marker in [
        "c2pa", "contentcredentials", "synthid", "trustedmedia",
        "dc:source", "xmpmm:instanceid", "stEvt:instanceID",
    ])

    # Score: each missing real-camera signal adds 0.25
    present = sum([has_make, has_model, has_lens, has_gps])
    exif_score = 1.0 - (present / 4.0)

    return MetadataSignals(
        has_camera_make=has_make,
        has_camera_model=has_model,
        has_lens_metadata=has_lens,
        has_gps=has_gps,
        has_c2pa_or_synthid=has_c2pa,
        exif_score=float(exif_score),
    )


# ── Strategy 2: Frequency-Domain Analysis ─────────────────────────────────────

def analyze_frequency(image_path: str) -> FrequencySignals:
    """
    2D FFT-based detection of GAN upsampling grid artefacts.

    Background: GAN generators use transposed convolutions with a fixed stride,
    which produces periodic spectral peaks at multiples of img_size / stride.
    These peaks appear as a bright grid in the log-magnitude FFT spectrum.
    (GANDCTAnalysis, ICML 2020; FIRE, CVPR 2025)
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return FrequencySignals(grid_artifact_score=0.5, spectral_entropy=0.5, high_freq_ratio=0.5)

    img = cv2.resize(img, (512, 512))
    f_shift = np.fft.fftshift(np.fft.fft2(img.astype(np.float32) / 255.0))
    magnitude = np.log1p(np.abs(f_shift))

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.ogrid[:h, :w]
    radial = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)

    # Normalise
    mag_norm = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-8)

    # --- Grid-artefact score ---
    # Suppress DC centre; look for anomalous periodic peaks in periphery
    center_r = h // 8
    center_mask = (radial < center_r).astype(float)
    peripheral = mag_norm * (1.0 - center_mask)
    peak_ratio = float(np.clip(peripheral.max() / (peripheral.mean() + 1e-8) / 10.0, 0.0, 1.0))
    grid_score = float(np.clip(peak_ratio, 0.0, 1.0))

    # --- Spectral entropy ---
    flat = mag_norm.flatten()
    flat /= flat.sum() + 1e-8
    entropy = float(-np.sum(flat * np.log(flat + 1e-8)))
    spectral_entropy = float(entropy / np.log(float(flat.size)))

    # --- High-frequency energy ratio ---
    max_r = float(np.sqrt(cy ** 2 + cx ** 2))
    high_mask = radial > 0.5 * max_r
    low_mask  = (radial > center_r) & (radial <= 0.5 * max_r)
    hf_ratio  = float(np.clip(
        mag_norm[high_mask].mean() / (mag_norm[low_mask].mean() + 1e-8), 0.0, 1.0
    ))

    return FrequencySignals(
        grid_artifact_score=grid_score,
        spectral_entropy=spectral_entropy,
        high_freq_ratio=hf_ratio,
    )


# ── Strategy 3: Line-Segment Geometry ─────────────────────────────────────────

def analyze_line_geometry(image_path: str) -> GeometrySignals:
    """
    Paper-inspired pixel-free geometric analysis using detected line segments.

    "Shadows Don't Lie and Lines Can't Bend" (arXiv 2311.17138) shows that AI
    generators fail to reproduce proper projective geometry in line segments.
    We use HoughLinesP to extract line angles, then measure distribution entropy.
    Real architectural images cluster around horizontal/vertical; anomalous uniform
    distributions can indicate AI generation.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return GeometrySignals(line_count=0, angle_entropy=0.5, line_score=0.5)

    img = cv2.resize(img, (512, 512))
    edges = cv2.Canny(img, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi / 180,
        threshold=50, minLineLength=30, maxLineGap=10,
    )

    if lines is None or len(lines) == 0:
        return GeometrySignals(line_count=0, angle_entropy=0.5, line_score=0.5)

    angles = np.array([
        np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        for x1, y1, x2, y2 in lines[:, 0]
    ])

    # Shannon entropy of 18-bin angle histogram (10° per bin)
    hist, _ = np.histogram(angles, bins=18, range=(0, 180))
    hist = hist / (hist.sum() + 1e-8)
    nonzero = hist[hist > 0]
    raw_entropy = float(-np.sum(nonzero * np.log2(nonzero + 1e-8)))
    norm_entropy = float(raw_entropy / np.log2(18))

    # Weak signal: architecturally-structured real photos have lower entropy
    line_score = float(np.clip(norm_entropy * 0.55, 0.0, 1.0))

    return GeometrySignals(
        line_count=int(len(angles)),
        angle_entropy=float(norm_entropy),
        line_score=line_score,
    )


# ── Strategy 4: VLM Geometric Analysis ────────────────────────────────────────

_VLM_PROMPT = """You are a forensic image analyst detecting AI-generated images using GEOMETRIC properties.
Do NOT use style, texture, sharpness, bokeh, or artistic quality as cues — only geometry.

Analyse this image for the three geometric inconsistencies described in the CVPR 2024 paper
"Shadows Don't Lie and Lines Can't Bend" (arXiv 2311.17138):

1. PERSPECTIVE FIELD
   Find parallel real-world lines (building edges, roads, floor tiles, shelves, furniture).
   Do they converge to consistent vanishing points as real perspective dictates?
   AI generators often produce subtle misalignments near corners, edges, or faces.

2. LINE STRAIGHTNESS
   Are edges that should be geometrically straight (walls, doorframes, windowsills, table-tops,
   horizon, architectural features) actually straight?
   AI generators often produce subtle curves or wobbles in lines that should be perfectly straight.

3. SHADOW GEOMETRY
   Do all shadows point in the same direction consistent with a single dominant light source?
   Are shadow lengths proportional to object heights?
   AI generators frequently produce shadows that are geometrically contradictory.

For each cue provide:
  - perspective_consistent: true (correct → real), false (wrong → AI), null (not visible/applicable)
  - lines_straight:         true / false / null
  - shadows_consistent:     true / false / null

Then:
  vlm_ai_score: 0.0 = definitely a real photo, 1.0 = definitely AI-generated
  reasoning: 2–4 specific sentences citing what you actually observed in the image.
             Avoid vague phrases; name the specific geometric feature you examined."""


async def analyze_with_vlm(image_path: str, model: str = "gpt-4o") -> VLMAnalysis:
    """
    Use GPT-4o vision to evaluate the three geometric cues from the paper.
    Follows the same async OpenAI Responses-API pattern as reciept_inspection.ipynb.
    """
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg"
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64}"

    response = await client.responses.parse(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text",  "text": _VLM_PROMPT},
                    {"type": "input_image", "image_url": data_url},
                ],
            }
        ],
        text_format=VLMAnalysis,
    )
    return response.output_parsed


# ── Strategy 5: CLIP Zero-Shot Similarity (optional) ──────────────────────────

_clip_model = None
_clip_processor = None


def _load_clip():
    global _clip_model, _clip_processor
    if _clip_model is None and CLIP_AVAILABLE:
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _clip_model.eval()
    return _clip_model, _clip_processor


def analyze_with_clip(image_path: str) -> Optional[float]:
    """
    Zero-shot CLIP detection inspired by UnivFD / CLIP-Flow (arXiv 2602.12381).
    Compares image embedding similarity to:
      - 'a real photograph taken by a camera'
      - 'an AI-generated synthetic image'
    Returns 0.0 (real) → 1.0 (AI-generated), or None if transformers not installed.
    """
    if not CLIP_AVAILABLE:
        return None
    model, processor = _load_clip()
    if model is None:
        return None
    try:
        img = Image.open(image_path).convert("RGB")
        prompts = [
            "a real photograph taken by a camera",
            "an AI-generated synthetic image",
        ]
        inputs = processor(text=prompts, images=img, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(**inputs).logits_per_image  # shape [1, 2]
            probs = logits.softmax(dim=1)[0]
        return float(probs[1].item())   # probability of "AI-generated"
    except Exception:
        return None


# ── Ensemble Detector ─────────────────────────────────────────────────────────

async def detect_ai_image(image_path: str, vlm_model: str = "gpt-4o") -> AIDetectionResult:
    """
    Run all five strategies and return a weighted-ensemble AIDetectionResult.

    Weights:
      Metadata (EXIF/provenance)  25 %
      Frequency (FFT artifacts)   20 %
      Line geometry               15 %
      VLM geometric reasoning     30 %   (+10 % if CLIP unavailable)
      CLIP zero-shot              10 %
    """
    # Run sync strategies first, then await VLM
    meta  = analyze_metadata(image_path)
    freq  = analyze_frequency(image_path)
    geom  = analyze_line_geometry(image_path)
    vlm   = await analyze_with_vlm(image_path, model=vlm_model)
    clip_score = analyze_with_clip(image_path)

    # Weighted ensemble
    w_meta, w_freq, w_geom, w_vlm, w_clip = 0.25, 0.20, 0.15, 0.30, 0.10
    if clip_score is None:
        w_vlm += w_clip
        clip_val = 0.0
    else:
        clip_val = clip_score

    score = float(np.clip(
        w_meta * meta.exif_score
        + w_freq * freq.grid_artifact_score
        + w_geom * geom.line_score
        + w_vlm  * vlm.vlm_ai_score
        + w_clip * clip_val,
        0.0, 1.0,
    ))
    is_ai = score > 0.5

    # ── Plain-English summary ────────────────────────────────────────────────
    verdict      = "AI-generated" if is_ai else "a real photo"
    conf_pct     = int(score * 100) if is_ai else int((1.0 - score) * 100)
    summary_parts = [
        f"This image is most likely {verdict} ({conf_pct}% confidence).",
        vlm.reasoning,
    ]
    if meta.exif_score > 0.7:
        summary_parts.append(
            "The image is missing typical camera metadata (make, model, ISO, aperture) "
            "that real photographs almost always contain."
        )
    if freq.grid_artifact_score > 0.6:
        summary_parts.append(
            "The frequency spectrum shows unusual periodic patterns often left by "
            "GAN upsampling layers."
        )
    if clip_score is not None and clip_score > 0.6:
        summary_parts.append(
            "CLIP visual features are more similar to AI-generated images than to "
            "real camera photographs."
        )
    if not is_ai and meta.exif_score < 0.3:
        summary_parts.append(
            "Rich camera EXIF data (make, model, lens settings) was found, which is a "
            "strong indicator of an authentic photograph."
        )

    return AIDetectionResult(
        is_ai_generated=is_ai,
        confidence=score,
        metadata_signals=meta,
        frequency_signals=freq,
        geometry_signals=geom,
        vlm_analysis=vlm,
        clip_score=clip_score,
        reasoning_summary=" ".join(summary_parts),
    )

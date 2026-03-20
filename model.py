"""
AI Image/Video Detector — Model Module
Uses EfficientNet-B4 fine-tuned for real vs AI-generated classification.
Can be swapped for CNNDetection or UniversalFakeDetect weights.
"""

import torch
import torch.nn as nn
import timm
import numpy as np
from torchvision import transforms
from PIL import Image
import cv2
import os
import urllib.request

# ─── Config ───────────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "models/detector.pth"
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.5

# ─── Transform pipeline ───────────────────────────────────────────────────────

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ─── Model ────────────────────────────────────────────────────────────────────

class AIDetector(nn.Module):
    """
    EfficientNet-B4 backbone with a 2-class head.
    class 0 = Real, class 1 = AI Generated
    """
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            'efficientnet_b4',
            pretrained=True,
            num_classes=2
        )

    def forward(self, x):
        return self.backbone(x)


_model = None

def get_model():
    """Lazy-load the model once and cache it."""
    global _model
    if _model is None:
        print(f"[detector] Loading model on {DEVICE}...")
        _model = AIDetector().to(DEVICE)

        # Load fine-tuned weights if available
        if os.path.exists(MODEL_PATH):
            state = torch.load(MODEL_PATH, map_location=DEVICE)
            _model.load_state_dict(state)
            print("[detector] Loaded fine-tuned weights.")
        else:
            print("[detector] No fine-tuned weights found — using ImageNet pretrained.")
            print("[detector] For better accuracy, train/download real detector weights.")

        _model.eval()
    return _model


# ─── Frequency analysis (FFT artifact detection) ──────────────────────────────

def fft_score(img: Image.Image) -> float:
    """
    Compute a frequency-domain anomaly score.
    AI-generated images often show unusual high-frequency artifacts.
    Returns a float 0-1 (higher = more suspicious).
    """
    gray = np.array(img.convert('L'), dtype=np.float32)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    radius = min(h, w) // 4

    # Ratio of high-freq energy to total energy
    mask = np.zeros_like(magnitude)
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
    mask[dist > radius] = 1
    high_freq = np.sum(magnitude * mask)
    total = np.sum(magnitude) + 1e-8

    raw = float(high_freq / total)
    # Normalize to rough 0-1 range (empirically calibrated)
    score = min(max((raw - 0.6) * 5, 0), 1)
    return score


# ─── Image prediction ─────────────────────────────────────────────────────────

def predict_image(image_path: str) -> dict:
    """
    Run detection on a single image.
    Returns dict with label, confidence, fft_score, and verdict.
    """
    model = get_model()

    img = Image.open(image_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    nn_score = float(probs[1].item())       # prob of AI-generated
    freq_score = fft_score(img)

    # Weighted ensemble: 80% neural, 20% FFT
    combined = 0.80 * nn_score + 0.20 * freq_score

    label = "AI Generated" if combined >= CONFIDENCE_THRESHOLD else "Real"

    return {
        "label": label,
        "confidence": round(combined * 100, 1),
        "nn_score": round(nn_score * 100, 1),
        "fft_score": round(freq_score * 100, 1),
        "verdict": _verdict(combined),
        "type": "image"
    }


# ─── Video prediction ─────────────────────────────────────────────────────────

def predict_video(video_path: str, sample_every: int = 15, max_frames: int = 30) -> dict:
    """
    Sample frames from a video and aggregate predictions.
    Returns dict with label, confidence, frame_count, and per-frame scores.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video file.")

    model = get_model()
    frame_scores = []
    frame_idx = 0

    while cap.isOpened() and len(frame_scores) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            tensor = transform(img).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                logits = model(tensor)
                prob = float(torch.softmax(logits, dim=1)[0][1].item())
                frame_scores.append(prob)

        frame_idx += 1

    cap.release()

    if not frame_scores:
        raise ValueError("No frames could be extracted from the video.")

    avg_score = float(np.mean(frame_scores))
    label = "AI Generated" if avg_score >= CONFIDENCE_THRESHOLD else "Real"

    return {
        "label": label,
        "confidence": round(avg_score * 100, 1),
        "nn_score": round(avg_score * 100, 1),
        "fft_score": 0,
        "frames_analyzed": len(frame_scores),
        "verdict": _verdict(avg_score),
        "type": "video",
        "frame_scores": [round(s * 100, 1) for s in frame_scores]
    }


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _verdict(score: float) -> str:
    if score >= 0.85:
        return "Almost certainly AI generated"
    elif score >= 0.65:
        return "Likely AI generated"
    elif score >= 0.50:
        return "Possibly AI generated"
    elif score >= 0.35:
        return "Likely real"
    else:
        return "Almost certainly real"


VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff'}

def is_video(filename: str) -> bool:
    return os.path.splitext(filename.lower())[1] in VIDEO_EXTENSIONS

def is_image(filename: str) -> bool:
    return os.path.splitext(filename.lower())[1] in IMAGE_EXTENSIONS

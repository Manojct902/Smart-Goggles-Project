"""
╔══════════════════════════════════════════════════════════════════╗
║        📷  →  📝  →  🔊   Live Camera  OCR  TTS  Pipeline       ║
║                                                                  ║
║  Controls:                                                       ║
║    SPACE  →  Capture frame, run OCR, speak result                ║
║    Q      →  Quit                                                ║
║    Ctrl+C →  Quit from terminal                                  ║
╚══════════════════════════════════════════════════════════════════╝

HOW TO RUN:
    python camera_ocr_tts.py

Auto-installs all required packages on first run.
"""

# ════════════════════════════════════════════════════════════════
# STEP 0 — AUTO-INSTALL REQUIREMENTS
# ════════════════════════════════════════════════════════════════
import subprocess
import sys
import importlib

REQUIRED_PACKAGES = [
    ("cv2",          "opencv-python"),
    ("easyocr",      "easyocr"),
    ("PIL",          "Pillow"),
    ("gtts",         "gtts"),
    ("pyttsx3",      "pyttsx3"),
    ("transformers", "transformers"),
    ("torch",        "torch"),
    ("torchvision",  "torchvision"),
    ("numpy",        "numpy"),
]

def install_requirements():
    print("🔍 Checking required packages...")
    missing = []
    for import_name, pip_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing.append(pip_name)

    if missing:
        print(f"📦 Installing: {', '.join(missing)}\n")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet"] + missing
        )
        print("✅ All packages installed!\n")
    else:
        print("✅ All packages already installed!\n")

install_requirements()


# ════════════════════════════════════════════════════════════════
# STEP 1 — IMPORTS
# ════════════════════════════════════════════════════════════════
import os
import re
import cv2
import time
import platform
import threading
import numpy as np
from PIL import Image, ImageEnhance


# ════════════════════════════════════════════════════════════════
# STEP 2 — CONFIG  (edit these if needed)
# ════════════════════════════════════════════════════════════════
CAMERA_INDEX      = 0                              # 0 = default webcam
OCR_LANGUAGES     = ["en"]                         # add more: ["en", "hi"]
CONFIDENCE_CUTOFF = 0.25                           # EasyOCR confidence threshold
TROCR_MODEL       = "microsoft/trocr-base-handwritten"
TTS_ENGINE        = "google"                       # "google" or "offline"
TTS_LANG          = "en"                           # language for gTTS
TTS_SLOW          = False
OUTPUT_AUDIO      = "captured_ocr.mp3"
WINDOW_NAME       = "OCR Camera  |  SPACE=Capture  Q=Quit"


# ════════════════════════════════════════════════════════════════
# STEP 3 — PREPROCESSING
# ════════════════════════════════════════════════════════════════
def preprocess_frame(frame_bgr):
    """
    Preprocess a raw camera frame (BGR numpy array) for OCR.
    Upscale → contrast boost → sharpen → light denoise.
    Returns RGB numpy array.
    """
    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    w, h    = img_pil.size

    # Upscale if small
    if w < 1000:
        scale   = max(2, 1000 // w)
        img_pil = img_pil.resize((w * scale, h * scale), Image.LANCZOS)

    img_pil = ImageEnhance.Contrast(img_pil).enhance(2.0)
    img_pil = ImageEnhance.Sharpness(img_pil).enhance(2.5)

    img_cv   = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    denoised = cv2.fastNlMeansDenoisingColored(
        img_cv, h=5, hColor=5, templateWindowSize=7, searchWindowSize=21
    )
    return cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)


def segment_lines_from_array(frame_bgr):
    """
    Segment a BGR frame into individual text lines for TrOCR.
    Returns list of PIL Image crops.
    """
    gray     = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    dilated = cv2.dilate(binary, kernel, iterations=2)

    h_proj    = np.sum(dilated, axis=1)
    threshold = np.max(h_proj) * 0.05 if np.max(h_proj) > 0 else 1

    in_line = False
    starts, ends = [], []
    for i, val in enumerate(h_proj):
        if val > threshold and not in_line:
            starts.append(i); in_line = True
        elif val <= threshold and in_line:
            ends.append(i); in_line = False
    if in_line:
        ends.append(len(h_proj))

    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    lines   = []
    for s, e in zip(starts, ends):
        crop = img_pil.crop((0, max(0, s - 10), img_pil.width, min(img_pil.height, e + 10)))
        if crop.height > 20:
            lines.append(crop)
    return lines


# ════════════════════════════════════════════════════════════════
# STEP 4 — TEXT CLEANER
# ════════════════════════════════════════════════════════════════
def clean_ocr_text(text):
    """Remove garbage symbols and noise from raw OCR output."""
    text = text.encode("ascii", "ignore").decode("ascii")
    cleaned = []
    for line in text.splitlines():
        if re.search(r"[a-zA-Z]{2,}", line):
            line = re.sub(r"[^a-zA-Z0-9\s.,!?'\-]", "", line)
            line = re.sub(r"\s+", " ", line).strip()
            if line:
                cleaned.append(line)
    return " ".join(cleaned)


# ════════════════════════════════════════════════════════════════
# STEP 5 — OCR ENGINES
# ════════════════════════════════════════════════════════════════
def run_easyocr(frame_bgr, reader):
    """Run EasyOCR on a camera frame. Returns cleaned text."""
    processed = preprocess_frame(frame_bgr)
    results   = reader.readtext(processed, paragraph=False)

    words = [
        text for (_, text, conf) in results
        if conf >= CONFIDENCE_CUTOFF
    ]
    raw   = " ".join(words)
    clean = clean_ocr_text(raw)
    print(f"   📝 Raw  : {raw[:200]}")
    print(f"   ✨ Clean: {clean[:200]}")
    return clean


def run_trocr(frame_bgr, processor, model, device):
    """Run TrOCR on a camera frame. Returns cleaned text."""
    import torch
    lines = segment_lines_from_array(frame_bgr)
    if not lines:
        return ""

    recognized = []
    for line_img in lines:
        pixel_values = processor(
            images=line_img, return_tensors="pt"
        ).pixel_values.to(device)

        with torch.no_grad():
            generated_ids = model.generate(pixel_values)

        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        if text.strip():
            recognized.append(text)

    raw   = " ".join(recognized)
    clean = clean_ocr_text(raw)
    print(f"   📝 Raw  : {raw[:200]}")
    print(f"   ✨ Clean: {clean[:200]}")
    return clean


# ════════════════════════════════════════════════════════════════
# STEP 6 — TTS
# ════════════════════════════════════════════════════════════════
def speak(text):
    """Speak text using chosen TTS engine. Runs in a background thread."""
    if not text.strip():
        return

    if TTS_ENGINE == "google":
        from gtts import gTTS
        gTTS(text=text, lang=TTS_LANG, slow=TTS_SLOW).save(OUTPUT_AUDIO)
        _play_audio(OUTPUT_AUDIO)
    elif TTS_ENGINE == "offline":
        import pyttsx3
        e = pyttsx3.init()
        e.setProperty("rate", 150)
        e.setProperty("volume", 1.0)
        e.say(text)
        e.runAndWait()


def _play_audio(filepath):
    """Cross-platform audio playback."""
    system = platform.system()
    try:
        if system == "Windows":
            os.startfile(filepath)
        elif system == "Darwin":
            subprocess.call(["afplay", filepath])
        else:
            for player in ["mpg123", "mpg321", "ffplay", "aplay"]:
                if subprocess.call(["which", player],
                                   stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL) == 0:
                    args = [player, "-q", filepath] if player != "ffplay" else \
                           [player, "-nodisp", "-autoexit", "-loglevel", "quiet", filepath]
                    subprocess.call(args)
                    return
            print("   ⚠️  No audio player found. Run: sudo apt install mpg123")
    except Exception as ex:
        print(f"   ⚠️  Playback error: {ex}")


def speak_in_background(text):
    """Fire-and-forget TTS so the camera loop never blocks."""
    t = threading.Thread(target=speak, args=(text,), daemon=True)
    t.start()
    return t


# ════════════════════════════════════════════════════════════════
# STEP 7 — OVERLAY DRAWING HELPERS
# ════════════════════════════════════════════════════════════════
def draw_overlay(frame, status_text, result_text="", is_processing=False):
    """
    Draw a clean HUD on the camera frame.
    - Top bar: controls hint
    - Bottom bar: status / result text
    - Red pulsing border when processing
    """
    h, w = frame.shape[:2]
    out  = frame.copy()

    # Processing border (red)
    if is_processing:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)

    # Top bar
    cv2.rectangle(out, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.putText(out, "SPACE: Capture & Speak  |  Q: Quit",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    # Status badge (top-right)
    badge_color = (0, 100, 255) if is_processing else (0, 160, 0)
    cv2.rectangle(out, (w - 180, 5), (w - 5, 35), badge_color, -1)
    cv2.putText(out, status_text,
                (w - 175, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Bottom bar — wrap long text
    if result_text:
        max_chars = w // 11
        lines     = []
        words     = result_text.split()
        line      = ""
        for word in words:
            if len(line) + len(word) + 1 <= max_chars:
                line += ("" if not line else " ") + word
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)

        bar_h = 30 * len(lines) + 10
        cv2.rectangle(out, (0, h - bar_h - 5), (w, h), (20, 20, 20), -1)
        for i, ln in enumerate(lines):
            cv2.putText(out, ln,
                        (10, h - bar_h + 20 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 0), 1)

    return out


# ════════════════════════════════════════════════════════════════
# STEP 8 — MAIN CAMERA LOOP
# ════════════════════════════════════════════════════════════════
def ask_ocr_mode():
    print("\n📋 What type of text will you show the camera?")
    print("   [1] Printed / Typed text  (books, documents, signs)")
    print("   [2] Handwritten text      (notebooks, cursive writing)")
    while True:
        choice = input("\n👉 Enter 1 or 2: ").strip()
        if choice in ("1", "2"):
            return choice
        print("   ⚠️  Please enter 1 or 2.")


def ask_tts_engine():
    print("\n🔊 Which TTS engine would you like?")
    print("   [1] Google TTS  (natural voice, needs internet)  ← recommended")
    print("   [2] Offline TTS (no internet needed)")
    while True:
        choice = input("\n👉 Enter 1 or 2: ").strip()
        if choice in ("1", "2"):
            return "google" if choice == "1" else "offline"
        print("   ⚠️  Please enter 1 or 2.")


def main():
    global TTS_ENGINE

    print("=" * 62)
    print("    📷 →  📝  →  🔊   Live Camera OCR TTS Pipeline")
    print("=" * 62)

    # ── User choices ─────────────────────────────────────────────
    ocr_mode   = ask_ocr_mode()
    TTS_ENGINE = ask_tts_engine()

    # ── Load models upfront (so there's no delay at capture time) ─
    reader = processor = model = device = None

    if ocr_mode == "1":
        print("\n⏳ Loading EasyOCR model (first run may take ~1 min)...")
        import easyocr
        reader = easyocr.Reader(OCR_LANGUAGES, gpu=False)
        print("✅ EasyOCR ready!")
    else:
        print(f"\n⏳ Loading TrOCR: {TROCR_MODEL}")
        print("   First run downloads ~400MB — please wait...")
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        processor = TrOCRProcessor.from_pretrained(TROCR_MODEL)
        model     = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL)
        device    = "cuda" if torch.cuda.is_available() else "cpu"
        model     = model.to(device)
        print(f"✅ TrOCR ready on {device.upper()}!")

    # ── Open camera ──────────────────────────────────────────────
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"\n❌ Cannot open camera (index {CAMERA_INDEX}).")
        print("   Try changing CAMERA_INDEX to 1 or 2 at the top of this file.")
        sys.exit(1)

    print("\n" + "─" * 62)
    print("📷 Camera is live!")
    print("   Press  SPACE  to capture and speak")
    print("   Press  Q      to quit")
    print("─" * 62 + "\n")

    # ── Shared state (read by main thread, written by worker) ─────
    state = {
        "processing": False,
        "last_text":  "Press SPACE to capture",
        "status":     "READY",
    }

    def process_frame(frame):
        """Worker function — runs OCR + TTS in a background thread."""
        state["processing"] = True
        state["status"]     = "PROCESSING"
        state["last_text"]  = "Detecting text..."

        print("\n📸 Frame captured!")
        try:
            if ocr_mode == "1":
                text = run_easyocr(frame, reader)
            else:
                text = run_trocr(frame, processor, model, device)

            if text:
                print(f"   🔊 Speaking: \"{text[:80]}{'...' if len(text) > 80 else ''}\"")
                state["last_text"] = text
                state["status"]    = "SPEAKING"
                speak(text)   # blocking inside thread — camera stays live
                state["status"]    = "DONE"
            else:
                print("   ⚠️  No text detected in this frame.")
                state["last_text"] = "No text detected — try again"
                state["status"]    = "READY"

        except Exception as ex:
            print(f"   ❌ Error: {ex}")
            state["last_text"] = f"Error: {str(ex)[:60]}"
            state["status"]    = "READY"

        finally:
            state["processing"] = False
            if state["status"] != "READY":
                time.sleep(1.5)          # keep result on screen briefly
                state["status"]    = "READY"
                state["last_text"] = "Press SPACE to capture"

    # ── Camera loop ───────────────────────────────────────────────
    worker = None
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Camera read failed — retrying...")
                time.sleep(0.1)
                continue

            # Draw HUD
            display_frame = draw_overlay(
                frame,
                status_text   = state["status"],
                result_text   = state["last_text"],
                is_processing = state["processing"],
            )
            cv2.imshow(WINDOW_NAME, display_frame)

            key = cv2.waitKey(1) & 0xFF

            # Q → quit
            if key == ord("q") or key == ord("Q"):
                print("\n👋 Quitting...")
                break

            # SPACE → capture (only if not already processing)
            if key == ord(" "):
                if state["processing"]:
                    print("⏳ Still processing previous frame — please wait.")
                else:
                    captured = frame.copy()
                    worker   = threading.Thread(
                        target=process_frame,
                        args=(captured,),
                        daemon=True
                    )
                    worker.start()

    except KeyboardInterrupt:
        print("\n\n👋 Interrupted with Ctrl+C — quitting...")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if worker and worker.is_alive():
            print("⏳ Waiting for current OCR/TTS to finish...")
            worker.join(timeout=10)
        print("✅ Done. Goodbye!")


if __name__ == "__main__":
    main()

# cv2.destroyAllWindows()

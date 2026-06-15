"""Tkinter desktop app — webcam + MediaPipe Hands + CNN inference.

Mirrors the legacy UI: live video panel, rendered-skeleton panel, current
letter, accumulated sentence, four word-suggestion buttons (when pyenchant
is installed), plus Speak (pyttsx3, when installed) and Clear buttons.

Sentence-building gestures (no extra UI buttons needed):
- Default is **legacy** behavior: show a letter, then make the "next" gesture
  (open palm + thumb left) to commit that letter into the sentence.
- "Backspace" gesture (closed fist + thumb above fingertips): deletes last char.

You can switch to the newer stability-based commit logic with:
    ASL_SENTENCE_MODE=stable python app.py

Run:
    python app.py
"""

from __future__ import annotations

import os
import sys
import time
import threading
import tkinter as tk
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ml.predictor import predict_letter  # noqa: E402
from ml.skeleton import render_skeleton  # noqa: E402

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_PATH = ROOT / "ml" / "weights" / "hand_landmarker.task"


def _ensure_hand_landmarker_model() -> Path:
    if not HAND_LANDMARKER_PATH.exists():
        HAND_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe HandLandmarker → {HAND_LANDMARKER_PATH}")
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH)
    return HAND_LANDMARKER_PATH

# Optional deps — app degrades gracefully if missing.
try:
    import pyttsx3  # type: ignore
    _HAS_TTS = True
except ImportError:
    _HAS_TTS = False

try:
    import enchant  # type: ignore
    _SPELL = enchant.Dict("en_US")
except (ImportError, Exception):
    _SPELL = None

BBOX_OFFSET = 29
VIDEO_W, VIDEO_H = 640, 480
COMMIT_FRAMES = 20  # frames a letter must stay stable to auto-commit (stable mode)
MIN_LETTER_CONFIDENCE = 0.55
LETTER_SMOOTH_FRAMES = 3
DEFAULT_SENTENCE_MODE = "stable"  # "legacy" (next/backspace) or "stable" (auto-commit)


class App:
    def __init__(self) -> None:
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_H)

        model_path = _ensure_hand_landmarker_model()
        self.hands = HandLandmarker.create_from_options(
            HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_tracking_confidence=0.5,
            )
        )
        self._t0 = time.monotonic()

        # TTS is optional; if driver init fails (e.g. Windows COM permissions),
        # continue running with TTS disabled.
        if _HAS_TTS:
            try:
                self.tts = pyttsx3.init()
            except Exception:
                self.tts = None
        else:
            self.tts = None
        if self.tts:
            self.tts.setProperty("rate", 130)
        self._speak_lock = threading.Lock()

        self.sentence = ""
        self.current_symbol = "—"

        self.sentence_mode = os.environ.get("ASL_SENTENCE_MODE", DEFAULT_SENTENCE_MODE).strip().lower()

        # Stable-mode state (auto-commit when a letter stays steady)
        self.candidate = ""
        self.candidate_count = 0
        self.last_committed = ""
        self._candidate_committed = False

        # Legacy-mode state (commit on "next" gesture; keep a short history)
        self._legacy_prev = ""
        self._legacy_count = -1
        self._legacy_ring: list[str] = [" "] * 10

        self.suggestions = ["", "", "", ""]
        self.last_pts: list[list[int]] | None = None
        self._smooth_letter = ""
        self._smooth_count = 0

        self._build_ui()
        self._tick()

    # ---------- UI ----------

    def _build_ui(self) -> None:
        self.root = tk.Tk()
        self.root.title("ASL Sign Language → Text")
        self.root.geometry("1280x760")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        tk.Label(
            self.root,
            text="ASL Sign Language → Text",
            font=("Courier", 26, "bold"),
        ).place(x=60, y=8)

        self.video_panel = tk.Label(self.root, bg="#111")
        self.video_panel.place(x=40, y=60, width=VIDEO_W, height=VIDEO_H)

        self.skeleton_panel = tk.Label(self.root, bg="#fff")
        self.skeleton_panel.place(x=720, y=60, width=400, height=400)

        tk.Label(self.root, text="Character:", font=("Courier", 20, "bold")).place(x=40, y=560)
        self.character_label = tk.Label(self.root, text="—", font=("Courier", 28))
        self.character_label.place(x=200, y=555)

        tk.Label(self.root, text="Sentence:", font=("Courier", 20, "bold")).place(x=40, y=610)
        self.sentence_label = tk.Label(
            self.root, text="", font=("Courier", 22), wraplength=1100, justify="left"
        )
        self.sentence_label.place(x=200, y=608)

        tk.Label(self.root, text="Suggestions:", font=("Courier", 18, "bold"), fg="#c33").place(x=40, y=680)
        self.suggestion_buttons: list[tk.Button] = []
        for i in range(4):
            btn = tk.Button(
                self.root,
                text="",
                font=("Courier", 14),
                width=14,
                command=lambda idx=i: self._apply_suggestion(idx),
            )
            btn.place(x=200 + i * 180, y=680)
            self.suggestion_buttons.append(btn)

        self.clear_btn = tk.Button(
            self.root, text="Clear", font=("Courier", 16),
            width=10, command=self._clear,
        )
        self.clear_btn.place(x=1080, y=560)

        self.speak_btn = tk.Button(
            self.root, text="Speak", font=("Courier", 16),
            width=10, command=self._speak,
            state="normal" if self.tts else "disabled",
        )
        self.speak_btn.place(x=1080, y=610)

        self.status_label = tk.Label(
            self.root, text="Loading model…", font=("Courier", 12), fg="#666"
        )
        self.status_label.place(x=40, y=735)

    # ---------- main loop ----------

    def _tick(self) -> None:
        ok, frame = self.cap.read()
        if not ok:
            self.status_label.config(text="Camera error.")
            self.root.after(30, self._tick)
            return

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.monotonic() - self._t0) * 1000)
        result = self.hands.detect_for_video(mp_image, timestamp_ms)
        skeleton_rgb = np.full((400, 400, 3), 255, dtype=np.uint8)
        letter = "—"
        confidence = 0.0

        if result.hand_landmarks:
            lms = result.hand_landmarks[0]
            pts_global = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
            xs = [p[0] for p in pts_global]
            ys = [p[1] for p in pts_global]
            x0 = max(0, min(xs) - BBOX_OFFSET)
            y0 = max(0, min(ys) - BBOX_OFFSET)
            x1 = min(w, max(xs) + BBOX_OFFSET)
            y1 = min(h, max(ys) + BBOX_OFFSET)
            bw, bh = x1 - x0, y1 - y0
            if bw > 10 and bh > 10:
                pts = [[p[0] - x0, p[1] - y0] for p in pts_global]
                self.last_pts = pts

                skeleton = render_skeleton(pts, bw, bh)
                skeleton_rgb = cv2.cvtColor(skeleton, cv2.COLOR_BGR2RGB)

                try:
                    pred = predict_letter(pts, bw, bh)
                    letter = pred["letter"]
                    confidence = pred["confidence"]
                except Exception as e:
                    self.status_label.config(text=f"Predict error: {e}")
                    letter = "—"

                cv2.rectangle(frame, (x0, y0), (x1, y1), (76, 194, 255), 2)


        # Filter noisy low-confidence predictions and require a short stable run
        # before exposing a letter to sentence logic.
        if isinstance(letter, str) and len(letter) == 1 and letter.isalpha() and confidence >= MIN_LETTER_CONFIDENCE:
            if letter == self._smooth_letter:
                self._smooth_count += 1
            else:
                self._smooth_letter = letter
                self._smooth_count = 1
            if self._smooth_count < LETTER_SMOOTH_FRAMES:
                letter = "—"
        else:
            self._smooth_letter = ""
            self._smooth_count = 0
            letter = "—"
        symbol = self._frame_symbol(letter)
        self._update_sentence(symbol)

        rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self._set_image(self.video_panel, rgb_display)
        self._set_image(self.skeleton_panel, skeleton_rgb)

        self.character_label.config(text=symbol)
        self.sentence_label.config(text=self.sentence.strip() or "—")
        self.status_label.config(
            text=f"Tracking — conf {confidence * 100:.1f}%"
            if letter != "—"
            else "No hand detected."
        )
        self._refresh_suggestions()

        self.root.after(15, self._tick)

    # ---------- sentence assembly ----------

    def _update_sentence(self, symbol: str) -> None:
        if self.sentence_mode == "stable":
            self._update_sentence_stable(symbol)
        else:
            self._update_sentence_legacy(symbol)

    def _update_sentence_legacy(self, symbol: str) -> None:
        # Port of legacy/final_pred.py sentence logic:
        # - Each frame yields a "symbol" (letter/next/Backspace/space).
        # - On a rising edge of "next", commit a previous symbol from the ring buffer.
        if symbol == "next" and self._legacy_prev != "next":
            n = len(self._legacy_ring)
            if self._legacy_count >= 0:
                prev2 = self._legacy_ring[(self._legacy_count - 2) % n]
                if prev2 != "next":
                    self._legacy_commit(prev2)
                else:
                    prev0 = self._legacy_ring[(self._legacy_count - 0) % n]
                    self._legacy_commit(prev0)

        if symbol == "  " and self._legacy_prev != "  ":
            # Double-space kept for parity with legacy code.
            if self.sentence and not self.sentence.endswith(" "):
                self.sentence += "  "

        self._legacy_prev = symbol
        self._legacy_count += 1
        self._legacy_ring[self._legacy_count % len(self._legacy_ring)] = symbol

    def _legacy_commit(self, sym: str) -> None:
        if sym == "Backspace":
            if self.sentence:
                self.sentence = self.sentence[:-1]
            return
        if len(sym) == 1 and sym.isalpha():
            self.sentence += sym

    def _update_sentence_stable(self, symbol: str) -> None:
        # Newer behavior: auto-commit a stable letter; gestures are immediate actions.
        if symbol == "—" or not symbol:
            self.candidate = ""
            self.candidate_count = 0
            self._candidate_committed = False
            return

        if symbol == "Backspace":
            if self.sentence:
                self.sentence = self.sentence[:-1]
            self.candidate = ""
            self.candidate_count = 0
            self._candidate_committed = False
            return
        if symbol == "next":
            self._finalize_current_word()
            if self.sentence and not self.sentence.endswith(" "):
                self.sentence += " "
            self.candidate = ""
            self.candidate_count = 0
            self._candidate_committed = False
            return

        if len(symbol) != 1 or not symbol.isalpha():
            return

        if symbol == self.candidate:
            self.candidate_count += 1
        else:
            self.candidate = symbol
            self.candidate_count = 1
            self._candidate_committed = False

        if self.candidate_count >= COMMIT_FRAMES and not self._candidate_committed:
            self.sentence += symbol
            self.last_committed = symbol
            self._candidate_committed = True

    def _frame_symbol(self, letter: str) -> str:
        # Lightweight geometric checks on raw landmarks, distinct from disambiguation.
        if not self.last_pts:
            return letter

        p = self.last_pts

        # Next: open palm + thumb tip left of index MCP.
        # Image coordinate system origin is top-left; y increases downward.
        all_extended = (
            p[6][1] > p[8][1]
            and p[10][1] > p[12][1]
            and p[14][1] > p[16][1]
            and p[18][1] > p[20][1]
        )
        thumb_left = p[4][0] < p[5][0]
        if thumb_left and all_extended:
            return "next"

        # Backspace: closed fist + thumb above fingertips.
        all_curled = (
            p[6][1] < p[8][1]
            and p[10][1] < p[12][1]
            and p[14][1] < p[16][1]
            and p[18][1] < p[20][1]
        )
        thumb_above_tips = all(p[4][1] < p[t][1] for t in (8, 12, 16, 20))
        if all_curled and thumb_above_tips:
            return "Backspace"

        return letter

    # ---------- suggestions ----------

    def _refresh_suggestions(self) -> None:
        words = self._compute_suggestions()
        for i in range(4):
            txt = words[i] if i < len(words) else ""
            self.suggestion_buttons[i].config(text=txt, state="normal" if txt else "disabled")
        self.suggestions = (words + ["", "", "", ""])[:4]

    def _compute_suggestions(self) -> list[str]:
        if _SPELL is None:
            return []
        stripped = self.sentence.rstrip()
        if not stripped:
            return []
        last = stripped.rsplit(" ", 1)[-1]
        if not last.isalpha():
            return []
        try:
            return _SPELL.suggest(last.lower())[:4]
        except Exception:
            return []

    def _finalize_current_word(self) -> None:
        """Optionally autocorrect the last token into a full word."""
        if _SPELL is None:
            return
        stripped = self.sentence.rstrip()
        if not stripped or " " in stripped and not stripped.rsplit(" ", 1)[-1]:
            return
        if " " in stripped:
            head, token = stripped.rsplit(" ", 1)
        else:
            head, token = "", stripped
        if not token.isalpha() or len(token) < 2:
            return
        token_l = token.lower()
        if _SPELL.check(token_l):
            return
        try:
            options = _SPELL.suggest(token_l)
        except Exception:
            return
        if not options:
            return
        best = options[0]
        if not best:
            return
        # Keep replacements conservative to avoid aggressive wrong corrections.
        if not best.lower().startswith(token_l[:2]):
            return
        if head:
            self.sentence = f"{head} {best.upper()}"
        else:
            self.sentence = best.upper()

    def _apply_suggestion(self, idx: int) -> None:
        word = self.suggestions[idx]
        if not word:
            return
        stripped = self.sentence.rstrip()
        if " " in stripped:
            head, _ = stripped.rsplit(" ", 1)
            self.sentence = head + " " + word.upper() + " "
        else:
            self.sentence = word.upper() + " "
        self.last_committed = ""

    # ---------- buttons ----------

    def _clear(self) -> None:
        self.sentence = ""
        self.candidate = ""
        self.candidate_count = 0
        self.last_committed = ""
        self._candidate_committed = False
        self._legacy_prev = ""
        self._legacy_count = -1
        self._legacy_ring = [" "] * 10

    def _speak(self) -> None:
        if not self.tts or not self.sentence.strip():
            return
        text = self.sentence.strip()
        threading.Thread(target=self._speak_async, args=(text,), daemon=True).start()

    def _speak_async(self, text: str) -> None:
        if not self.tts:
            return
        with self._speak_lock:
            try:
                # Clear any queued/stuck utterances before speaking new text.
                self.tts.stop()
                self.tts.say(text)
                self.tts.runAndWait()
            except Exception as e:
                self.root.after(0, lambda: self.status_label.config(text=f"TTS error: {e}"))

    # ---------- helpers ----------

    def _set_image(self, panel: tk.Label, rgb: np.ndarray) -> None:
        target_w = int(panel.winfo_width()) or rgb.shape[1]
        target_h = int(panel.winfo_height()) or rgb.shape[0]
        if target_w > 0 and target_h > 0 and (target_w, target_h) != rgb.shape[1::-1]:
            rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        panel.imgtk = img  # type: ignore[attr-defined]
        panel.config(image=img)

    def _on_close(self) -> None:
        self.cap.release()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    App().run()


if __name__ == "__main__":
    main()


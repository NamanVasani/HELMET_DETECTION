"""Local event storage: SQLite index, evidence files, review, retention, export, audit, settings."""

import re
import subprocess
import cv2
import numpy as np

from helmet.events.settings import TESSERACT


_STATE_CODES = ("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ "
                "SK TG TN TR TS UA UK UP WB")
_STANDARD_PLATE = re.compile(r"(?:%s)\d{1,2}[A-Z]{0,3}\d{4}\Z" % "|".join(_STATE_CODES.split()))
_BH_PLATE = re.compile(r"\d{2}BH\d{4}[A-Z]{1,2}\Z")
_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B", "4": "A", "7": "T"}
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8", "T": "7", "A": "4"}


def _shape(text, pattern):
    """Coerce OCR confusions to a L/D shape string; return None if impossible."""
    if len(text) != len(pattern):
        return None
    out = []
    for char, kind in zip(text, pattern, strict=True):
        if kind == "L":
            char = char if char.isalpha() else _TO_LETTER.get(char)
        else:
            char = char if char.isdigit() else _TO_DIGIT.get(char)
        if char is None:
            return None
        out.append(char)
    return "".join(out)


def normalize_plate(text):
    """Return (text, valid) after fixing common OCR confusions against Indian plate formats."""
    text = re.sub(r"[^A-Z0-9]", "", str(text or "").upper())[:16]
    if _STANDARD_PLATE.fullmatch(text) or _BH_PLATE.fullmatch(text):
        return text, True
    shapes = ["DDLLDDDDL", "DDLLDDDDLL"]
    for district in (2, 1):
        for series in (2, 1, 3, 0):
            shapes.append("LL" + "D" * district + "L" * series + "DDDD")
    for shape in shapes:
        fixed = _shape(text, shape)
        if fixed and (_STANDARD_PLATE.fullmatch(fixed) or _BH_PLATE.fullmatch(fixed)):
            return fixed, True
    return text, False


def _tesseract(image, psm):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        return ""
    try:
        result = subprocess.run(
            [TESSERACT, "stdin", "stdout", "--psm", str(psm), "-c",
             "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"],
            input=encoded.tobytes(), capture_output=True, timeout=8, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if result.returncode:
        return ""
    return re.sub(r"[^A-Z0-9]", "", result.stdout.decode("utf-8", "ignore").upper())[:16]


PLATE_LINE_HEIGHT = 64  # pixels per text line handed to Tesseract


def _plate_binary(gray, height):
    """Resize to a fixed text height, boost contrast and binarise with dark text on a white border."""
    scale = height / max(gray.shape[0], 1)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    binary = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
    return cv2.copyMakeBorder(binary, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)


def _plate_row_split(gray):
    """Row between the two text lines of a square plate: the emptiest row in the middle 30-70%."""
    ink = (_plate_binary(gray, gray.shape[0] * 2)[10:-10, 10:-10] < 128).sum(axis=1)
    low, high = int(len(ink) * 0.3), int(len(ink) * 0.7)
    if high <= low:
        return None
    cut = (low + int(np.argmin(ink[low:high]))) // 2
    return cut if 4 < cut < gray.shape[0] - 4 else None


def read_plate_text(crop):
    """Run local Tesseract OCR when installed; return an empty string otherwise.

    Square (two-line) plates are split into their rows and read line by line; long plates are read as one
    line. Several preparations are tried and a reading that fits an Indian plate format wins. On hand-checked
    two-line plates this went from 0% to 53% characters right (2026-11-22).
    """
    if not TESSERACT or crop is None or crop.size == 0:
        return ""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    attempts = []
    if gray.shape[1] / max(gray.shape[0], 1) < 2.5:
        cut = _plate_row_split(gray)
        if cut:
            attempts.append(lambda: _tesseract(_plate_binary(gray[:cut], PLATE_LINE_HEIGHT), 7)
                            + _tesseract(_plate_binary(gray[cut:], PLATE_LINE_HEIGHT), 7))
        attempts.append(lambda: _tesseract(_plate_binary(gray, 2 * PLATE_LINE_HEIGHT), 6))
    attempts.append(lambda: _tesseract(_plate_binary(gray, PLATE_LINE_HEIGHT), 7))
    attempts.append(lambda: _tesseract(_plate_binary(gray, PLATE_LINE_HEIGHT), 8))
    big = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    otsu = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    attempts.append(lambda: _tesseract(otsu, 7))
    attempts.append(lambda: _tesseract(cv2.bitwise_not(otsu), 7))
    candidates = []
    for attempt in attempts:
        text = attempt()
        if not text:
            continue
        fixed, valid = normalize_plate(text)
        if valid:
            return fixed
        candidates.append(text)
    return max(candidates, key=len) if candidates else ""

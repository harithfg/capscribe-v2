"""
Modul pembersih teks CapScribe (koreksi istilah, filter halusinasi, dan filler suara).
Membaca daftar dari filters.json agar mudah dikelola secara terpisah.
"""

import json
import re
from pathlib import Path

_FILTERS_PATH = Path(__file__).with_name("filters.json")

_DEFAULT_FILTERS = {
    "corrections": {},
    "hallucination_patterns": [],
    "fillers": [],
}


def _load_filters() -> dict:
    if not _FILTERS_PATH.exists():
        return _DEFAULT_FILTERS
    with _FILTERS_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "corrections": data.get("corrections", {}),
        "hallucination_patterns": data.get("hallucination_patterns", []),
        "fillers": data.get("fillers", []),
    }


_DATA = _load_filters()
_CORRECTIONS: dict[str, str] = _DATA["corrections"]
_HALLUCINATION_RES = [re.compile(p) for p in _DATA["hallucination_patterns"]]
_FILLER_RE = (
    re.compile(r"\b(?:" + "|".join(_DATA["fillers"]) + r")\b[,.]?", re.IGNORECASE)
    if _DATA["fillers"]
    else None
)


def clean_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""

    was_upper = text[0].isupper()

    for pat in _HALLUCINATION_RES:
        text = pat.sub("", text)

    if _FILLER_RE is not None:
        text = _FILLER_RE.sub("", text)

    for wrong, right in _CORRECTIONS.items():
        text = re.sub(re.escape(wrong), right, text, flags=re.IGNORECASE)

    # Rapikan tanda baca & spasi sisa penghapusan filler
    text = re.sub(r"^\s*[,.;:]+\s*", "", text)
    text = re.sub(r",{2,}", ",", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()

    if text and was_upper and text[0].islower():
        text = text[0].upper() + text[1:]

    return text
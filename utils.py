"""Audio chunking, Groq Whisper transcription, JSON helpers and report generators."""
from __future__ import annotations

import io
import json
import math
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import groq
from pydub import AudioSegment

import config

# ============================================================================
# Small helpers
# ============================================================================
LANG_CODES = {
    "ta": "Tamil", "en": "English", "hi": "Hindi", "te": "Telugu", "ml": "Malayalam",
    "kn": "Kannada", "ar": "Arabic", "fr": "French", "de": "German", "es": "Spanish",
    "ja": "Japanese", "zh": "Chinese", "ur": "Urdu", "bn": "Bengali", "mr": "Marathi",
    "ru": "Russian", "pt": "Portuguese", "ko": "Korean", "it": "Italian", "id": "Indonesian",
}


def language_name(value: str | None) -> str:
    v = (value or "unknown").strip().lower()
    return LANG_CODES.get(v, v.title())


def fmt_ts(sec: float) -> str:
    """MM:SS (minutes keep counting past 59 so long files stay unambiguous)."""
    m, s = divmod(int(max(sec, 0)), 60)
    return f"{m:02d}:{s:02d}"


def fmt_duration(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    clock = f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
    return f"{clock} ({sec / 60:.1f} min)"


def srt_ts(sec: float) -> str:
    ms = int(round(max(sec, 0) * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def safe_stem(file_name: str) -> str:
    stem = Path(file_name).stem
    stem = re.sub(r'[\\/:*?"<>|\s]+', "_", stem).strip("._")
    return stem or "recording"


def new_report_id() -> str:
    return f"TB-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"


def extract_json(text: str | None):
    """Pull the first valid JSON array/object out of an LLM answer (tolerates fences/prose)."""
    if not text:
        return None
    decoder = json.JSONDecoder()
    for i, match in enumerate(re.finditer(r"[\[{]", text)):
        if i > 25:
            break
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(obj, (list, dict)):
            return obj
    return None


# ============================================================================
# Audio: normalise + split into chunks (Groq limit is 25 MB per request)
# ============================================================================
@dataclass
class AudioChunk:
    path: Path
    offset: float    # seconds from the start of the original recording
    duration: float  # seconds


def prepare_chunks(src: Path, out_dir: str | Path, chunk_seconds: int) -> tuple[list[AudioChunk], float]:
    """Decode any supported file, convert to 16 kHz mono MP3 and cut into ordered chunks.

    16 kHz mono @ 48 kbps is ~3.6 MB per 10 minutes, so every chunk is far below the 25 MB limit
    and long recordings are stitched back by adding each chunk's offset to its timestamps.
    """
    audio = AudioSegment.from_file(str(src))  # raises CouldntDecodeError for corrupt files
    if len(audio) < 300:
        raise ValueError("Audio is empty or shorter than 0.3 seconds.")
    audio = audio.set_channels(1).set_frame_rate(16000)
    step = int(chunk_seconds * 1000)
    chunks: list[AudioChunk] = []
    for i, start in enumerate(range(0, len(audio), step)):
        piece = audio[start:start + step]
        if len(piece) < 300:  # tiny tail -> skip (it would only produce hallucinations)
            continue
        path = Path(out_dir) / f"chunk_{i:04d}.mp3"
        piece.export(str(path), format="mp3", bitrate="48k")
        if path.stat().st_size > config.GROQ_MAX_BYTES * 0.95:
            raise ValueError("A chunk is still larger than the Groq 25 MB limit; lower the chunk length.")
        chunks.append(AudioChunk(path=path, offset=start / 1000, duration=len(piece) / 1000))
    if not chunks:
        raise ValueError("No usable audio found.")
    return chunks, len(audio) / 1000


# ============================================================================
# Groq Whisper
# ============================================================================
def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        val = obj.get(key)
    else:
        val = getattr(obj, key, None)
        if val is None:
            val = (getattr(obj, "model_extra", None) or {}).get(key)
    return default if val is None else val


def segment_confidence(avg_logprob: float, no_speech: float, compression: float) -> float:
    conf = math.exp(min(avg_logprob, 0.0))
    if no_speech > config.NO_SPEECH_THRESHOLD:
        conf *= 0.5
    if compression > config.COMPRESSION_THRESHOLD:
        conf *= 0.6
    return round(max(0.0, min(conf, 1.0)), 3)


def rule_flags(seg: dict) -> list[str]:
    reasons = []
    if seg["confidence"] < config.LOW_CONF_THRESHOLD:
        reasons.append(f"low model confidence ({seg['confidence'] * 100:.0f}%)")
    if seg.get("no_speech", 0) > config.NO_SPEECH_THRESHOLD:
        reasons.append("probably silence/noise")
    if seg.get("compression", 0) > config.COMPRESSION_THRESHOLD:
        reasons.append("repetitive text (possible hallucination)")
    return reasons


def _retry_after(exc: Exception) -> float | None:
    try:
        value = exc.response.headers.get("retry-after")  # type: ignore[attr-defined]
        return float(value) if value else None
    except Exception:
        return None


def transcribe_chunk(client: groq.Groq, chunk: AudioChunk, model: str, language: str | None = None,
                     retries: int = 4) -> tuple[list[dict], str]:
    """Transcribe one chunk. Returns (segments with GLOBAL timestamps, detected language name)."""
    data = chunk.path.read_bytes()
    kwargs = dict(
        file=(chunk.path.name, data), model=model, response_format="verbose_json",
        timestamp_granularities=["segment"], temperature=0.0,
    )
    if language:
        kwargs["language"] = language

    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.audio.transcriptions.create(**kwargs)
            break
        except groq.RateLimitError as exc:
            last_exc = exc
            time.sleep(_retry_after(exc) or 5 * 2 ** attempt)
        except (groq.APIConnectionError, groq.InternalServerError) as exc:
            last_exc = exc
            time.sleep(2 * 2 ** attempt)
    else:
        raise RuntimeError(f"Groq transcription failed after {retries} attempts: {last_exc}")

    lang = language_name(_get(resp, "language", language or "unknown"))
    segments: list[dict] = []
    for s in _get(resp, "segments", []) or []:
        text = str(_get(s, "text", "")).strip()
        if not text:
            continue
        no_speech = float(_get(s, "no_speech_prob", 0.0) or 0.0)
        comp = float(_get(s, "compression_ratio", 1.0) or 1.0)
        seg = {
            "start": round(float(_get(s, "start", 0.0)) + chunk.offset, 2),
            "end": round(float(_get(s, "end", 0.0)) + chunk.offset, 2),
            "text": text,
            "confidence": segment_confidence(float(_get(s, "avg_logprob", -0.3) or -0.3), no_speech, comp),
            "no_speech": no_speech,
            "compression": comp,
        }
        segments.append(seg)

    if not segments:
        text = str(_get(resp, "text", "")).strip()
        if text:
            segments.append({"start": round(chunk.offset, 2), "end": round(chunk.offset + chunk.duration, 2),
                             "text": text, "confidence": 0.5, "no_speech": 0.0, "compression": 1.0})
    return segments, lang


# ============================================================================
# Report builders
# ============================================================================
def _meta_rows(r: dict) -> list[tuple[str, str]]:
    speakers = ", ".join(f"Speaker {n}" for n in r["speakers"]) or "n/a"
    return [
        ("Report ID", r["report_id"]),
        ("File Name", r["file_name"]),
        ("Audio Length", fmt_duration(r["duration_sec"])),
        ("Date", r["date"]),
        ("Detected Language", f"{r['language']} ({r['language_confidence']:.0f}% confidence)"),
        ("Transcript Confidence", f"{r['overall_confidence']:.0f}%"),
        ("Speaker Labels", speakers),
        ("Processing Time", f"{r['processing_seconds']:.1f} s"),
        ("Estimated Cost", f"${r['cost']['total']:.4f} (speech ${r['cost']['whisper']:.4f} + AI ${r['cost']['llm']:.4f})"),
    ]


def _processing_rows(r: dict) -> list[tuple[str, str]]:
    p = r["processing"]
    return [
        ("Speech model", p["whisper_model"]),
        ("Agent model", p["llm_model"]),
        ("Audio chunks", str(p["chunks"])),
        ("LLM tokens (in / out)", f"{p['tokens_in']:,} / {p['tokens_out']:,}"),
    ]


def _show_english(r: dict) -> bool:
    return r["language"].lower() != "english"


def build_txt(r: dict) -> bytes:
    L = ["TRANS BOT - TRANSCRIPT REPORT", "=" * 64]
    L += [f"{k:<24}: {v}" for k, v in _meta_rows(r)]
    L += ["", "KEY POINTS (Tanglish)", "-" * 64]
    L += [f"  * {p}" for p in r["key_points"]] or ["  (none)"]
    L += ["", "TIMESTAMPED TRANSCRIPT", "-" * 64]
    for s in r["segments"]:
        flag = "  [REVIEW NEEDED]" if s["review"] else ""
        L.append(f"[{fmt_ts(s['start'])} - {fmt_ts(s['end'])}] Speaker {s['speaker']}{flag}")
        L.append(f"  Original : {s['text']}")
        if s["tanglish"]:
            L.append(f"  Tanglish : {s['tanglish']}")
        if s["english"] and _show_english(r):
            L.append(f"  English  : {s['english']}")
        L.append("")
    L += ["QUALITY NOTES", "-" * 64] + [f"  - {n}" for n in r["quality_notes"]]
    L += ["", "PROCESSING DETAILS", "-" * 64] + [f"  {k:<22}: {v}" for k, v in _processing_rows(r)]
    return "\n".join(L).encode("utf-8")


def build_json(r: dict) -> bytes:
    return json.dumps(r, ensure_ascii=False, indent=2).encode("utf-8")


def build_srt(r: dict) -> bytes:
    out = []
    for i, s in enumerate(r["segments"], 1):
        lines = [f"[Speaker {s['speaker']}] {s['text']}"]
        if s["tanglish"]:
            lines.append(s["tanglish"])
        out.append(f"{i}\n{srt_ts(s['start'])} --> {srt_ts(max(s['end'], s['start'] + 0.5))}\n" + "\n".join(lines) + "\n")
    return "\n".join(out).encode("utf-8")


def build_docx(r: dict) -> bytes:
    from docx import Document
    from docx.shared import Pt, RGBColor

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    doc.add_heading("Trans Bot - Transcript Report", 0)
    table = doc.add_table(rows=0, cols=2)
    table.style = "Light Grid Accent 1"
    for k, v in _meta_rows(r):
        cells = table.add_row().cells
        cells[0].text, cells[1].text = k, v

    doc.add_heading("Key Points (Tanglish)", 1)
    for p in r["key_points"] or ["(none)"]:
        doc.add_paragraph(p, style="List Bullet")

    doc.add_heading("Timestamped Transcript", 1)
    for s in r["segments"]:
        head = doc.add_paragraph()
        run = head.add_run(f"[{fmt_ts(s['start'])} - {fmt_ts(s['end'])}]  Speaker {s['speaker']}")
        run.bold = True
        run.font.color.rgb = RGBColor(0x4B, 0x3B, 0xC8)
        if s["review"]:
            flag = head.add_run("   [REVIEW NEEDED]")
            flag.bold = True
            flag.font.color.rgb = RGBColor(0xD9, 0x2D, 0x4F)
        doc.add_paragraph(s["text"])
        if s["tanglish"]:
            p = doc.add_paragraph()
            p.add_run("Tanglish: ").bold = True
            p.add_run(s["tanglish"])
        if s["english"] and _show_english(r):
            p = doc.add_paragraph()
            p.add_run("English: ").bold = True
            p.add_run(s["english"])

    doc.add_heading("Quality Notes", 1)
    for n in r["quality_notes"]:
        doc.add_paragraph(n, style="List Bullet")
    doc.add_heading("Processing Details", 1)
    for k, v in _processing_rows(r):
        doc.add_paragraph(f"{k}: {v}")

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------- PDF (fpdf2)
_SCRIPT_FONTS = [  # (family, file) - fallbacks are used glyph-by-glyph
    ("NotoTamil", "NotoSansTamil-Regular.ttf"),
    ("NotoDeva", "NotoSansDevanagari-Regular.ttf"),
    ("NotoTelugu", "NotoSansTelugu-Regular.ttf"),
    ("NotoMalayalam", "NotoSansMalayalam-Regular.ttf"),
    ("NotoKannada", "NotoSansKannada-Regular.ttf"),
    ("NotoArabic", "NotoSansArabic-Regular.ttf"),
]


def _build_pdf(r: dict, unicode_mode: bool) -> bytes:
    from fpdf import FPDF, XPos, YPos

    nl = dict(new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    class ReportPDF(FPDF):
        fam = "Helvetica"

        def header(self):
            self.set_fill_color(124, 92, 255)
            self.rect(0, 0, 210, 3, "F")

        def footer(self):
            self.set_y(-12)
            self.set_font(self.fam, "", 8)
            self.set_text_color(130, 130, 150)
            self.cell(0, 8, f"Trans Bot  |  {r['report_id']}  |  Page {self.page_no()}/{{nb}}", align="C")

    pdf = ReportPDF(format="A4")
    pdf.alias_nb_pages()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(True, margin=16)

    if unicode_mode:
        base = config.FONT_DIR / "NotoSans-Regular.ttf"
        if not base.exists():
            raise FileNotFoundError("NotoSans-Regular.ttf missing")
        bold = config.FONT_DIR / "NotoSans-Bold.ttf"
        pdf.add_font("Noto", "", str(base))
        pdf.add_font("Noto", "B", str(bold if bold.exists() else base))
        fallbacks = []
        for fam, fname in _SCRIPT_FONTS:
            path = config.FONT_DIR / fname
            if path.exists():
                pdf.add_font(fam, "", str(path))
                pdf.add_font(fam, "B", str(path))
                fallbacks.append(fam)
        if fallbacks:
            pdf.set_fallback_fonts(fallbacks)
        try:
            pdf.set_text_shaping(True)  # correct Tamil/Indic conjuncts (needs uharfbuzz)
        except Exception:
            pass
        ReportPDF.fam = "Noto"
    fam = ReportPDF.fam

    def t(s: str) -> str:
        s = re.sub(r"[\x00-\x08\x0b-\x1f]", "", s or "")
        return s if unicode_mode else s.encode("latin-1", "replace").decode("latin-1")

    def has_non_latin(s: str) -> bool:
        return any(ord(c) > 255 for c in s)

    pdf.add_page()
    # Title block
    pdf.set_fill_color(14, 18, 44)
    pdf.rect(0, 3, 210, 30, "F")
    pdf.set_xy(15, 10)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font(fam, "B", 20)
    pdf.cell(0, 9, "Trans Bot", **nl)
    pdf.set_x(15)
    pdf.set_font(fam, "", 10)
    pdf.set_text_color(170, 190, 255)
    pdf.cell(0, 6, "Voice-to-Text & Tanglish Transcript Report", **nl)
    pdf.set_y(40)

    def section(title: str):
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_font(fam, "B", 12)
        pdf.set_text_color(76, 60, 200)
        pdf.cell(0, 8, t(title), **nl)
        pdf.set_draw_color(210, 205, 245)
        pdf.line(pdf.l_margin, pdf.get_y(), 195, pdf.get_y())
        pdf.ln(2)
        pdf.set_text_color(30, 30, 45)

    def kv(rows):
        for k, v in rows:
            pdf.set_x(pdf.l_margin)
            pdf.set_font(fam, "B", 9.5)
            pdf.set_text_color(90, 90, 120)
            pdf.cell(48, 6.2, t(k))
            pdf.set_font(fam, "", 9.5)
            pdf.set_text_color(25, 25, 40)
            pdf.multi_cell(0, 6.2, t(v), **nl)

    section("Report Summary")
    kv(_meta_rows(r))

    section("Key Points (Tanglish)")
    pdf.set_font(fam, "", 10)
    for p in r["key_points"] or ["(none)"]:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5.6, t(f"-  {p}"), **nl)

    section("Timestamped Transcript")
    skip_original = (not unicode_mode) and any(has_non_latin(s["text"]) for s in r["segments"])
    if skip_original:
        pdf.set_font(fam, "", 8.5)
        pdf.set_text_color(160, 90, 20)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, t("Note: original-script text is not embedded in this PDF (Unicode fonts not installed). "
                                "Run scripts/fetch_fonts.py, or use the TXT / DOCX / JSON report for the original text."), **nl)
        pdf.ln(1)
    for s in r["segments"]:
        pdf.set_x(pdf.l_margin)
        head = f"[{fmt_ts(s['start'])} - {fmt_ts(s['end'])}]  Speaker {s['speaker']}"
        pdf.set_font(fam, "B", 9)
        pdf.set_text_color(76, 60, 200)
        pdf.cell(pdf.get_string_width(t(head)) + 2, 5.2, t(head))
        if s["review"]:
            pdf.set_text_color(217, 45, 79)
            pdf.cell(0, 5.2, t("   [REVIEW NEEDED]"))
        pdf.ln(5.2)
        pdf.set_text_color(35, 35, 50)
        pdf.set_font(fam, "", 9.5)
        if not skip_original:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 5.2, t(s["text"]), **nl)
        if s["tanglish"]:
            pdf.set_x(pdf.l_margin)
            pdf.set_text_color(15, 120, 140)
            pdf.multi_cell(0, 5.2, t("Tanglish: " + s["tanglish"]), **nl)
        if s["english"] and _show_english(r):
            pdf.set_x(pdf.l_margin)
            pdf.set_text_color(90, 90, 110)
            pdf.multi_cell(0, 5.2, t("English: " + s["english"]), **nl)
        pdf.ln(1.8)

    section("Quality Notes")
    pdf.set_font(fam, "", 9.5)
    pdf.set_text_color(35, 35, 50)
    for n in r["quality_notes"]:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5.4, t(f"-  {n}"), **nl)

    section("Processing Details")
    kv(_processing_rows(r))
    return bytes(pdf.output())


def build_pdf(r: dict) -> bytes:
    try:
        return _build_pdf(r, unicode_mode=True)
    except Exception:
        return _build_pdf(r, unicode_mode=False)  # always produce a PDF, even without Unicode fonts


_BUILDERS = {
    "pdf": (build_pdf, "application/pdf"),
    "txt": (build_txt, "text/plain"),
    "docx": (build_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "json": (build_json, "application/json"),
    "srt": (build_srt, "application/x-subrip"),
}


def build_all(r: dict) -> tuple[dict[str, tuple[str, bytes, str]], list[str]]:
    """Build every format. One failing format never blocks the others."""
    stem = safe_stem(r["file_name"])
    files: dict[str, tuple[str, bytes, str]] = {}
    errors: list[str] = []
    for ext, (fn, mime) in _BUILDERS.items():
        try:
            files[ext] = (f"{stem}_transcript.{ext}", fn(r), mime)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{ext.upper()} report failed: {exc}")
    return files, errors
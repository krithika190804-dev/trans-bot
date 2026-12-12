"""Trans Bot - Streamlit app (dark glassmorphism). Run with:  uv run streamlit run app.py"""
from __future__ import annotations

import config  # noqa: F401  (must be first: loads .env + disables telemetry)

import glob
import html
import os
import shutil
import tempfile
import time
import traceback
from datetime import datetime

import streamlit as st
from groq import Groq

import branding
import chat as chat_mod
import content
import pipeline
import utils
from agents import make_llm

st.set_page_config(page_title="Trans Bot - Voice to Text & Tanglish", page_icon=branding.page_icon(),
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(branding.CSS, unsafe_allow_html=True)
st.markdown(branding.fx_html(), unsafe_allow_html=True)

# ----------------------------------------------------------------------------- state
DEFAULTS = {"reports": [], "files": {}, "errors": [], "chat": [], "uploader_key": 0,
            "last_run": None, "api_key_override": ""}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v.copy() if isinstance(v, (list, dict)) else v)


def api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip() or st.session_state.api_key_override.strip()


def purge_session() -> None:
    """Privacy: wipe every report, chat message, error and leftover temp folder."""
    for k in ("reports", "errors", "chat"):
        st.session_state[k] = []
    st.session_state.files = {}
    st.session_state.last_run = None
    st.session_state.uploader_key += 1
    for path in glob.glob(os.path.join(tempfile.gettempdir(), "transbot_*")):
        shutil.rmtree(path, ignore_errors=True)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f'<div style="display:flex;gap:14px;align-items:center;margin:6px 0 14px">{branding.logo_orb(54)}'
                '<div style="font-size:1.35rem;font-weight:800;color:#fff">Trans Bot</div></div>', unsafe_allow_html=True)

    if config.DEV_MODE:  # developer-only: key box
        st.caption("🛠️ Developer mode")
        if not os.getenv("GROQ_API_KEY"):
            st.session_state.api_key_override = st.text_input(
                "Groq API key", type="password", value=st.session_state.api_key_override,
                help="Kept only in this browser session. Better: put it in the .env file.")
            if not api_key():
                st.warning("Add your GROQ_API_KEY to continue.", icon="⚠️")
    elif not api_key():
        st.error("The service is not configured yet. Please contact the administrator.", icon="🔒")

    st.markdown("##### ⚙️ Settings")
    if config.DEV_MODE:  # the model name is never shown to the client
        whisper_model = st.selectbox("Speech model", list(config.WHISPER_MODELS),
                                     format_func=lambda m: config.WHISPER_MODELS[m]["label"])
    else:
        whisper_model = config.DEFAULT_WHISPER
    lang_choice = st.selectbox("Spoken language", list(config.LANGUAGE_HINTS),
                               help="Auto-detect is recommended. Choose a language only if detection is wrong.")
    with st.expander("Advanced options (optional)"):
        st.caption("Automatic by default: the number of speakers is detected for you, and long files are split "
                   "automatically. Change these only if a result looks wrong.")
        max_speakers = st.slider("Max speakers", 2, 6, 6,
                                 help="Upper limit only. The report uses as many speakers as it detects, up to this number.")
        chunk_minutes = st.slider("Chunk length (minutes)", 5, 20, config.DEFAULT_CHUNK_MINUTES,
                                  help="Long recordings are cut into parts of this length, processed, and joined back in order.")

    st.markdown("##### 🔒 Privacy")
    st.markdown('<div class="privacy">Audio is decoded in a temporary folder and <b>deleted immediately</b> '
                'after processing (even on errors). Telemetry is disabled. Only transcripts live in this '
                'browser session.</div>', unsafe_allow_html=True)
    st.write("")
    if st.button("🗑️ Purge Session Data", use_container_width=True):
        purge_session()
        st.rerun()

# ----------------------------------------------------------------------------- hero
st.markdown(branding.hero_html(), unsafe_allow_html=True)
tab_studio, tab_reports, tab_chat, tab_why, tab_help = st.tabs(
    ["🎙️ Studio", f"📄 Reports ({len(st.session_state.reports)})", "💬 Trans Bot Chat", "⭐ Why Choose Me", "ℹ️ Help"])


# ----------------------------------------------------------------------------- Studio
def kpis() -> None:
    reps = st.session_state.reports
    mins = sum(r["duration_sec"] for r in reps) / 60
    conf = sum(r["overall_confidence"] for r in reps) / len(reps) if reps else 0
    cost = sum(r["cost"]["total"] for r in reps)
    cols = st.columns(5)
    data = [("Recordings", str(len(reps)), "processed"), ("Audio", f"{mins:.1f} min", "total length"),
            ("Avg confidence", f"{conf:.0f}%" if reps else "-", "transcript"),
            ("Est. cost", f"${cost:.3f}", f"${cost / mins:.4f}/min" if mins else "per audio minute"),
            ("Errors", str(len(st.session_state.errors)), "files skipped")]
    for col, (l, v, s) in zip(cols, data):
        col.markdown(branding.kpi_html(l, v, s), unsafe_allow_html=True)


def run_batch(files) -> None:
    client = Groq(api_key=api_key())
    llm = make_llm(api_key())
    hint = config.LANGUAGE_HINTS[lang_choice]
    n, ok, started = len(files), 0, time.time()
    st.session_state.errors = []  # each new batch starts with a clean error log (old failures don't linger)
    bar = st.progress(0.0, text="Starting...")

    for i, f in enumerate(files):
        def cb(stage: str, frac: float, _i=i, _name=f.name) -> None:
            bar.progress(min((_i + frac) / n, 1.0), text=f"[{_i + 1}/{n}]  {_name}  -  {stage}")

        data = None
        try:
            data = f.getvalue()
            report, out_files = pipeline.process_file(
                f.name, data, groq_client=client, llm=llm, whisper_model=whisper_model, language_hint=hint,
                chunk_minutes=chunk_minutes, max_speakers=max_speakers, progress=cb)
            st.session_state.reports.append(report)
            st.session_state.files[report["report_id"]] = out_files
            ok += 1
        except Exception as exc:  # noqa: BLE001 - one bad file must never stop the batch
            st.session_state.errors.append({
                "file": f.name, "time": datetime.now().strftime("%H:%M:%S"),
                "kind": type(exc).__name__, "error": f"{type(exc).__name__}: {str(exc)[:400]}", "trace": traceback.format_exc()[-1500:]})
        finally:
            data = None  # drop the audio bytes from memory

    bar.progress(1.0, text="Batch finished")
    st.session_state.last_run = {"ok": ok, "failed": n - ok, "seconds": time.time() - started}
    st.session_state.uploader_key += 1  # clears the uploader -> uploaded audio is released from memory
    st.rerun()


with tab_studio:
    kpis()
    st.write("")
    lr = st.session_state.last_run
    if lr:
        (st.success if lr["failed"] == 0 else st.warning)(
            f"Batch complete in {lr['seconds']:.0f}s  -  {lr['ok']} succeeded, {lr['failed']} failed. "
            "Open the **Reports** tab. Uploaded audio has already been deleted.", icon="✅")

    uploads = st.file_uploader("Drop your recordings here", type=config.SUPPORTED_EXTENSIONS,
                               accept_multiple_files=True, key=f"uploader_{st.session_state.uploader_key}",
                               help="MP3, WAV, M4A, MP4, OGG, FLAC - single file or a whole batch.")
    if uploads:
        total_mb = sum(u.size for u in uploads) / 1_048_576
        st.caption(f"{len(uploads)} file(s) queued  -  {total_mb:.1f} MB total")
    go = st.button("🚀 Start Processing", type="primary", disabled=not uploads or not api_key())
    if go and uploads:
        run_batch(uploads)

    errs = st.session_state.errors
    if errs and config.DEV_MODE:  # developer-only technical log
        with st.expander(f"Error Log ({len(errs)})", expanded=True):
            for e in errs:
                st.error(f"**{e['file']}**  ({e['time']})  -  {e['error']}")
                with st.expander("Technical details"):
                    st.code(e["trace"])
    elif errs:  # client view: no "Error Log" box, just a short note, and only if a file really failed
        names = ", ".join(e["file"] for e in errs)
        st.warning(f"Could not process: {names}. Your other files were not affected.", icon="⚠️")

# ----------------------------------------------------------------------------- Reports
MODES = ["All", "Original", "Tanglish", "English"]


def seg_html(s: dict, mode: str, show_english: bool) -> str:
    color = config.SPEAKER_COLORS[(s["speaker"] - 1) % len(config.SPEAKER_COLORS)]
    flag = '<span class="flag">REVIEW NEEDED</span>' if s["review"] else ""
    body = []
    if mode in ("All", "Original"):
        body.append(f'<div class="t-o"><span class="t-lbl">Original</span>{html.escape(s["text"])}</div>')
    if mode in ("All", "Tanglish") and s["tanglish"]:
        body.append(f'<div class="t-t"><span class="t-lbl">Tanglish</span>{html.escape(s["tanglish"])}</div>')
    if (mode == "English" or (mode == "All" and show_english)) and s["english"]:
        body.append(f'<div class="t-e"><span class="t-lbl">English</span>{html.escape(s["english"])}</div>')
    return (f'<div class="seg {"review" if s["review"] else ""}" style="--sc:{color}">'
            f'<div class="seg-h">[{utils.fmt_ts(s["start"])} - {utils.fmt_ts(s["end"])}]'
            f'<span class="pill">Speaker {s["speaker"]}</span>{flag}</div>{"".join(body)}</div>')


def render_report(r: dict, idx: int) -> None:
    rid = r["report_id"]
    with st.container(border=True):
        left, right = st.columns([3, 1.2])
        left.markdown(
            f'<div class="rc-head"><div><div class="rc-title">🎧 {html.escape(r["file_name"])}</div>'
            f'<div class="rc-sub">{rid}  •  {r["date"]}</div></div>'
            f'<span class="lang">{html.escape(r["language"])}</span></div>', unsafe_allow_html=True)
        right.markdown(f'<div style="display:flex;gap:18px;justify-content:flex-end">'
                       f'{branding.ring_html(r["language_confidence"], "Language")}'
                       f'{branding.ring_html(r["overall_confidence"], "Transcript")}</div>', unsafe_allow_html=True)

        m = st.columns(5)
        m[0].metric("Audio length", utils.fmt_duration(r["duration_sec"]).split(" ")[0])
        m[1].metric("Speakers", len(r["speakers"]))
        m[2].metric("Needs review", sum(1 for s in r["segments"] if s["review"]))
        m[3].metric("Processing", f"{r['processing_seconds']:.0f}s")
        m[4].metric("Est. cost", f"${r['cost']['total']:.4f}")

        if r["key_points"]:
            st.markdown("**⭐ Important points (Tanglish)**")
            st.markdown("".join(f'<div class="kp">{html.escape(p)}</div>' for p in r["key_points"]), unsafe_allow_html=True)

        with st.expander("📝 Timestamped transcript", expanded=False):
            mode = st.radio("View", MODES, horizontal=True, key=f"mode_{rid}", label_visibility="collapsed")
            only_review = st.checkbox("Show only [REVIEW NEEDED] segments", key=f"rev_{rid}")
            show_en = r["language"].lower() != "english"
            segs = [s for s in r["segments"] if s["review"]] if only_review else r["segments"]
            with st.container(height=460):
                st.markdown("".join(seg_html(s, mode, show_en) for s in segs) or "_Nothing to show._",
                            unsafe_allow_html=True)

        with st.expander("🔍 Quality notes & processing details"):
            for n in r["quality_notes"]:
                st.markdown(f"- {n}")
            p = r["processing"]
            if config.DEV_MODE:  # model names are for the developer only
                st.caption(f"Speech model: {p['whisper_model']}  •  Agent model: {p['llm_model']}  •  "
                           f"Chunks: {p['chunks']}  •  Tokens in/out: {p['tokens_in']:,}/{p['tokens_out']:,}")
            else:
                st.caption(f"Audio parts processed: {p['chunks']}")

        st.markdown("**⬇️ Download reports**")
        labels = {"pdf": "📕 PDF", "txt": "📄 TXT", "docx": "📘 Word", "json": "🧩 JSON", "srt": "🎬 SRT"}
        cols = st.columns(5)
        for col, ext in zip(cols, labels):
            item = st.session_state.files.get(rid, {}).get(ext)
            if item:
                name, blob, mime = item
                col.download_button(labels[ext], blob, file_name=name, mime=mime, key=f"dl_{rid}_{ext}",
                                    use_container_width=True)
            else:
                col.button(f"{labels[ext]} unavailable", disabled=True, key=f"na_{rid}_{ext}", use_container_width=True)


with tab_reports:
    reps = st.session_state.reports
    if not reps:
        st.info("No reports yet. Upload recordings in the **Studio** tab and press *Start Processing*.", icon="🎙️")
    for i, rep in enumerate(reversed(reps)):
        render_report(rep, i)

# ----------------------------------------------------------------------------- Chat
SUGGESTIONS = [("⭐ Why choose you?", "Why should we choose you for this project? Tanglish-la sollunga."),
               ("📝 Summarise", "Ella recordings-um summary pannunga (short bullet points)."),
               ("⭐ Important points", "What are the most important points and decisions?"),
               ("✅ Action items", "Action items enna enna irukku? Yaar enna pannanum?"),
               ("⚠️ Unclear parts", "Which parts of the recordings are unclear or need review?")]

with tab_chat:
    st.markdown(branding.chat_head_html(), unsafe_allow_html=True)
    st.caption("Ask about your recordings in **Tanglish or English**. Answers use only your transcripts.")
    if not api_key():
        st.warning("Add your Groq API key in the sidebar." if config.DEV_MODE else "The chat service is not configured yet.", icon="🔑")
    else:
        if not st.session_state.reports:
            st.caption("No recordings yet. Ask about the project now, or upload audio in Studio to chat about it.")
        cols = st.columns(len(SUGGESTIONS))
        for col, (label, q) in zip(cols, SUGGESTIONS):
            if col.button(label, key=f"sug_{label}", use_container_width=True):
                st.session_state.pending_q = q

        if not st.session_state.chat:
            with st.chat_message("assistant", avatar=branding.bot_avatar()):
                st.markdown("Vanakkam! 👋 Naan **Trans Bot**. Intha project pathi, en pathi, or un recordings pathi enna venumnaalum kelunga - "
                            "Tanglish-la or English-la.")
        for msg in st.session_state.chat:
            with st.chat_message(msg["role"], avatar=branding.bot_avatar() if msg["role"] == "assistant" else branding.user_avatar()):
                st.markdown(msg["content"])

        question = st.chat_input("Ask in Tanglish or English...  e.g. 'Meeting la enna decide pannaanga?'")
        question = question or st.session_state.pop("pending_q", None)
        if question:
            with st.chat_message("user", avatar=branding.user_avatar()):
                st.markdown(question)
            with st.chat_message("assistant", avatar=branding.bot_avatar()):
                answer = st.write_stream(chat_mod.stream_answer(
                    Groq(api_key=api_key()), question, st.session_state.chat, st.session_state.reports))
            st.session_state.chat += [{"role": "user", "content": question},
                                      {"role": "assistant", "content": answer}]

# ----------------------------------------------------------------------------- Why me
with tab_why:
    st.markdown(content.why_html(), unsafe_allow_html=True)

# ----------------------------------------------------------------------------- Help
with tab_help:
    st.markdown("""
### How Trans Bot works
1. **Agent 1 - Transcription & Diarization Specialist**: A multilingual speech AI transcribes each recording (long files are
   split and stitched back in order) and the agent labels `Speaker 1`, `Speaker 2`...
2. **Agent 2 - Tanglish Translator & Insights Analyst**: converts any language into natural Tanglish + English
   and extracts the important points.
3. **Agent 3 - Quality & Compliance Auditor**: verifies the language, estimates confidence and marks unclear
   sections with **[REVIEW NEEDED]**.

### Good to know
- Speaker labels are **AI-inferred from the text**, not voice fingerprints. Verify them for legal use.
- Language confidence is an **estimate** (auditor verdict + speech-engine scores).
- Rare languages and heavy dialects can be less accurate; those parts are flagged for review.
- Costs shown are estimates and depend on current provider prices.
- PDF reports need Noto fonts to print non-Latin original text: `uv run python scripts/fetch_fonts.py`.
""")
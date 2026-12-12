"""End-to-end processing of ONE recording. The Streamlit app calls this once per file, inside try/except,
so a corrupted file can never stop the batch."""
from __future__ import annotations

import shutil
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Callable

from crewai import Crew, Process
from groq import Groq

import agents as ag
import config
import tasks as tk
import utils

ProgressCB = Callable[[str, float], None]


# ----------------------------------------------------------------------------- crew helpers
def _kickoff(crew: Crew, usage: dict):
    """Run a crew with retry/back-off for rate limits and transient errors."""
    last: Exception | None = None
    for attempt in range(config.LLM_RETRIES):
        try:
            out = crew.kickoff()
            metrics = getattr(crew, "usage_metrics", None)
            usage["prompt"] += int(getattr(metrics, "prompt_tokens", 0) or 0)
            usage["completion"] += int(getattr(metrics, "completion_tokens", 0) or 0)
            return out
        except Exception as exc:  # noqa: BLE001
            last = exc
            msg = str(exc).lower()
            transient = any(k in msg for k in ("rate", "429", "timeout", "overloaded", "503", "502", "temporarily"))
            if not transient or attempt == config.LLM_RETRIES - 1:
                break
            time.sleep(15 * (attempt + 1))
    raise last  # type: ignore[misc]


def _make_blocks(segments: list[dict], budget: int) -> list[list[dict]]:
    blocks, cur, size = [], [], 0
    for s in segments:
        n = len(s["text"]) + 40
        if cur and size + n > budget:
            blocks.append(cur)
            cur, size = [], 0
        cur.append(s)
        size += n
    if cur:
        blocks.append(cur)
    return blocks


def _to_int(v, default=None):
    try:
        return int(str(v).lower().replace("speaker", "").strip())
    except (TypeError, ValueError):
        return default


def _parse_diar(data, ids: set[int], max_speakers: int) -> dict[int, int]:
    out: dict[int, int] = {}
    if isinstance(data, dict):
        data = data.get("segments") or data.get("labels") or []
    if not isinstance(data, list):
        return out
    for item in data:
        if not isinstance(item, dict):
            continue
        sid, sp = _to_int(item.get("id")), _to_int(item.get("speaker"))
        if sid in ids and sp and sp >= 1:
            out[sid] = min(sp, max_speakers)
    return out


def _parse_tang(data, ids: set[int]) -> dict[int, tuple[str, str]]:
    out: dict[int, tuple[str, str]] = {}
    if isinstance(data, dict):
        data = data.get("segments") or data.get("items") or []
    if not isinstance(data, list):
        return out
    for item in data:
        if not isinstance(item, dict):
            continue
        sid = _to_int(item.get("id"))
        tg, en = str(item.get("tanglish", "")).strip(), str(item.get("english", "")).strip()
        if sid in ids and (tg or en):
            out[sid] = (tg, en)
    return out


def _process_block(agents, block, language, prior, max_speakers, usage):
    """Agent 1 (speaker labels) + Agent 2 (Tanglish/English) for one block; retries once for gaps."""
    ids = {s["id"] for s in block}
    diar: dict[int, int] = {}
    tang: dict[int, tuple[str, str]] = {}
    need_d = need_t = True
    for _ in range(2):
        crew_agents, crew_tasks, roles = [], [], []
        if need_d:
            crew_agents.append(agents["transcriber"])
            crew_tasks.append(tk.diarization_task(agents["transcriber"], block, prior, max_speakers))
            roles.append("d")
        if need_t:
            crew_agents.append(agents["tanglish"])
            crew_tasks.append(tk.tanglish_task(agents["tanglish"], block, language))
            roles.append("t")
        if not roles:
            break
        crew = Crew(agents=crew_agents, tasks=crew_tasks, process=Process.sequential, verbose=False)
        out = _kickoff(crew, usage)
        for role, task_out in zip(roles, out.tasks_output):
            data = utils.extract_json(task_out.raw)
            if role == "d":
                diar = {**diar, **_parse_diar(data, ids, max_speakers)}
                need_d = len(diar) < len(ids)
            else:
                tang = {**tang, **_parse_tang(data, ids)}
                need_t = len(tang) < len(ids)
    return diar, tang


def _key_points(agents, segments: list[dict], usage: dict) -> list[str]:
    text = " ".join((s["english"] or s["tanglish"] or s["text"]) for s in segments).strip()
    if not text:
        return []
    pieces, cur = [], ""
    for word in text.split():
        if len(cur) + len(word) > 7000:
            pieces.append(cur)
            cur = ""
        cur += word + " "
    if cur.strip():
        pieces.append(cur)

    def run(task):
        crew = Crew(agents=[agents["tanglish"]], tasks=[task], process=Process.sequential, verbose=False)
        data = utils.extract_json(_kickoff(crew, usage).tasks_output[0].raw)
        return [str(x).strip() for x in data if str(x).strip()] if isinstance(data, list) else []

    points: list[str] = []
    for piece in pieces:
        points += run(tk.key_points_task(agents["tanglish"], piece, 5 if len(pieces) > 1 else 8))
        time.sleep(config.BLOCK_PAUSE_SECONDS)
    if len(pieces) > 1 and points:
        points = run(tk.key_points_task(agents["tanglish"], "\n".join(points), 10, consolidate=True)) or points[:10]
    return points[:10]


# ----------------------------------------------------------------------------- main entry
def process_file(file_name: str, data: bytes, *, groq_client: Groq, llm, whisper_model: str,
                 language_hint: str | None, chunk_minutes: int, max_speakers: int,
                 progress: ProgressCB | None = None) -> tuple[dict, dict]:
    """Process one recording -> (report dict, {ext: (filename, bytes, mime)})."""
    t0 = time.time()
    p = progress or (lambda stage, frac: None)
    usage = {"prompt": 0, "completion": 0}
    notes: list[str] = []
    tmp = tempfile.mkdtemp(prefix="transbot_")  # PRIVACY: everything audio lives only in here

    try:
        ext = Path(file_name).suffix.lower().lstrip(".")
        if ext not in config.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported format '.{ext}'. Allowed: {', '.join(config.SUPPORTED_EXTENSIONS)}")
        if not data:
            raise ValueError("The file is empty.")

        # 1) decode + chunk ---------------------------------------------------------
        p("Decoding & splitting audio", 0.02)
        src = Path(tmp) / f"input.{ext}"
        src.write_bytes(data)
        chunks, duration = utils.prepare_chunks(src, tmp, chunk_minutes * 60)
        src.unlink(missing_ok=True)  # original deleted as soon as it is decoded

        # 2) Whisper transcription (Agent 1's speech tool) ----------------------------
        segments: list[dict] = []
        langs: Counter = Counter()
        billed_seconds = 0.0
        for i, ch in enumerate(chunks):
            p(f"Transcribing part {i + 1}/{len(chunks)}", 0.05 + 0.35 * i / len(chunks))
            segs, lang = utils.transcribe_chunk(groq_client, ch, whisper_model, language_hint)
            segments += segs
            langs[lang] += ch.duration
            billed_seconds += max(10.0, ch.duration)  # Groq bills a 10 s minimum per request
            ch.path.unlink(missing_ok=True)           # chunk deleted right after upload
        if not segments:
            raise ValueError("No speech detected in this recording.")
        for n, s in enumerate(segments):
            s.update(id=n, speaker=1, tanglish="", english="")

        main_lang = langs.most_common(1)[0][0]
        mixed = len(langs) > 1 and langs.most_common(2)[1][1] / sum(langs.values()) > 0.15
        if len(chunks) > 1:
            notes.append(f"Long recording split into {len(chunks)} parts and stitched back in order.")
        if mixed:
            notes.append("Different languages were detected in different parts: " +
                         ", ".join(f"{k} ({v / sum(langs.values()) * 100:.0f}%)" for k, v in langs.most_common()) + ".")

        # 3) Agents 1 + 2 per block --------------------------------------------------
        agents = ag.build_agents(llm)
        blocks = _make_blocks(segments, config.BLOCK_CHAR_BUDGET)
        prior = ""
        failed_blocks = 0
        for bi, block in enumerate(blocks):
            p(f"Agents: speakers + Tanglish ({bi + 1}/{len(blocks)})", 0.40 + 0.40 * bi / len(blocks))
            try:
                diar, tang = _process_block(agents, block, main_lang, prior, max_speakers, usage)
            except Exception as exc:  # noqa: BLE001 - degrade gracefully, keep the transcript
                failed_blocks += 1
                notes.append(f"AI enrichment failed for segments {block[0]['id']}-{block[-1]['id']}: {str(exc)[:160]}")
                continue
            for s in block:
                if s["id"] in diar:
                    s["speaker"] = diar[s["id"]]
                if s["id"] in tang:
                    s["tanglish"], s["english"] = tang[s["id"]]
            prior = "\n".join(f"Speaker {s['speaker']}: {s['text'][:90]}" for s in block[-4:])
            time.sleep(config.BLOCK_PAUSE_SECONDS)
        missing_tg = sum(1 for s in segments if not s["tanglish"])
        if missing_tg:
            notes.append(f"{missing_tg} of {len(segments)} segments have no Tanglish (AI step incomplete).")
        if len({s["speaker"] for s in segments}) == 1 and len(segments) > 6:
            notes.append("Speaker labels are AI-inferred from the text; only one speaker was inferred.")

        # 4) key points (Agent 2) ---------------------------------------------------------
        p("Extracting important points", 0.82)
        try:
            key_points = _key_points(agents, segments, usage)
        except Exception as exc:  # noqa: BLE001
            key_points = []
            notes.append(f"Key points could not be generated: {str(exc)[:160]}")

        # 5) audit (Agent 3) -----------------------------------------------------------
        p("Quality & compliance audit", 0.90)
        for s in segments:
            s["review_reasons"] = utils.rule_flags(s)
        weights = [max(s["end"] - s["start"], 0.1) for s in segments]
        mean_conf = sum(s["confidence"] * w for s, w in zip(segments, weights)) / sum(weights)
        candidates = [s for s in segments if s["review_reasons"]][:15]
        mid = len(segments) // 2
        stats = {
            "whisper_language": main_lang, "audio_minutes": round(duration / 60, 1),
            "segments": len(segments), "mean_segment_confidence_pct": round(mean_conf * 100, 1),
            "low_confidence_segments": sum(1 for s in segments if s["review_reasons"]),
            "text_samples": [" ".join(s["text"] for s in segments[:4])[:500],
                             " ".join(s["text"] for s in segments[mid:mid + 4])[:500]],
            "low_confidence_candidates": [{"id": s["id"], "text": s["text"][:140], "why": s["review_reasons"]}
                                           for s in candidates],
        }
        audit: dict = {}
        try:
            crew = Crew(agents=[agents["auditor"]], tasks=[tk.audit_task(agents["auditor"], stats)],
                        process=Process.sequential, verbose=False)
            parsed = utils.extract_json(_kickoff(crew, usage).tasks_output[0].raw)
            audit = parsed if isinstance(parsed, dict) else {}
        except Exception as exc:  # noqa: BLE001
            notes.append(f"AI auditor unavailable ({str(exc)[:120]}); metrics below come from Whisper scores only.")

        valid_ids = {s["id"] for s in segments}
        for sid in (audit.get("extra_review_ids") or [])[:15]:
            sid = _to_int(sid)
            if sid in valid_ids:
                segments[sid]["review_reasons"].append("flagged by auditor")
        for s in segments:
            s["review"] = bool(s["review_reasons"])

        try:
            llm_conf = max(0.0, min(float(audit.get("language_confidence", 0) or 0), 100.0))
        except (TypeError, ValueError):
            llm_conf = 0.0
        if llm_conf > 0:
            language_conf = 0.7 * llm_conf + 0.3 * mean_conf * 100
            if audit.get("agrees_with_whisper") is False:
                language_conf = min(language_conf, 60.0)
                notes.append(f"Auditor disagrees with Whisper's language: it suggests "
                             f"{audit.get('language_verified', 'a different language')}.")
        else:
            language_conf = mean_conf * 100 * 0.9
        if audit.get("mixed_language"):
            notes.append("Auditor reports mixed-language speech.")

        n_review = sum(1 for s in segments if s["review"])
        quality_notes = [str(x) for x in (audit.get("quality_notes") or [])][:6]
        if audit.get("overall_assessment"):
            quality_notes.append(f"Overall: {audit['overall_assessment']}")
        quality_notes.append(f"{n_review} of {len(segments)} segments marked [REVIEW NEEDED] "
                             f"({n_review / len(segments) * 100:.0f}%).")
        quality_notes += notes
        quality_notes.append("Speaker labels are inferred by an AI from the text (not acoustic voice matching); "
                             "verify them for legal or compliance use.")
        quality_notes.append("Language-confidence is an estimate (Whisper does not expose a language probability): "
                             "70% auditor verdict + 30% mean speech confidence.")

        # 6) cost + report ----------------------------------------------------------------
        rate = config.WHISPER_MODELS.get(whisper_model, {}).get("usd_per_hour", 0.04)
        whisper_cost = billed_seconds / 3600 * rate
        llm_cost = (usage["prompt"] * config.LLM_USD_PER_M_INPUT + usage["completion"] * config.LLM_USD_PER_M_OUTPUT) / 1e6
        report = {
            "report_id": utils.new_report_id(),
            "file_name": file_name,
            "date": datetime.now().strftime("%d %b %Y, %H:%M"),
            "duration_sec": round(duration, 1),
            "language": main_lang,
            "language_confidence": round(language_conf, 1),
            "overall_confidence": round(mean_conf * 100, 1),
            "speakers": sorted({s["speaker"] for s in segments}),
            "key_points": key_points,
            "segments": [{k: s[k] for k in ("id", "start", "end", "speaker", "text", "tanglish", "english",
                                            "confidence", "review", "review_reasons")} for s in segments],
            "quality_notes": quality_notes,
            "cost": {"whisper": round(whisper_cost, 5), "llm": round(llm_cost, 5),
                     "total": round(whisper_cost + llm_cost, 5), "currency": "USD"},
            "processing": {"whisper_model": whisper_model, "llm_model": config.LLM_MODEL, "chunks": len(chunks),
                           "tokens_in": usage["prompt"], "tokens_out": usage["completion"],
                           "ai_blocks_failed": failed_blocks},
        }
        report["processing_seconds"] = round(time.time() - t0, 1)
        p("Building PDF / TXT / DOCX / JSON / SRT", 0.96)
        files, build_errors = utils.build_all(report)
        if build_errors:
            report["quality_notes"] += build_errors
        p("Done", 1.0)
        return report, files

    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # PRIVACY: temp audio is always deleted
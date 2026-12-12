"""Trans Bot Chat: answer questions about the processed recordings (Tanglish or English)."""
from __future__ import annotations

import re
from typing import Iterator

from groq import Groq

import config
import content
import utils

SYSTEM_PROMPT = """You are Trans Bot, a friendly assistant that answers questions about the user's audio \
recordings (TRANSCRIPT DATA) and about the developer and this project (ABOUT section), \
using ONLY the data provided.

Rules:
- Reply in the same style the user writes in: Tanglish (Tamil in English letters) -> reply in Tanglish; \
English -> English; Tamil script -> Tamil. Keep it natural and concise.
- Base every answer on the excerpts. When you state a fact, cite it like (file name, [MM:SS]).
- If the excerpts do not contain the answer, say so clearly. Never invent speakers, numbers or quotes.
- Segments marked [REVIEW NEEDED] are low-confidence: mention the uncertainty if you rely on them.
- For summaries, use short bullet points.
- For questions like "why choose you?", answer warmly and persuasively but ONLY with facts from the ABOUT section. \
Never invent experience, clients, years or numbers.
- If asked about recordings but none are processed yet, tell the user to upload them in the Studio tab."""


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[^\s.,;:!?()\[\]\"'|/\\-]+", text.lower()) if len(t) > 1}


def about_text() -> str:
    p = content.profile()
    lines = [f"Developer: {p['name']} - {p['role']} (contact: {p['email']}, {p['link']})", "Why choose this developer:"]
    lines += [f"- {t}: {d}" for _, t, d in content.REASONS]
    lines.append("How Trans Bot works: " + " -> ".join(f"{t} ({d})" for _, t, d in content.FLOW))
    lines += [f"- Feature/project {t}: {d}" for t, d in content.SHOWCASE + content.OTHER_PROJECTS]
    return "\n".join(lines)


def build_context(reports: list[dict], question: str, max_chars: int = config.CHAT_CONTEXT_CHARS) -> str:
    if not reports:
        return "(No recordings have been processed yet.)"
    headers, lines = [], []
    for r in reports:
        kp = "; ".join(r["key_points"][:6]) or "n/a"
        headers.append(f"### FILE: {r['file_name']} | language: {r['language']} | length: "
                       f"{utils.fmt_duration(r['duration_sec'])}\nKey points: {kp}")
        for s in r["segments"]:
            flag = " [REVIEW NEEDED]" if s["review"] else ""
            line = (f"({r['file_name']}, [{utils.fmt_ts(s['start'])}], Speaker {s['speaker']}{flag}) "
                    f"{s['text']} || {s['tanglish']} || {s['english']}")
            lines.append(line)

    head = "\n".join(headers)
    budget = max_chars - len(head)
    if sum(len(x) + 1 for x in lines) <= budget:
        return head + "\n\n" + "\n".join(lines)

    q = _tokens(question)
    scored = sorted(range(len(lines)), key=lambda i: -len(q & _tokens(lines[i])))
    chosen, used = [], 0
    for i in scored:
        if used + len(lines[i]) + 1 > budget:
            continue
        chosen.append(i)
        used += len(lines[i]) + 1
    chosen.sort()
    return head + "\n\n(Most relevant excerpts only)\n" + "\n".join(lines[i] for i in chosen)


def stream_answer(client: Groq, question: str, history: list[dict], reports: list[dict]) -> Iterator[str]:
    context = build_context(reports, question)
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\nABOUT:\n" + about_text() + "\n\nTRANSCRIPT DATA:\n" + context}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    messages.append({"role": "user", "content": question})
    try:
        extra = {"reasoning_effort": "low"} if "gpt-oss" in config.CHAT_MODEL else {}
        stream = client.chat.completions.create(
            model=config.CHAT_MODEL, messages=messages, temperature=0.3, max_tokens=2000, stream=True, **extra)
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as exc:  # noqa: BLE001
        if config.DEV_MODE:
            yield f"\n\n⚠️ Chat error: {str(exc)[:200]}"
        else:  # never show vendor/model details to the client
            yield "Sorry, the assistant is temporarily unavailable. Please try again in a moment."
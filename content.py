"""Editable client-facing copy for the "Why Choose Me" tab. Change PROFILE first, then the text."""
from __future__ import annotations

import re

PROFILE = {
    "name": "Krithika",                      # <- EDIT
    "role": "AI Agent",  # <- EDIT
    "email": "krithika190804@gmail.com",               # <- EDIT
    
}

STATS = [("5", "report formats per recording"), ("3", "specialised AI agents"),
         ("~99", "spoken languages in"), ("0", "batch crashes by design")]

REASONS = [
    ("\U0001f3af", "Built exactly around your brief", "Every Must-have in your PRD is delivered and traceable: batch upload, auto language detection, timestamps, one report per recording."),
    ("\U0001f6e1\ufe0f", "Reliable under pressure", "One corrupted file never stops the batch. Errors are logged, retried and shown clearly, so your team always gets results."),
    ("\U0001f512", "Privacy first", "Audio lives in a temporary folder and is deleted right after processing, even on errors. Telemetry is off. One click purges the session."),
    ("\U0001f9e0", "Honest, measurable AI", "Confidence scores, [REVIEW NEEDED] flags, and a WER/CER script against your 15% target. Limits are stated up-front, never hidden."),
    ("\U0001f5e3\ufe0f", "Tanglish-native output", "Any spoken language becomes natural, readable Tanglish plus English, and the chatbot answers in the style you write."),
    ("\u2728", "Premium experience", "The interface you are looking at is the proof: animated, responsive and calm to use, with a clear handover guide."),
]

FLOW = [("\U0001f4e4", "Upload", "single or batch"), ("\U0001f399\ufe0f", "Speech AI", "speech to text"),
        ("\U0001f916", "3 Agents", "speakers \u00b7 Tanglish \u00b7 audit"), ("\U0001f4c4", "Reports", "PDF \u00b7 Word \u00b7 TXT \u00b7 JSON \u00b7 SRT")]

SHOWCASE = [
    ("Batch Studio", "Drop many recordings, watch live progress, never lose the batch to one bad file."),
    ("Tanglish Engine", "Natural Tamil-in-English-letters with key points, from any source language."),
    ("Quality Auditor", "Language confidence, low-confidence flags and plain-English quality notes."),
    ("Trans Bot Chat", "Ask questions about your calls in Tanglish or English and get cited answers."),
]
OTHER_PROJECTS: list[tuple[str, str]] = []  # add ("Project name", "one-line result") to show more work


def _flat(s: str) -> str:
    return re.sub(r"\n\s*", "", s)


def profile() -> dict:
    """PROFILE with safe defaults, so a missing/renamed key can never crash the app."""
    return {"name": "Your Name", "role": "", "email": "", "link": "", **PROFILE}


def why_html() -> str:
    p = profile()
    stats = "".join(f'<div class="stat"><b>{n}</b><span>{t}</span></div>' for n, t in STATS)
    cards = "".join(
        f'<div class="wcard" style="--i:{i}"><div class="wico">{ic}</div><h4>{t}</h4><p>{d}</p></div>'
        for i, (ic, t, d) in enumerate(REASONS))
    flow = '<i class="arrow">\u279c</i>'.join(
        f'<div class="step" style="--i:{i}"><div class="wico">{ic}</div><b>{t}</b><span>{d}</span></div>'
        for i, (ic, t, d) in enumerate(FLOW))
    shows = "".join(f'<div class="wcard" style="--i:{i}"><h4>{t}</h4><p>{d}</p></div>'
                    for i, (t, d) in enumerate(SHOWCASE + OTHER_PROJECTS))
    return _flat(f"""
<div class="sec"><div class="eyebrow">WHY CHOOSE ME</div>
<h2>Your recordings, turned into <span>decisions</span>.</h2>
<p class="lead">I don't just deliver a tool. I deliver something your team can trust on day one:
reliable, private, measurable and genuinely pleasant to use.</p></div>
<div class="stats">{stats}</div>
<div class="grid">{cards}</div>
<div class="sec"><div class="eyebrow">PROJECT SHOWCASE</div><h2>From audio to <span>audit-ready</span> in four moves.</h2></div>
<div class="flow">{flow}</div>
<div class="grid">{shows}</div>
<div class="cta"><div><h3>Ready to put this to work?</h3>
<p>{p['name']} \u00b7 {p['role']}<br>{p['email']} \u00b7 {p['link']}</p></div>
<div class="cta-btn">Let's build it together \u2192</div></div>""")
"""CrewAI task definitions. Every task demands strict JSON so results can be parsed safely."""
from __future__ import annotations

import json

from crewai import Agent, Task

import utils


def _task(agent: Agent, description: str, expected: str) -> Task:
    # context=[] -> tasks are independent (saves tokens, avoids cross-contamination)
    return Task(description=description, expected_output=expected, agent=agent, context=[])


def diarization_task(agent: Agent, block: list[dict], prior_context: str, max_speakers: int) -> Task:
    payload = json.dumps(
        [{"id": s["id"], "t": utils.fmt_ts(s["start"]), "text": s["text"]} for s in block],
        ensure_ascii=False,
    )
    description = f"""Assign a speaker number to every segment below.

RULES
- Do NOT change, translate or correct the text. You only output speaker numbers.
- Speakers are numbered 1, 2, 3... in order of FIRST appearance across the whole recording.
- Use at most {max_speakers} different speakers. If it sounds like one person talking, use 1 everywhere.
- Use conversational cues: question/answer, greetings, "thank you", topic hand-offs, change of register.
- Keep numbering consistent with the PREVIOUS CONTEXT.
- Return EVERY id exactly once.
- Output ONLY a JSON array, no prose, no markdown fences:
  [{{"id": 0, "speaker": 1}}, {{"id": 1, "speaker": 2}}]

PREVIOUS CONTEXT (already labelled, may be empty):
{prior_context or "(none - this is the first block)"}

SEGMENTS (JSON):
{payload}
"""
    return _task(agent, description, 'A JSON array of {"id": int, "speaker": int} for every segment id.')


def tanglish_task(agent: Agent, block: list[dict], language: str) -> Task:
    payload = json.dumps([{"id": s["id"], "text": s["text"]} for s in block], ensure_ascii=False)
    description = f"""Source language (auto-detected): {language}

For every segment produce two fields:
1. "tanglish": natural conversational Tanglish = Tamil written in ENGLISH LETTERS (never Tamil script),
   mixing common English words the way Chennai professionals type on WhatsApp.
   Example: "Naalaikku meeting irukku, agenda ippove send pannunga."
   - If the source is Tamil: transliterate and naturalise it.
   - If the source is English or any other language: translate the MEANING into Tanglish.
   - Keep names, numbers, dates, product and technical terms unchanged.
   - Never add or drop facts. If the text is unclear, keep it short and put [unclear] in place.
2. "english": a faithful, fluent English translation (if already English, lightly clean it).

Return EVERY id exactly once. Output ONLY a JSON array, no prose, no markdown fences:
[{{"id": 0, "tanglish": "...", "english": "..."}}]

SEGMENTS (JSON):
{payload}
"""
    return _task(agent, description, 'A JSON array of {"id": int, "tanglish": str, "english": str}.')


def key_points_task(agent: Agent, text: str, max_points: int, consolidate: bool = False) -> Task:
    head = (
        "Below are draft key points from several parts of one recording. Merge duplicates and keep the "
        f"{max_points} most important."
        if consolidate
        else f"Read this English transcript text and extract the {max_points} most important points "
        "(decisions, numbers, deadlines, action items, complaints, requests)."
    )
    description = f"""{head}

Write each point in natural Tanglish (Tamil in English letters, common English words kept as-is).
Each point: one clear sentence, max 25 words. Keep names, numbers and dates exact.
Output ONLY a JSON array of strings, no prose, no markdown fences:
["point 1", "point 2"]

TEXT:
{text}
"""
    return _task(agent, description, "A JSON array of Tanglish strings.")


def audit_task(agent: Agent, stats: dict) -> Task:
    payload = json.dumps(stats, ensure_ascii=False, indent=1)
    description = f"""You are auditing the output of a speech-to-text pipeline. Use ONLY the data below.

DATA:
{payload}

Do the following:
1. Look at "text_samples" and decide which language is really spoken. Compare with "whisper_language".
2. Give "language_confidence" (0-100). Be conservative; short or noisy samples must score lower.
3. Say whether it is a mixed-language recording ("mixed_language": true/false).
4. From "low_confidence_candidates" choose ids that truly look unclear, garbled, repeated or hallucinated
   and list them in "extra_review_ids" (you may also add ids not in the list ONLY if the sample text proves a problem).
5. Write 3-6 short, concrete "quality_notes" (English). Mention audio problems, mixed languages,
   dialect risk, repeated phrases, and how much human review is advisable. Do not invent facts.

Output ONLY one JSON object, no prose, no markdown fences:
{{"language_verified": "Tamil", "agrees_with_whisper": true, "language_confidence": 92,
  "mixed_language": false, "extra_review_ids": [3, 9], "quality_notes": ["..."],
  "overall_assessment": "one sentence"}}
"""
    return _task(agent, description, "A single JSON object with the audit result.")
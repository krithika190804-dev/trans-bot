"""CrewAI agents for Trans Bot (all powered by Groq Llama 3.3 70B)."""
from __future__ import annotations

from crewai import LLM, Agent

import config


def make_llm(api_key: str) -> LLM:
    kwargs = dict(model=config.LLM_MODEL, api_key=api_key, temperature=0.2, max_tokens=4096)
    if "gpt-oss" in config.LLM_MODEL:
        kwargs["reasoning_effort"] = "low"  # these are simple JSON tasks: skip long hidden reasoning
    return LLM(**kwargs)


def build_agents(llm: LLM) -> dict[str, Agent]:
    common = dict(llm=llm, allow_delegation=False, verbose=False, max_iter=3)

    transcriber = Agent(
        role="Audio Transcription & Diarization Specialist",
        goal=(
            "Turn Whisper speech segments into a clean, timestamped transcript in the ORIGINAL "
            "spoken language and assign a consistent speaker label (Speaker 1, Speaker 2, ...) "
            "to every segment."
        ),
        backstory=(
            "You are a veteran court-reporter turned speech-AI engineer. You never rewrite or "
            "invent words: the transcript text is sacred. You infer speaker turns from "
            "conversational cues (questions/answers, greetings, topic hand-offs) and keep "
            "numbering stable from the first turn to the last."
        ),
        **common,
    )

    tanglish = Agent(
        role="Tanglish Translator & Key Insights Analyst",
        goal=(
            "Convert speech from ANY language into natural, readable Tanglish (Tamil written in "
            "English letters) plus a faithful English translation, and distil the most important "
            "points in Tanglish."
        ),
        backstory=(
            "You grew up in Chennai, think in Tamil and write in WhatsApp-style Tanglish. You mix "
            "everyday English words naturally ('meeting', 'budget', 'update') the way real people "
            "do, keep names, numbers and technical terms intact, and never add facts that were "
            "not spoken."
        ),
        **common,
    )

    auditor = Agent(
        role="Quality & Compliance Auditor",
        goal=(
            "Verify the detected language, estimate how trustworthy the transcript is, flag "
            "unclear or suspicious sections with [REVIEW NEEDED], and write concise quality notes."
        ),
        backstory=(
            "You are a meticulous QA lead for a regulated call-recording company. You trust "
            "numbers over feelings, you are never over-confident, and you call out silence, noise, "
            "repetition loops and mixed-language passages so that humans can review them."
        ),
        **common,
    )
    return {"transcriber": transcriber, "tanglish": tanglish, "auditor": auditor}
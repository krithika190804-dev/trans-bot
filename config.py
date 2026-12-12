"""Central configuration for Trans Bot."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Privacy: no telemetry from CrewAI / OpenTelemetry (set before crewai is imported).
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

BASE_DIR = Path(__file__).parent
FONT_DIR = BASE_DIR / "assets" / "fonts"

# Developer mode shows API-key status, model settings and technical error details. Leave OFF for the client.
DEV_MODE = os.getenv("DEV_MODE", "false").strip().lower() in ("1", "true", "yes")

# Logo in the header, sidebar and chat header. Off by default; set SHOW_LOGO=true in .env to bring it back.
SHOW_LOGO = os.getenv("SHOW_LOGO", "false").strip().lower() in ("1", "true", "yes")

APP_NAME = "Trans Bot"
SUPPORTED_EXTENSIONS = ["mp3", "wav", "m4a", "mp4", "ogg", "flac"]

# --- Models --------------------------------------------------------------
WHISPER_MODELS = {
    "whisper-large-v3-turbo": {"label": "Whisper Large v3 Turbo  (fastest)", "usd_per_hour": 0.04},
    "whisper-large-v3": {"label": "Whisper Large v3  (most accurate)", "usd_per_hour": 0.111},
}
DEFAULT_WHISPER = "whisper-large-v3-turbo"
# llama-3.3-70b-versatile was RETIRED by Groq on 16 Aug 2026. Replacement: openai/gpt-oss-120b
# (alternative: qwen/qwen3.6-27b). Override without touching code:  GROQ_LLM_MODEL=... in .env
LLM_NAME = os.getenv("GROQ_LLM_MODEL", "openai/gpt-oss-120b").strip()
LLM_MODEL = f"groq/{LLM_NAME}"   # used by CrewAI (LiteLLM naming)
CHAT_MODEL = LLM_NAME            # used by the chat tab (Groq SDK naming)

# --- Pricing (USD). VERIFY on https://groq.com/pricing before quoting to the client.
# gpt-oss-120b list price was about $0.15 in / $0.60 out per million tokens - confirm, or override in .env
LLM_USD_PER_M_INPUT = float(os.getenv("LLM_USD_PER_M_INPUT", "0.15"))
LLM_USD_PER_M_OUTPUT = float(os.getenv("LLM_USD_PER_M_OUTPUT", "0.60"))

# --- Audio / Groq limits ---------------------------------------------------
GROQ_MAX_BYTES = 25 * 1024 * 1024     # free-tier upload limit per request
DEFAULT_CHUNK_MINUTES = 20            # a 20-minute chunk is ~7 MB as 48 kbps mono MP3 (limit is 25 MB)

# --- Quality thresholds ------------------------------------------------------
LOW_CONF_THRESHOLD = 0.55     # segment confidence below this -> [REVIEW NEEDED]
NO_SPEECH_THRESHOLD = 0.60    # Whisper no_speech_prob above this -> suspicious
COMPRESSION_THRESHOLD = 2.4   # Whisper compression ratio above this -> repetition/hallucination

# --- LLM batching (keeps requests inside Groq free-tier token limits) -----------
# Defaults are tuned for Groq's FREE tier (about 8,000 tokens/min for the AI model): smaller blocks,
# a pause between blocks, more retries. On a paid plan you can speed up via .env, e.g.
#   BLOCK_CHAR_BUDGET=3000  BLOCK_PAUSE_SECONDS=1.5
BLOCK_CHAR_BUDGET = int(os.getenv("BLOCK_CHAR_BUDGET", "2000"))
BLOCK_PAUSE_SECONDS = float(os.getenv("BLOCK_PAUSE_SECONDS", "15"))
LLM_RETRIES = int(os.getenv("LLM_RETRIES", "5"))

# --- Chat -------------------------------------------------------------------
CHAT_CONTEXT_CHARS = 12000

LANGUAGE_HINTS = {
    "Auto-detect": None, "Tamil": "ta", "English": "en", "Hindi": "hi", "Telugu": "te",
    "Malayalam": "ml", "Kannada": "kn", "Arabic": "ar", "French": "fr", "German": "de",
    "Spanish": "es", "Japanese": "ja", "Chinese": "zh",
}

SPEAKER_COLORS = ["#7c5cff", "#22d3ee", "#f472b6", "#fbbf24", "#34d399", "#fb7185"]
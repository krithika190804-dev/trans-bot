"""Measure accuracy (WER / CER) of a Trans Bot report against a human reference transcript.

Usage:
    uv run python evaluate.py reference.txt my_file_transcript.json
    uv run python evaluate.py reference.txt my_file_transcript.json --cer    # for Chinese/Japanese/Thai
PRD target: WER <= 15 % on clear speech (stretch 10 %).
"""
import argparse
import json
import unicodedata

import jiwer


def norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text.lower())
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)  # keeps Tamil vowel signs
    return " ".join(text.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("hypothesis", help="a *_transcript.json (or .txt) produced by Trans Bot")
    ap.add_argument("--cer", action="store_true", help="character error rate instead of word error rate")
    a = ap.parse_args()

    ref = norm(open(a.reference, encoding="utf-8").read())
    raw = open(a.hypothesis, encoding="utf-8").read()
    hyp = norm(" ".join(s["text"] for s in json.loads(raw)["segments"])) if a.hypothesis.endswith(".json") else norm(raw)

    score = jiwer.cer(ref, hyp) if a.cer else jiwer.wer(ref, hyp)
    name = "CER" if a.cer else "WER"
    print(f"{name}: {score * 100:.1f}%   ->  {'PASS' if score <= 0.15 else 'ABOVE 15% TARGET'}")


if __name__ == "__main__":
    main()
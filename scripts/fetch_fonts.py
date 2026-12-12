"""Download Noto fonts so PDF reports can print Tamil / Hindi / Telugu / Arabic ... text.

Run once:  uv run python scripts/fetch_fonts.py
(Without fonts the PDF still works, but original non-Latin text is omitted from the PDF;
TXT/DOCX/JSON always contain it. Tanglish + English are Latin script and always print.)
"""
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "assets" / "fonts"
BASE = "https://github.com/notofonts/notofonts.github.io/raw/main/fonts/{fam}/hinted/ttf/{fam}-{style}.ttf"
FONTS = [("NotoSans", "Regular"), ("NotoSans", "Bold"), ("NotoSansTamil", "Regular"),
         ("NotoSansDevanagari", "Regular"), ("NotoSansTelugu", "Regular"),
         ("NotoSansMalayalam", "Regular"), ("NotoSansKannada", "Regular"), ("NotoSansArabic", "Regular")]

DEST.mkdir(parents=True, exist_ok=True)
for fam, style in FONTS:
    target = DEST / f"{fam}-{style}.ttf"
    if target.exists():
        print("have   ", target.name)
        continue
    try:
        urllib.request.urlretrieve(BASE.format(fam=fam, style=style), target)
        print("fetched", target.name)
    except Exception as exc:  # noqa: BLE001
        print("FAILED ", target.name, exc, "\n  -> download it manually from https://fonts.google.com/noto and put it in assets/fonts/")
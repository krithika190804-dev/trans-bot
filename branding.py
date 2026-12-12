"""Brand assets: logo (SVG), chatbot avatars (generated with Pillow) and the dark-glass CSS theme."""
from __future__ import annotations

import base64
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

import config

# ----------------------------------------------------------------------------- logo
LOGO_SVG = """
<svg viewBox="0 0 64 64" width="72" height="72" xmlns="http://www.w3.org/2000/svg" aria-label="Trans Bot logo">
  <defs>
    <linearGradient id="tbg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#7c5cff"/><stop offset="1" stop-color="#22d3ee"/>
    </linearGradient>
  </defs>
  <rect width="64" height="64" rx="16" fill="url(#tbg)"/>
  <rect x="25" y="11" width="14" height="26" rx="7" fill="#fff"/>
  <path d="M18 30c0 8 6 14 14 14s14-6 14-14" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
  <path d="M32 44v8M25 52h14" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
  <path d="M10 24v8M5 27v2M54 24v8M59 27v2" stroke="#fff" stroke-opacity=".75" stroke-width="3" stroke-linecap="round"/>
</svg>
"""


def _gradient(size: int, c1: tuple, c2: tuple) -> Image.Image:
    top = Image.new("RGB", (size, size), c1)
    bottom = Image.new("RGB", (size, size), c2)
    mask = Image.linear_gradient("L").resize((size, size))
    return Image.composite(bottom, top, mask)


@st.cache_resource
def bot_icon() -> Image.Image:
    """Microphone + sound-wave icon (matches the SVG logo)."""
    S = 512
    canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, S, S), radius=128, fill=255)
    canvas.paste(_gradient(S, (124, 92, 255), (34, 211, 238)), (0, 0), mask)
    d = ImageDraw.Draw(canvas)
    white, soft = (255, 255, 255, 255), (255, 255, 255, 190)
    d.rounded_rectangle((200, 88, 312, 296), radius=56, fill=white)             # mic capsule
    d.arc((144, 128, 368, 352), start=0, end=180, fill=white, width=24)          # holder
    d.line((256, 352, 256, 416), fill=white, width=24)                           # stem
    d.line((200, 416, 312, 416), fill=white, width=24)                           # base
    for x, y0, y1 in ((80, 192, 256), (40, 216, 232), (432, 192, 256), (472, 216, 232)):  # waves
        d.line((x, y0, x, y1), fill=soft, width=24)
    return canvas.resize((128, 128), Image.LANCZOS)


@st.cache_resource
def user_icon() -> Image.Image:
    S = 512
    canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, S, S), fill=255)
    canvas.paste(_gradient(S, (244, 114, 182), (124, 92, 255)), (0, 0), mask)
    d = ImageDraw.Draw(canvas)
    d.ellipse((176, 100, 336, 260), fill=(255, 255, 255, 255))                   # head
    body = Image.new("L", (S, S), 0)
    ImageDraw.Draw(body).ellipse((96, 290, 416, 620), fill=255)                  # shoulders
    canvas.paste(Image.new("RGBA", (S, S), (255, 255, 255, 255)), (0, 0), Image.composite(body, Image.new("L", (S, S), 0), mask))
    return canvas.resize((128, 128), Image.LANCZOS)


def page_icon() -> Image.Image:
    return bot_icon()


def bot_avatar():
    return np.asarray(bot_icon().convert("RGBA"))


def user_avatar():
    return np.asarray(user_icon().convert("RGBA"))


# ----------------------------------------------------------------------------- html bits
def _flat(h: str) -> str:
    return re.sub(r"\n\s*", "", h)


@lru_cache(maxsize=1)
def _logo_uri() -> str | None:
    f = Path(__file__).parent / "assets" / "logo.svg"
    return "data:image/svg+xml;base64," + base64.b64encode(f.read_bytes()).decode() if f.exists() else None


def logo_orb(size: int = 120) -> str:
    """Your robot logo inside animated rings + glow (falls back to the built-in mic logo)."""
    if not config.SHOW_LOGO:
        return ""
    uri = _logo_uri()
    art = '<i class="art"></i>' if uri else LOGO_SVG  # image is defined once in CSS (keeps the page light)
    return _flat(f'<div class="orb" style="--s:{size}px"><i class="glow"></i><i class="ring r1"></i>'
                 f'<i class="ring r2"></i>{art}</div>')


def fx_html() -> str:
    """Fixed animated background: aurora blobs, 3D perspective grid, floating particles."""
    pts = "".join(
        f'<i class="pt" style="--x:{(i * 37) % 100}%;--s:{2 + (i * 7) % 5}px;--d:{9 + (i * 5) % 11}s;'
        f'--dl:-{(i * 3) % 14}s;--dx:{((i * 53) % 120) - 60}px"></i>' for i in range(34))
    return _flat(f'<div class="fx"><i class="blob b1"></i><i class="blob b2"></i><i class="blob b3"></i>'
                 f'<div class="grid3d"></div>{pts}</div>')


def hero_html() -> str:
    return _flat(f"""<div class="hero">{logo_orb(150)}<div class="hero-text"><div class="eyebrow">AI VOICE INTELLIGENCE</div>
<h1>Trans <span>Bot</span></h1><p>Any language in. Natural <b>Tanglish</b> out. Speaker labels, quality audits and
audit-ready reports in seconds.</p><div class="chips"><span class="chip">🎙️ Multilingual Speech AI</span>
<span class="chip">🤖 3-Agent CrewAI</span><span class="chip">🗣️ Tanglish</span><span class="chip">🔒 Auto-delete audio</span></div></div>
<div class="eq">{"".join(f'<span style="animation-delay:{i * 0.09:.2f}s"></span>' for i in range(18))}</div></div>""")


def chat_head_html() -> str:
    return _flat(f"""<div class="chat-head">{logo_orb(58)}<div><b>Trans Bot Assistant</b>
<div class="online"><i></i> Online · Tanglish &amp; English</div></div></div>""")


def kpi_html(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi glass"><div class="kpi-l">{label}</div><div class="kpi-v">{value}</div><div class="kpi-s">{sub}</div></div>'


def ring_html(pct: float, label: str) -> str:
    color = "#34d399" if pct >= 85 else "#fbbf24" if pct >= 70 else "#fb7185"
    return (f'<div class="ringwrap"><div class="ring" style="--p:{pct:.0f};--c:{color}"><span>{pct:.0f}%</span></div>'
            f'<div class="ring-l">{label}</div></div>')


# ----------------------------------------------------------------------------- css
CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.stApp {
  background:
    radial-gradient(900px 500px at 8% -5%, rgba(124,92,255,.28), transparent 60%),
    radial-gradient(800px 500px at 95% 5%, rgba(34,211,238,.18), transparent 55%),
    radial-gradient(700px 600px at 50% 110%, rgba(244,114,182,.14), transparent 55%),
    #070b1a;
}
.block-container {padding-top: 1.6rem; max-width: 1280px;}
[data-testid="stSidebar"] {background: rgba(10,14,34,.82); backdrop-filter: blur(18px); border-right: 1px solid rgba(255,255,255,.08);}

.glass {background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.10); border-radius: 20px;
        backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); box-shadow: 0 8px 32px rgba(0,0,0,.35);}

/* hero */
.hero {display:flex; align-items:center; gap:22px; padding:22px 28px; margin-bottom:18px; position:relative; overflow:hidden;}
.hero-logo svg {filter: drop-shadow(0 6px 18px rgba(124,92,255,.55));}
.hero h1 {margin:0; font-size:2.3rem; font-weight:800; letter-spacing:-.5px; color:#fff;}
.hero h1 span {background:linear-gradient(90deg,#7c5cff,#22d3ee); -webkit-background-clip:text; background-clip:text; color:transparent;}
.hero p {margin:.2rem 0 .7rem; color:#aab4e6;}
.chip {display:inline-block; margin:0 8px 6px 0; padding:4px 12px; border-radius:999px; font-size:.78rem; color:#dfe5ff;
       background:rgba(124,92,255,.18); border:1px solid rgba(124,92,255,.35);}
.eq {margin-left:auto; display:flex; align-items:flex-end; gap:4px; height:64px; opacity:.85;}
.eq span {width:5px; border-radius:3px; background:linear-gradient(#22d3ee,#7c5cff); height:12px; animation: eq 1.1s ease-in-out infinite;}
@keyframes eq {0%,100%{height:10px} 50%{height:58px}}
@media (max-width: 900px){ .eq{display:none} }

/* kpis */
.kpi {padding:14px 18px; text-align:left;}
.kpi-l {font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; color:#8f9bd6;}
.kpi-v {font-size:1.7rem; font-weight:700; color:#fff; line-height:1.25;}
.kpi-s {font-size:.78rem; color:#7f8bc4;}

/* tabs */
.stTabs [data-baseweb="tab-list"] {gap:6px; background:rgba(255,255,255,.04); padding:6px; border-radius:14px; border:1px solid rgba(255,255,255,.08);}
.stTabs [data-baseweb="tab"] {height:42px; border-radius:10px; padding:0 18px; color:#aab4e6;}
.stTabs [aria-selected="true"] {background:linear-gradient(90deg,rgba(124,92,255,.55),rgba(34,211,238,.35)); color:#fff;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}

/* buttons */
.stButton>button, .stDownloadButton>button {border-radius:12px; border:1px solid rgba(255,255,255,.14); background:rgba(255,255,255,.06);
  color:#eef1ff; font-weight:600; transition:all .18s ease;}
.stButton>button:hover, .stDownloadButton>button:hover {border-color:#7c5cff; transform:translateY(-1px); box-shadow:0 6px 18px rgba(124,92,255,.35);}
.stButton>button[kind="primary"] {background:linear-gradient(90deg,#7c5cff,#22d3ee); border:none; color:#06091a;}

/* uploader */
[data-testid="stFileUploaderDropzone"] {background:rgba(255,255,255,.04); border:1.5px dashed rgba(124,92,255,.6); border-radius:18px; padding:26px;}
[data-testid="stFileUploaderDropzone"]:hover {border-color:#22d3ee; background:rgba(34,211,238,.05);}

/* bordered containers = report cards */
[data-testid="stVerticalBlockBorderWrapper"] {background:rgba(255,255,255,.04); border-radius:20px !important; border-color:rgba(255,255,255,.10) !important;}
[data-testid="stMetric"] {background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); border-radius:14px; padding:10px 14px;}
[data-testid="stExpander"] {background:rgba(255,255,255,.03); border:1px solid rgba(255,255,255,.08); border-radius:14px;}

/* chat */
[data-testid="stChatMessage"] {background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.08); border-radius:18px; padding:12px 16px;}
[data-testid="stChatInput"] {border-radius:16px;}

/* report card header */
.rc-head {display:flex; align-items:center; gap:18px; flex-wrap:wrap;}
.rc-title {font-size:1.25rem; font-weight:700; color:#fff;}
.rc-sub {font-size:.8rem; color:#8f9bd6;}
.ringwrap {display:flex; flex-direction:column; align-items:center; gap:4px;}
.ring {--p:0; --c:#34d399; width:64px; height:64px; border-radius:50%; display:grid; place-items:center;
       background:conic-gradient(var(--c) calc(var(--p)*1%), rgba(255,255,255,.12) 0);}
.ring span {width:50px; height:50px; border-radius:50%; background:#0d1230; display:grid; place-items:center; font-size:.78rem; font-weight:700; color:#fff;}
.ring-l {font-size:.66rem; letter-spacing:.06em; text-transform:uppercase; color:#8f9bd6;}
.lang {padding:4px 12px; border-radius:999px; background:rgba(34,211,238,.15); border:1px solid rgba(34,211,238,.4); color:#a5f3fc; font-weight:600; font-size:.8rem;}
.kp {padding:8px 12px; margin:6px 0; border-left:3px solid #22d3ee; background:rgba(34,211,238,.06); border-radius:0 10px 10px 0; color:#e6ebff; font-size:.92rem;}

/* transcript rows */
.seg {padding:10px 12px; margin:6px 0; border-radius:12px; background:rgba(255,255,255,.04); border-left:4px solid var(--sc,#7c5cff);}
.seg.review {background:rgba(251,113,133,.09);}
.seg-h {font-size:.76rem; color:#9aa6e0; margin-bottom:3px;}
.pill {display:inline-block; padding:1px 9px; margin-left:6px; border-radius:999px; font-weight:700; font-size:.72rem; color:#06091a; background:var(--sc,#7c5cff);}
.flag {display:inline-block; margin-left:8px; padding:1px 8px; border-radius:6px; background:#fb7185; color:#fff; font-weight:700; font-size:.68rem;}
.t-o {color:#eef1ff;} .t-t {color:#67e8f9;} .t-e {color:#aab4e6; font-size:.9rem;}
.t-lbl {font-size:.66rem; letter-spacing:.07em; text-transform:uppercase; color:#7f8bc4; margin-right:6px;}
.privacy {padding:12px 14px; border-radius:14px; font-size:.82rem; color:#c9f7e5; background:rgba(52,211,153,.10); border:1px solid rgba(52,211,153,.35);}

/* ================= PREMIUM FX ================= */
html {scroll-behavior: smooth;}
@property --a {syntax:'<angle>'; inherits:false; initial-value:0deg;}
.block-container {position:relative; z-index:1;}
.fx {position:fixed; inset:0; z-index:-1; pointer-events:none; overflow:hidden;}
.blob {position:absolute; width:46vw; height:46vw; border-radius:50%; filter:blur(80px); opacity:.5; animation:drift 18s ease-in-out infinite alternate;}
.b1 {left:-12vw; top:-14vw; background:radial-gradient(#7c5cff,transparent 65%);}
.b2 {right:-14vw; top:8vh; background:radial-gradient(#22d3ee,transparent 65%); animation-duration:23s;}
.b3 {left:25vw; bottom:-24vw; background:radial-gradient(#f472b6,transparent 65%); animation-duration:27s; opacity:.35;}
@keyframes drift {to {transform:translate(8vw,6vh) scale(1.18);}}
.grid3d {position:absolute; left:-50%; right:-50%; bottom:-12%; height:62%; transform:perspective(520px) rotateX(63deg);
  background-image:linear-gradient(rgba(124,92,255,.28) 1px,transparent 1px),linear-gradient(90deg,rgba(34,211,238,.22) 1px,transparent 1px);
  background-size:64px 64px; animation:gridmove 5s linear infinite; -webkit-mask-image:linear-gradient(transparent,#000 75%); mask-image:linear-gradient(transparent,#000 75%);}
@keyframes gridmove {to {background-position:0 64px;}}
.pt {position:absolute; bottom:-12px; left:var(--x); width:var(--s); height:var(--s); border-radius:50%; opacity:0;
  background:radial-gradient(circle,#fff,rgba(34,211,238,.4) 60%,transparent 70%); box-shadow:0 0 10px #22d3ee;
  animation:rise var(--d) linear var(--dl) infinite;}
@keyframes rise {0%{transform:translate(0,0);opacity:0} 12%{opacity:.9} 100%{transform:translate(var(--dx),-112vh);opacity:0}}

/* logo orb */
.orb .art {position:relative; width:100%; height:100%; background:center/contain no-repeat; animation:glowpulse 3s ease-in-out infinite alternate;}
.orb {position:relative; width:var(--s); height:var(--s); flex:none; display:grid; place-items:center; animation:floaty 5s ease-in-out infinite;}
.orb img, .orb svg {position:relative; width:100%; height:100%; object-fit:contain; animation:glowpulse 3s ease-in-out infinite alternate;}
.orb .glow {position:absolute; inset:8%; border-radius:50%; filter:blur(22px); background:radial-gradient(circle,rgba(124,92,255,.75),rgba(34,211,238,.35) 55%,transparent 70%); animation:glowpulse 3s ease-in-out infinite alternate;}
.orb .ring {position:absolute; border-radius:50%; inset:-10%; border:1.5px dashed rgba(34,211,238,.6); animation:spin360 16s linear infinite;}
.orb .r2 {inset:-22%; border:1.5px solid transparent; border-top-color:#7c5cff; border-bottom-color:#f472b6; animation-duration:9s; animation-direction:reverse;}
@keyframes floaty {50% {transform:translateY(-9px) rotate(1.5deg);}}
@keyframes spin360 {to {transform:rotate(360deg);}}
@keyframes glowpulse {from{filter:drop-shadow(0 0 10px rgba(34,211,238,.5)) drop-shadow(0 0 26px rgba(124,92,255,.4));opacity:.9} to{filter:drop-shadow(0 0 20px rgba(34,211,238,.9)) drop-shadow(0 0 50px rgba(124,92,255,.8));opacity:1}}

/* hero: rotating gradient border + 3D tilt */
.hero {position:relative; display:flex; align-items:center; gap:34px; padding:30px 38px; margin-bottom:20px; border-radius:26px; border:1.5px solid transparent;
  background:linear-gradient(rgba(10,14,40,.82),rgba(10,14,40,.82)) padding-box, conic-gradient(from var(--a),#7c5cff,#22d3ee,#f472b6,#7c5cff) border-box;
  animation:spinborder 7s linear infinite, fadeup .8s both; transform:perspective(1400px) rotateX(2.5deg); transition:transform .5s; backdrop-filter:blur(14px);
  box-shadow:0 20px 70px rgba(124,92,255,.28);}
.hero:hover {transform:perspective(1400px) rotateX(0) translateY(-4px);}
@keyframes spinborder {to {--a:360deg;}}
.eyebrow {font-size:.72rem; letter-spacing:.32em; font-weight:700; color:#67e8f9; margin-bottom:6px;}
.hero h1 {font-size:3.2rem;}
.hero h1 span, .sec h2 span {background:linear-gradient(90deg,#7c5cff,#22d3ee,#f472b6,#7c5cff); background-size:300% 100%; -webkit-background-clip:text; background-clip:text; color:transparent; animation:shimmer 6s linear infinite;}
@keyframes shimmer {to {background-position:300% 0;}}
@keyframes fadeup {from {opacity:0; transform:translateY(24px);}}
.stTabs [role="tabpanel"] {animation:fadeup .55s both;}
@media (max-width:900px){ .hero{flex-direction:column; text-align:center; padding:24px 18px} .hero h1{font-size:2.3rem} .orb{--s:120px!important} }

/* why choose me */
.sec {text-align:center; margin:34px 0 18px;} .sec h2 {font-size:2.3rem; font-weight:800; color:#fff; margin:0;}
.lead {max-width:720px; margin:10px auto 0; color:#aab4e6; font-size:1.05rem;}
.stats {display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin:22px 0;}
.stat {padding:20px; border-radius:18px; text-align:center; background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1); animation:fadeup .7s both;}
.stat b {display:block; font-size:2.4rem; background:linear-gradient(90deg,#22d3ee,#7c5cff); -webkit-background-clip:text; background-clip:text; color:transparent;}
.stat span {color:#9aa6e0; font-size:.85rem;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:18px; perspective:1200px;}
.wcard {position:relative; overflow:hidden; padding:24px; border-radius:20px; background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.1);
  backdrop-filter:blur(12px); transition:transform .35s, box-shadow .35s, border-color .35s; animation:fadeup .7s calc(var(--i)*.09s) both;}
.wcard:hover {transform:translateY(-10px) rotateX(5deg) scale(1.02); border-color:#22d3ee; box-shadow:0 24px 60px rgba(34,211,238,.25);}
.wcard::after {content:""; position:absolute; inset:0; background:linear-gradient(115deg,transparent 35%,rgba(255,255,255,.14) 50%,transparent 65%); transform:translateX(-120%); transition:transform .8s;}
.wcard:hover::after {transform:translateX(120%);}
.wcard h4 {color:#fff; margin:.6rem 0 .3rem; font-size:1.1rem;} .wcard p {color:#aab4e6; font-size:.92rem; margin:0;}
.wico {font-size:2rem; filter:drop-shadow(0 0 12px rgba(124,92,255,.8));}
.flow {display:flex; flex-wrap:wrap; justify-content:center; align-items:stretch; gap:10px; margin:10px 0 22px;}
.step {flex:1 1 180px; text-align:center; padding:20px; border-radius:18px; background:rgba(124,92,255,.1); border:1px solid rgba(124,92,255,.35); animation:fadeup .7s calc(var(--i)*.15s) both;}
.step b {display:block; color:#fff;} .step span {color:#9aa6e0; font-size:.82rem;}
.arrow {align-self:center; color:#22d3ee; font-style:normal; font-size:1.5rem; animation:nudge 1.4s ease-in-out infinite;}
@keyframes nudge {50% {transform:translateX(6px);}}
.cta {display:flex; flex-wrap:wrap; gap:18px; align-items:center; justify-content:space-between; margin:34px 0 10px; padding:30px 34px; border-radius:24px;
  background:linear-gradient(120deg,rgba(124,92,255,.35),rgba(34,211,238,.25)); border:1px solid rgba(255,255,255,.18);}
.cta h3 {margin:0 0 4px; color:#fff;} .cta p {margin:0; color:#d6dcff;}
.cta-btn {padding:14px 26px; border-radius:14px; font-weight:800; color:#06091a; background:linear-gradient(90deg,#7c5cff,#22d3ee); box-shadow:0 0 30px rgba(34,211,238,.5); animation:glowbtn 2.2s ease-in-out infinite alternate;}
@keyframes glowbtn {to {box-shadow:0 0 52px rgba(124,92,255,.9); transform:scale(1.04);}}

/* premium chatbot */
.chat-head {display:flex; align-items:center; gap:18px; padding:16px 22px; margin-bottom:14px; border-radius:20px; background:linear-gradient(120deg,rgba(124,92,255,.22),rgba(34,211,238,.14)); border:1px solid rgba(255,255,255,.14);}
.chat-head b {color:#fff; font-size:1.15rem;} .online {color:#a7f3d0; font-size:.8rem;}
.online i {display:inline-block; width:8px; height:8px; border-radius:50%; background:#34d399; margin-right:6px; animation:ping 1.6s infinite;}
@keyframes ping {0%{box-shadow:0 0 0 0 rgba(52,211,153,.7)} 100%{box-shadow:0 0 0 10px rgba(52,211,153,0)}}
[data-testid="stChatMessage"] {animation:fadeup .4s both; backdrop-filter:blur(12px);}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {border-left:3px solid #22d3ee; background:linear-gradient(120deg,rgba(34,211,238,.08),rgba(255,255,255,.03));}
[data-testid="stChatMessage"] img {border-radius:50%; box-shadow:0 0 18px rgba(124,92,255,.7);}
[data-testid="stChatInput"]:focus-within {box-shadow:0 0 0 2px #7c5cff, 0 0 32px rgba(124,92,255,.55);}
@media (prefers-reduced-motion: reduce){ *{animation:none!important; transition:none!important;} html{scroll-behavior:auto} }
</style>
"""


if config.SHOW_LOGO and _logo_uri():  # inject the robot artwork once as a CSS background
    CSS = CSS.replace("</style>", '.orb .art {background-image:url("' + _logo_uri() + '");}\n</style>')
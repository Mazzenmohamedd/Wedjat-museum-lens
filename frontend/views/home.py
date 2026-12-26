import base64
import json
from html import escape
from pathlib import Path

import streamlit as st

from ui import L

ROOT = Path(__file__).resolve().parents[2]


@st.cache_data
def slides():
    """Your photos from assets/home first, then the credited demo photos of the backend."""
    found = [(p, "") for p in sorted((ROOT / "frontend/assets/home").glob("*"))
             if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    index = ROOT / "backend/demo/index.json"
    if index.is_file():
        for item in json.loads(index.read_text(encoding="utf-8")):
            found.append((ROOT / "backend" / item["photo"].lstrip("/"),
                          f'{item["title"]}. {item["author"]}, {item["license"]}'))
    return [(base64.b64encode(p.read_bytes()).decode(), credit) for p, credit in found[:6]]


# full width, and as tall as the window, on this page only
st.html("""<style>.stMainBlockContainer{max-width:100%;padding:4.75rem 1rem 0}
.st-key-hero iframe,.st-key-hero .stElementContainer{height:calc(100vh - 180px)!important;min-height:480px;flex:none!important}
.st-key-hero iframe{border:2px solid #D4AF37;border-radius:14px}
.st-key-start{width:min(340px,80%)!important;margin:-7.5rem auto 3rem;position:relative;z-index:5}
.st-key-start button{background:linear-gradient(135deg,#8C6A12,#F4D675,#B8901F);color:#0F0D0A;border:0;
min-height:3.6rem;font-weight:700;box-shadow:0 0 35px #D4AF37aa}</style>""")

shots = slides()
count, each = max(len(shots), 1), 6
total, show = count * each, 100 / count
html = "".join(f'<figure style="animation-delay:{i * each}s"><img src="data:image/jpeg;base64,{data}">'
               f'<figcaption>{escape(credit)}</figcaption></figure>' for i, (data, credit) in enumerate(shots))
move = "none" if count == 1 else f"f {total}s infinite"
with st.container(key="hero"):
    st.iframe(f"""<link href="https://fonts.googleapis.com/css2?family=Cinzel+Decorative:wght@700&family=Noto+Sans+Egyptian+Hieroglyphs&display=swap" rel="stylesheet">
<style>html,body{{margin:0;height:100%;overflow:hidden;background:#0F0D0A;font-family:Georgia,serif}}
figure{{position:absolute;inset:0;margin:0;opacity:{1 if count == 1 else 0};animation:{move}}}
img{{width:100%;height:100%;object-fit:cover;object-position:center 30%;filter:sepia(.85) saturate(1.9) brightness(.8) contrast(1.1)}}
@keyframes f{{0%{{opacity:0;transform:scale(1)}}{show * .2:.1f}%,{show:.1f}%{{opacity:1}}{show * 1.2:.1f}%,100%{{opacity:0;transform:scale(1.14)}}}}
figcaption{{position:absolute;bottom:8px;right:12px;z-index:3;color:#F5E6C8;font-size:11px}}
.shade{{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:0 24px 60px;
background:radial-gradient(ellipse at center,#8C6A1233,#0F0D0Ae0 92%)}}
.eye{{font:clamp(60px,12vh,120px) 'Noto Sans Egyptian Hieroglyphs';color:#F4D675;text-shadow:0 0 35px #D4AF37}}
h1{{margin:.2em 0;font:700 clamp(32px,6vw,84px) 'Cinzel Decorative',serif;background:linear-gradient(100deg,#B8901F 20%,#FFF0B8 40%,#B8901F 60%);
background-size:250% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:s 5s linear infinite}}
@keyframes s{{to{{background-position:-250% 0}}}}p{{color:#F5E6C8;font-size:clamp(16px,2vw,24px);margin:0}}</style>
{html}<div class="shade"><div class="eye">𓂀</div><h1>{L('Every Artifact Has a Story', 'لكل أثرٍ حكاية')}</h1>
<p>{L('Point your camera at ancient Egypt.', 'وجّه كاميرتك نحو مصر القديمة.')}</p></div>""", height=650)

with st.container(key="start"):
    if st.button(L("𓋹 Start the journey", "𓋹 ابدأ الرحلة"), width="stretch"):
        st.switch_page("views/identify.py")

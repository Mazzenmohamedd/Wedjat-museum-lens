import base64
import json
from pathlib import Path

import streamlit as st

import api
from ui import banner, L, card, grid, relief, save_passport, txt

BACKEND = Path(__file__).resolve().parents[2] / "backend"
banner(0, '𓂀', 'Reveal the artifact', 'اكشف سر القطعة', 'Upload a photo and meet its story.', 'ارفع صورة وتعرّف على حكايتها.')

left, right = st.tabs([L("Upload", "رفع صورة"), L("Camera", "الكاميرا")])
uploaded = left.file_uploader(L("Photo", "الصورة"), type=["jpg", "jpeg", "png", "webp"])
shot = right.camera_input(L("Photo", "الصورة")) if right.toggle(L("Open camera", "افتح الكاميرا")) else None
source = shot or uploaded
if source and st.button(L("Analyze", "حلّل"), type="primary"):
    data = source.getvalue()
    try:
        with st.spinner(L("Analyzing…", "جارٍ التحليل…")):
            result = api.call("POST", "/identify", files={"image": ("photo.jpg", data)}).json()
        st.session_state.scan = {"photo": data, "result": result, "demo": False, "heat": {}}
    except api.ApiError as error:
        st.error(str(error))

demos = json.loads((BACKEND / "demo/index.json").read_text(encoding="utf-8"))
with st.expander(L("Try a precomputed demo (works without the server)", "جرّب مثالًا محسوبًا مسبقًا")):
    pick = st.selectbox("Demo", demos, format_func=lambda d: d["title"])
    if st.button(L("Show demo", "اعرض المثال")):
        read = lambda key: (BACKEND / pick[key].lstrip("/")).read_bytes()
        heat = (BACKEND / "demo" / f'{pick["name"]}_heatmap.jpg').read_bytes()
        st.session_state.scan = {"photo": read("photo"), "result": json.loads(read("result")), "demo": True,
                                 "heat": {"demo": heat}}

scan = st.session_state.get("scan")
if not scan:
    st.stop()
result = scan["result"]
st.divider()
if scan["demo"]:
    st.warning(L("Precomputed demo, not the photo you uploaded.", "مثال محسوب مسبقًا، ليس صورتك."))
elif result["status"] == "match":
    st.success(L("𓋹 Closest match", "𓋹 أقرب تطابق"))
else:
    shared = result["shared_type"]
    st.info(L("Not sure. Maybe one of these.", "غير متأكد. ربما إحدى هذه القطع.") + (f" ({txt(shared)})" if shared else ""))

choice = st.selectbox(L("Object", "القطعة"), range(len(result["top_k"])),
                      format_func=lambda i: f'{i + 1}. {result["top_k"][i]["title"]}')
item = result["top_k"][choice]
object_id = item["object_id"]
info, view = st.columns([1, 1.3], gap="large")
with info:
    st.header(item["title"])
    card("𓇳", L("Period", "العصر"), txt(item["period"]), item["date"])
    card("𓊖", L("Material", "الخامة"), txt(item["material"]), item["medium"])
    card("𓆣", L("Type", "النوع"), txt(item["type"]), item["museum"])
    st.caption(f'{L("Similarity (not a probability)", "التشابه (ليس احتمالًا)")}: {item["similarity"]:.3f}')
    st.link_button(L("Museum page", "صفحة المتحف"), item["source_url"])
    if not scan["demo"] and st.button(L("Save to passport", "احفظ في الجواز")):
        save_passport(object_id, photo_b64=base64.b64encode(scan["photo"]).decode(), recognition={
            "status": result["status"], "similarity": item["similarity"], "predicted": result["predicted"]})
with view:
    try:
        image = api.picture(object_id, 700)
    except api.ApiError:
        image = scan["photo"]
    relief(image)

heat_tab, predicted_tab, similar_tab = st.tabs([L("Heatmap", "خريطة التشابه"), L("AI reading of your photo", "قراءة صورتك"),
                                                L("Similar", "قطع مشابهة")])
with heat_tab:
    mine, theirs = st.columns(2)
    mine.image(scan["photo"], caption=L("Your photo", "صورتك"), width="stretch")
    if scan["demo"]:
        theirs.image(scan["heat"]["demo"], caption=L("Heatmap of the first match", "خريطة أول نتيجة"), width="stretch")
    else:
        if object_id not in scan["heat"]:
            try:
                scan["heat"][object_id] = api.call("POST", "/explain", files={"image": ("photo.jpg", scan["photo"])},
                                                   data={"object_id": object_id, "show": "catalog"}).content
            except api.ApiError as error:
                theirs.error(str(error))
        if object_id in scan["heat"]:
            theirs.image(scan["heat"][object_id], caption=L("Parts of the museum photo most like yours",
                                                           "أجزاء صورة المتحف الأشبه بصورتك"), width="stretch")
with predicted_tab:
    for key, guess in result["predicted"].items():
        word = "" if guess["sure"] else L("maybe ", "ربما ")
        st.write(f'**{key}**: {word}{txt(guess["label"])} ({guess["confidence"]:.0%})')
with similar_tab:
    grid([m for m in result["top_k"] if m["object_id"] != object_id], "top")

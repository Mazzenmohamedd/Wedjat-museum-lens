"""Wedjat frontend. Run from the repo root: streamlit run frontend/app.py"""
from pathlib import Path

import streamlit as st

import api
import server
import visit
from ui import L

HERE = Path(__file__).parent
st.set_page_config(page_title="Wedjat Museum Lens", page_icon="𓂀", layout="wide")
st.session_state.setdefault("lang", "en")
css = (HERE / "assets/style.css").read_text(encoding="utf-8")
if st.session_state.lang == "ar":
    css += ".stMainBlockContainer{direction:rtl;text-align:right;font-family:Cairo,sans-serif}"
st.html(f"<style>{css}</style>")

ITEMS = [("home", "Home", "الرئيسية", "home"), ("identify", "Identify", "التعرّف", "photo_camera"),
         ("explore", "Explore", "استكشاف", "search"), ("map", "Map", "الخريطة", "scatter_plot"),
         ("timeline", "Timeline", "الزمن", "timeline"), ("passport", "Passport", "الجواز", "menu_book"),
         ("dashboard", "Results", "النتائج", "bar_chart")]
pages = [st.Page(f"views/{name}.py", title=L(en, ar), icon=f":material/{icon}:", url_path=name, default=name == "home")
         for name, en, ar, icon in ITEMS]
current = st.navigation(pages, position="hidden")
with st.container(key="nav"):
    *slots, language = st.columns([1] * len(pages) + [1.1], vertical_alignment="center")
    for slot, page in zip(slots, pages):
        slot.page_link(page, width="stretch")
    choice = language.segmented_control("Language", ["en", "ar"], default=st.session_state.lang,
                                        label_visibility="collapsed", format_func={"en": "EN", "ar": "عربي"}.get)
if choice and choice != st.session_state.lang:
    st.session_state.lang = choice
    st.rerun()
if server.RUNS_HERE:
    server.start()
try:
    visit.restore()
    visit.keep()
except api.ApiError as error:
    st.error(str(error))
current.run()

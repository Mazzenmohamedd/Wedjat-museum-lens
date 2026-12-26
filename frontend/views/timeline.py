import streamlit as st

import api
from ui import banner, L, grid, txt

banner(3, '𓇳', 'Journey Through Time', 'رحلة عبر الزمن', 'Choose an age and walk among its pieces.', 'اختر عصرًا وتجوّل بين قطعه.')
try:
    periods = api.get("/timeline")["periods"]
    index = st.select_slider(L("Period", "العصر"), range(len(periods)), format_func=lambda i: txt(periods[i]["name"]))
    period = periods[index]
    start, end = (f'{abs(y)} {L("BC", "ق.م") if y < 0 else L("AD", "م")}' for y in (period["start"], period["end"]))
    st.subheader(f'{txt(period["name"])}: {start} – {end}')
    st.write(txt(period["about"]))
    st.caption(f'{period["objects"]:,} {L("objects", "قطعة")}')
    grid(api.get("/objects", period=period["name"]["en"], limit=8)["objects"], "time")
except api.ApiError as error:
    st.error(str(error))

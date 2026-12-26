import streamlit as st

import api
from ui import banner, L, grid

banner(1, '𓊹', 'The Royal Collection', 'الخزانة الملكية', 'Thousands of treasures of ancient Egypt.', 'آلاف الكنوز من مصر القديمة.')
try:
    labels = api.get("/labels")
    panel = st.container(border=True)
    sentence = panel.text_input(L("Describe what you are looking for (English)", "صف ما تبحث عنه (بالإنجليزية)"),
                                placeholder="golden cat statue")
    if sentence:
        grid(api.call("POST", "/search/text", json={"text": sentence[:200], "k": 12}).json(), "text")
    else:
        first, *rest = panel.columns([1.4, 1, 1, 1])
        filters = {"title": first.text_input(L("Title", "الاسم"))}
        for column, name in zip(rest, ("period", "material", "type")):
            names = labels[name]
            filters[name] = column.selectbox(L(name.title(), {"period": "العصر", "material": "الخامة", "type": "النوع"}[name]), ["", *names], format_func=lambda v: (
                L(v, names[v]) if v else L("All", "الكل")))
        page = st.number_input(L("Page", "الصفحة"), min_value=1, value=1)
        found = api.get("/objects", limit=12, offset=(page - 1) * 12, **filters)
        st.caption(f'{found["total"]:,} {L("objects", "قطعة")}')
        grid(found["objects"], "all")
except api.ApiError as error:
    st.error(str(error))

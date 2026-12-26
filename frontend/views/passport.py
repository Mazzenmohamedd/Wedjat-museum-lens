import streamlit as st

import api
from ui import banner, L, photo, txt

banner(4, '𓋹', 'Your Museum Passport', 'جواز رحلتك', 'Keep the treasures you met.', 'احتفظ بالكنوز التي قابلتها.')
saved = st.session_state.get("passports", {})
if not saved:
    st.info(L("Nothing saved yet.", "لا توجد قطع محفوظة."))
    st.stop()
try:
    for start in range(0, len(saved), 3):
        for column, (object_id, key) in zip(st.columns(3), list(saved.items())[start:start + 3]):
            item = api.get(f"/passports/{key}")["object"]
            with column.container(border=True):
                photo(object_id)
                st.markdown(f'**{item["title"]}**  \n{txt(item["period"])} · {txt(item["material"])}')
                st.download_button("PDF", api.call("GET", f"/passports/{key}/pdf").content, f"{object_id}.pdf",
                                   "application/pdf", key=f"pdf{key}")
                if st.button(L("Delete", "حذف"), key=f"del{key}"):
                    api.call("DELETE", f"/passports/{key}")
                    del saved[object_id]
                    st.rerun()
    visit = api.call("POST", "/visit/pdf", json={"passport_ids": list(saved.values())[:50]}).content
    st.download_button(L("Download the whole visit", "حمّل الزيارة كاملة"), visit, "visit.pdf", "application/pdf")
except api.ApiError as error:
    st.error(str(error))

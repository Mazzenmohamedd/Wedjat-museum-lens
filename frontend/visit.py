from uuid import UUID

import streamlit as st

import api


def restore():
    if "passports" in st.session_state:
        return
    passports = {}
    for passport_id in st.query_params.get_all("visit"):
        try:
            passport = api.get(f"/passports/{UUID(passport_id)}")
        except (ValueError, api.NotFound):
            continue
        passports[passport["object"]["object_id"]] = passport["passport_id"]
    st.session_state.passports = passports


def keep():
    passport_ids = list(st.session_state.passports.values())
    if passport_ids:
        st.query_params["visit"] = passport_ids
    else:
        st.query_params.pop("visit", None)

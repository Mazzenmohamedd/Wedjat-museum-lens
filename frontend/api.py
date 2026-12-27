"""The frontend talks only to the backend server."""
import os

import requests
import streamlit as st

import server

BASE = server.ADDRESS if server.RUNS_HERE else os.environ.get("MUSEUM_LENS_API", "http://127.0.0.1:8000").rstrip("/")
KEY = os.environ.get("MUSEUM_LENS_KEY", "")


class ApiError(Exception):
    pass


class NotFound(ApiError):
    pass


def call(method, path, **kwargs):
    try:
        response = requests.request(method, BASE + path, timeout=120, headers={"x-api-key": KEY}, **kwargs)
    except requests.RequestException as error:
        raise ApiError(f"The backend is not reachable at {BASE}. Run: uvicorn backend.main:app") from error
    if response.status_code == 404:
        raise NotFound(f"Not found: {path}")
    if not response.ok:
        raise ApiError(f"Backend error {response.status_code}: {response.text[:200]}")
    return response


def get(path, **params):
    return call("GET", path, params=params).json()


@st.cache_data(show_spinner=False, max_entries=500)
def picture(object_id, size=500):
    return call("GET", f"/objects/{object_id}/image", params={"size": size}).content

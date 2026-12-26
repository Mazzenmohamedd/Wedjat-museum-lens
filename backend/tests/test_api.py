import base64
import io
from collections import deque
from uuid import uuid4

import pillow_heif
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import vision
from backend import main, passport, pipeline
from backend.catalog import FOLDER, LABELS, PERIODS, catalog
from backend.main import app

PHOTO = (FOLDER / "demo" / "painted_pair.jpg").read_bytes()
MET, UNKNOWN = 329767, 1


@pytest.fixture(scope="module")
def client():
    with TestClient(app, headers={"x-api-key": main.KEY}) as client:
        yield client


@pytest.fixture
def saved_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(passport, "SAVED", tmp_path)
    return tmp_path


def size_of(response):
    assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
    return Image.open(io.BytesIO(response.content)).size


def test_health(client):
    assert client.get("/health").json()["objects"] == len(catalog())


def test_key_is_needed_when_it_is_set(client, monkeypatch):
    monkeypatch.setattr(main, "KEY", "secret")
    assert client.get("/health", headers={"x-api-key": "wrong"}).status_code == 401
    assert client.get("/health", headers={"x-api-key": "secret"}).status_code == 200


def test_posts_are_limited_when_the_key_is_set(client, monkeypatch):
    monkeypatch.setattr(main, "KEY", "secret")
    monkeypatch.setattr(main, "MAX_POSTS", 2)
    monkeypatch.setattr(main, "last_posts", deque(maxlen=2))
    answers = [client.post("/visit/pdf", json={}, headers={"x-api-key": "secret"}).status_code for _ in range(3)]
    assert answers == [422, 422, 429]


def test_public_server_hides_the_gem_website():
    ids = set(catalog().index) | set(vision.load_index()[1].tolist())
    hidden = ids & set(pipeline.search.GEM_WEBSITE)
    assert bool(hidden) != pipeline.search.PUBLIC


def test_every_label_is_translated():
    for kind, names in LABELS.items():
        assert set(catalog()[kind]) <= set(names)


def test_identify(client):
    result = client.post("/identify", files={"image": PHOTO}).json()
    scores = [answer["similarity"] for answer in result["top_k"]]
    assert len(scores) == 5 and scores == sorted(scores, reverse=True)
    assert result["status"] in ("match", "not_sure")
    assert result["predicted"]["type"]["label"] == {"en": "Statue/Statuette", "ar": "تمثال"}


def test_identify_refuses_a_file_that_is_not_a_photo(client):
    assert client.post("/identify", files={"image": b"hello"}).status_code == 422


def test_identify_opens_an_iphone_photo(client):
    file = io.BytesIO()
    pillow_heif.from_pillow(Image.open(io.BytesIO(PHOTO))).save(file)
    assert client.post("/identify", files={"image": file.getvalue()}).status_code == 200


@pytest.mark.parametrize("show", ["visitor", "catalog"])
def test_explain(client, show):
    response = client.post("/explain", files={"image": PHOTO}, data={"object_id": MET, "show": show})
    width, height = size_of(response)
    assert max(width, height) <= 1000
    if show == "visitor":
        assert (width, height) == Image.open(io.BytesIO(PHOTO)).size


def test_explain_unknown_object(client):
    assert client.post("/explain", files={"image": PHOTO}, data={"object_id": UNKNOWN}).status_code == 404


def test_search_text(client):
    found = client.post("/search/text", json={"text": "a statue of a cat", "k": 5}).json()
    assert len(found) == 5


@pytest.mark.parametrize("text", ["", "قطة"])
def test_search_text_refuses(client, text):
    assert client.post("/search/text", json={"text": text}).status_code == 422


def test_objects(client):
    page = client.get("/objects", params={"period": "New Kingdom", "type": "Shabti", "limit": 3}).json()
    assert len(page["objects"]) == 3 < page["total"]
    assert all(item["period"]["en"] == "New Kingdom" and item["type"]["en"] == "Shabti" for item in page["objects"])
    following = client.get("/objects", params={"period": "New Kingdom", "type": "Shabti", "offset": 3}).json()
    assert following["objects"][0] not in page["objects"]
    assert client.get("/objects", params={"period": "Stone Age"}).status_code == 422


def test_one_object(client):
    assert client.get(f"/objects/{MET}").json()["title"] == "Bastet holding aegis and basket"
    assert max(size_of(client.get(f"/objects/{MET}/image", params={"size": 200}))) == 200
    assert client.get(f"/objects/{UNKNOWN}").status_code == 404


def test_similar_leaves_out_the_object_itself(client):
    found = [item["object_id"] for item in client.get(f"/similar/{MET}").json()]
    assert len(found) == 6 and MET not in found


def test_map(client):
    points = client.get("/map").json()
    assert {len(column) for column in points.values()} == {len(catalog())}


def test_timeline(client):
    timeline = client.get("/timeline").json()
    assert [item["name"]["en"] for item in timeline["periods"]] == [item["period"] for item in PERIODS]
    assert sum(item["objects"] for item in timeline["periods"]) + timeline["without_period"] == len(catalog())
    for item in timeline["periods"]:
        assert client.get("/objects", params={"period": item["name"]["en"]}).json()["total"] == item["objects"]


def test_passport(client, saved_folder):
    result = client.post("/identify", files={"image": PHOTO}).json()
    best = result["top_k"][0]
    recognition = {"status": result["status"], "similarity": best["similarity"], "predicted": result["predicted"]}
    new = {"object_id": best["object_id"], "recognition": recognition, "photo_b64": base64.b64encode(PHOTO).decode()}
    passport_id = client.post("/passports", json=new).json()["passport_id"]
    plain_id = client.post("/passports", json={"object_id": MET}).json()["passport_id"]

    assert client.get(f"/passports/{passport_id}").json()["recognition"] == recognition
    assert client.get(f"/passports/{passport_id}/pdf").content.startswith(b"%PDF")
    visit = client.post("/visit/pdf", json={"passport_ids": [passport_id, plain_id]})
    assert visit.content.startswith(b"%PDF")

    assert client.delete(f"/passports/{passport_id}").status_code == 204
    assert client.get(f"/passports/{passport_id}").status_code == 404


@pytest.mark.parametrize("change, code", [({"object_id": UNKNOWN}, 404), ({"photo_b64": "hello"}, 422)])
def test_passport_refuses(client, saved_folder, change, code):
    assert client.post("/passports", json={"object_id": MET, **change}).status_code == code
    assert not list(saved_folder.iterdir())


def test_unknown_passport(client, saved_folder):
    assert client.get(f"/passports/{uuid4()}/pdf").status_code == 404
    assert client.get("/passports/..secret").status_code == 422


def test_demo(client):
    demo = client.get("/demo/index.json").json()
    assert len(demo) == 5
    for item in demo:
        assert all(client.get(item[file]).status_code == 200 for file in ("photo", "result", "heatmap"))

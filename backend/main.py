import os
import time
from collections import deque
from contextlib import asynccontextmanager
from secrets import compare_digest
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Depends, FastAPI, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from vision import load_image
from vision.explain import catalog_photo

from . import catalog, passport, pipeline
from .schemas import (CollectionMap, Identification, Match, NewPassport, Object, ObjectPage, Passport, TextQuery,
                      Timeline, Visit)

MAX_BYTES = 15 * 1024 * 1024
KEY = os.environ.get("MUSEUM_LENS_KEY", "")
MAX_POSTS = 60
last_posts = deque(maxlen=MAX_POSTS)


@asynccontextmanager
async def lifespan(app):
    pipeline.check_files()
    catalog.collection_map()
    pipeline.identify(Image.new("RGB", (256, 256), "gray"))
    pipeline.search_text("statue", 1)
    yield


app = FastAPI(title="Museum Lens", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.mount("/demo", StaticFiles(directory=catalog.FOLDER / "demo"), name="demo")


@app.middleware("http")
async def protect(request, call_next):
    if KEY:
        if not compare_digest(request.headers.get("x-api-key", "").encode(), KEY.encode()):
            return JSONResponse({"detail": "Wrong or missing key"}, 401)
        if request.method == "POST":
            now = time.monotonic()
            if len(last_posts) == MAX_POSTS and now - last_posts[0] < 60:
                return JSONResponse({"detail": "Too many requests, try again in a minute"}, 429)
            last_posts.append(now)
    return await call_next(request)


def read_photo(image: UploadFile):
    if image.size > MAX_BYTES:
        raise HTTPException(413, "The photo is larger than 15 MB")
    try:
        return load_image(image.file.read())
    except ValueError as error:
        raise HTTPException(422, str(error))


def known(object_id: int):
    if object_id not in catalog.catalog().index:
        raise HTTPException(404, f"Unknown object {object_id}")
    return object_id


def saved(passport_id):
    try:
        return passport.read(passport_id)
    except FileNotFoundError:
        raise HTTPException(404, f"Unknown passport {passport_id}")


def jpeg(image, size):
    return Response(passport.to_jpeg(image, size), media_type="image/jpeg")


def pdf(passports):
    return Response(passport.to_pdf(passports), media_type="application/pdf",
                    headers={"Content-Disposition": "attachment; filename=passport.pdf"})


Photo = Annotated[object, Depends(read_photo)]
ObjectId = Annotated[int, Depends(known)]


@app.get("/health")
def health():
    return {"status": "ok", "device": pipeline.device(), "objects": len(catalog.catalog())}


@app.get("/labels")
def labels() -> dict[str, dict[str, str]]:
    return catalog.LABELS


@app.post("/identify")
def identify(photo: Photo) -> Identification:
    return pipeline.identify(photo)


@app.post("/explain", response_class=Response)
def explain(photo: Photo, object_id: Annotated[int, Form()],
            show: Annotated[Literal["catalog", "visitor"], Form()] = "catalog"):
    return jpeg(pipeline.explain(photo, known(object_id), show), 1000)


@app.post("/search/text")
def search_text(query: TextQuery) -> list[Match]:
    if not query.text.isascii():
        raise HTTPException(422, "The search understands English only, translate the text first")
    return pipeline.search_text(query.text, query.k)


@app.get("/objects")
def objects(period: str = "", material: str = "", type: str = "", title: str = "",
            limit: Annotated[int, Query(ge=1, le=100)] = 24, offset: Annotated[int, Query(ge=0)] = 0) -> ObjectPage:
    filters = {"period": period, "material": material, "type": type}
    for name, value in filters.items():
        if value and value not in catalog.LABELS[name]:
            raise HTTPException(422, f"Unknown {name} {value!r}, see /labels")
    return catalog.filter_objects(filters, title, limit, offset)


@app.get("/objects/{object_id}")
def one_object(object_id: ObjectId) -> Object:
    return catalog.get_object(object_id)


@app.get("/objects/{object_id}/image", response_class=Response)
def object_image(object_id: ObjectId, size: Annotated[int, Query(ge=64, le=1200)] = 600):
    return jpeg(load_image(catalog_photo(object_id)), size)


@app.get("/similar/{object_id}")
def similar(object_id: ObjectId, k: Annotated[int, Query(ge=1, le=20)] = 6) -> list[Match]:
    return pipeline.similar(object_id, k)


@app.get("/map")
def collection_map() -> CollectionMap:
    return catalog.collection_map()


@app.get("/timeline")
def timeline() -> Timeline:
    return catalog.timeline()


@app.post("/passports", status_code=201)
def save_passport(new: NewPassport) -> Passport:
    known(new.object_id)
    try:
        return passport.save(new)
    except ValueError as error:
        raise HTTPException(422, str(error))


@app.get("/passports/{passport_id}")
def get_passport(passport_id: UUID) -> Passport:
    return saved(passport_id)


@app.delete("/passports/{passport_id}", status_code=204)
def delete_passport(passport_id: UUID):
    saved(passport_id)
    passport.delete(passport_id)


@app.get("/passports/{passport_id}/pdf", response_class=Response)
def passport_pdf(passport_id: UUID):
    return pdf([saved(passport_id)])


@app.post("/visit/pdf", response_class=Response)
def visit_pdf(visit: Visit):
    return pdf([saved(passport_id) for passport_id in visit.passport_ids])

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

Status = Literal["match", "not_sure"]


class Text(BaseModel):
    en: str
    ar: str


class Object(BaseModel):
    object_id: int
    title: str
    period: Text
    material: Text
    type: Text
    period_details: str
    dynasty: str
    medium: str
    date: str
    museum: str
    source_url: str
    image_url: str


class Match(Object):
    similarity: float


class Candidate(Match):
    alike: int


class Prediction(BaseModel):
    label: Text
    confidence: float = Field(ge=0, le=1)
    sure: bool


class Predicted(BaseModel):
    period: Prediction
    material: Prediction
    type: Prediction


class Point(BaseModel):
    x: float
    y: float


class Identification(BaseModel):
    status: Status
    top_k: list[Candidate]
    shared_type: Text | None
    predicted: Predicted
    map_point: Point


class TextQuery(BaseModel):
    text: str = Field(min_length=1, max_length=200)
    k: int = Field(12, ge=1, le=50)


class ObjectPage(BaseModel):
    total: int
    objects: list[Object]


class CollectionMap(BaseModel):
    object_id: list[int]
    x: list[float]
    y: list[float]
    title: list[str]
    period: list[str]
    material: list[str]
    type: list[str]


class Period(BaseModel):
    name: Text
    start: int
    end: int
    about: Text
    objects: int


class Timeline(BaseModel):
    periods: list[Period]
    without_period: int


class Recognition(BaseModel):
    status: Status
    similarity: float
    predicted: Predicted


class NewPassport(BaseModel):
    object_id: int
    recognition: Recognition | None = None
    photo_b64: str | None = Field(None, max_length=20_000_000)


class Passport(BaseModel):
    passport_id: str
    created: str
    object: Object
    recognition: Recognition | None
    photo_b64: str | None


class Visit(BaseModel):
    passport_ids: list[UUID] = Field(min_length=1, max_length=50)

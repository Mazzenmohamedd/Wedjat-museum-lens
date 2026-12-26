from threading import Lock

import vision
from vision import project_module
from vision.explain import catalog_photo

from .catalog import catalog, get_object, translate

search = project_module("search")
models = Lock()


def check_files():
    _, object_ids = vision.load_index()
    missing = set(object_ids.tolist()) - set(catalog().index)
    if missing:
        raise RuntimeError(f"{len(missing)} indexed objects are not in data/catalog*.parquet, see backend/README.md")


def device():
    return search.load_encoder(search.TEXT_ENCODER).device


def with_details(answer):
    return {**get_object(answer["object_id"]), **answer}


def identify(image):
    with models:
        embedding = vision.embed_image(image)
        found = search.find(embedding, all_photos=True)
        predicted = vision.predict_attributes(embedding)
        point = vision.project_embedding(embedding)
    shared_type = search.shared_type(found)
    return {
        "status": "match" if search.is_sure(found) else "not_sure",
        "top_k": [with_details(answer) for answer in found],
        "shared_type": translate("type", shared_type) if shared_type else None,
        "predicted": {name: {**answer, "label": translate(name, answer["label"])}
                      for name, answer in predicted.items()},
        "map_point": point,
    }


def explain(image, object_id, show):
    photos = [image, catalog_photo(object_id)]
    if show == "visitor":
        photos.reverse()
    with models:
        return vision.explain_match(*photos)


def search_text(text, k):
    with models:
        return [with_details(answer) for answer in search.search_text(text, k, all_photos=True)]


def similar(object_id, k):
    vectors, object_ids = vision.load_index()
    vector = vectors[(object_ids == object_id).argmax()]
    found = search.nearest(vector, vectors, object_ids, k + 1, search.load_groups())
    return [with_details(answer) for answer in found[1:]]

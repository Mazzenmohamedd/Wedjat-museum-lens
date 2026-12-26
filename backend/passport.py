import base64
import io
import json
from datetime import datetime
from html import escape
from pathlib import Path
from uuid import uuid4

import arabic_reshaper
import matplotlib
from bidi.algorithm import get_display
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table

from vision import ROOT, load_image
from vision.explain import catalog_photo

from .catalog import get_object

SAVED = ROOT / "saved" / "passports"
PHOTO_SIZE = 800
WIDTH = 17 * cm
HEADINGS = {"period": "العصر", "material": "الخامة", "type": "النوع"}

FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
pdfmetrics.registerFont(TTFont("DejaVu", FONT))
BODY = ParagraphStyle("body", fontName="DejaVu", fontSize=10, leading=15)
ARABIC = ParagraphStyle("arabic", BODY, alignment=TA_RIGHT)
SMALL = ParagraphStyle("small", BODY, fontSize=8, leading=12, textColor=HexColor("#666666"))
SECTION = ParagraphStyle("section", BODY, fontSize=13, leading=20, spaceBefore=12, spaceAfter=6)
TITLE = ParagraphStyle("title", BODY, fontSize=18, leading=25, spaceAfter=10)


def to_jpeg(image, size=PHOTO_SIZE):
    image.thumbnail((size, size))
    file = io.BytesIO()
    image.save(file, "JPEG", quality=88)
    return file.getvalue()


def clean_photo(photo_b64):
    photo = load_image(base64.b64decode(photo_b64, validate=True))
    return base64.b64encode(to_jpeg(photo)).decode()


def save(passport):
    result = {
        "passport_id": str(uuid4()),
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "object": get_object(passport.object_id),
        "recognition": passport.recognition.model_dump() if passport.recognition else None,
        "photo_b64": clean_photo(passport.photo_b64) if passport.photo_b64 else None,
    }
    SAVED.mkdir(parents=True, exist_ok=True)
    file_of(result["passport_id"]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


def file_of(passport_id):
    return SAVED / f"{passport_id}.json"


def read(passport_id):
    return json.loads(file_of(passport_id).read_text(encoding="utf-8"))


def delete(passport_id):
    file_of(passport_id).unlink()


def english(text, style=BODY):
    return Paragraph(escape(text), style)


def arabic(text):
    return Paragraph(get_display(arabic_reshaper.reshape(text)), ARABIC)


def picture(data):
    image = Image(io.BytesIO(data))
    scale = min(8 * cm / image.imageWidth, 9 * cm / image.imageHeight)
    image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
    return image


def photos(passport):
    pictures = [picture(to_jpeg(load_image(catalog_photo(passport["object"]["object_id"]))))]
    captions = [english("Museum photo", SMALL)]
    if passport["photo_b64"]:
        pictures.append(picture(base64.b64decode(passport["photo_b64"])))
        captions.append(english("Your photo", SMALL))
    style = [("VALIGN", (0, 0), (-1, -1), "BOTTOM")]
    return Table([pictures, captions], colWidths=WIDTH / 2, hAlign="LEFT", style=style)


def details(item):
    rows = [[english(name.capitalize()), english(item[name]["en"]), arabic(item[name]["ar"]), arabic(heading)]
            for name, heading in HEADINGS.items()]
    more = {"Period details": item["period_details"], "Dynasty": item["dynasty"], "Medium": item["medium"],
            "Date": item["date"], "Museum": item["museum"]}
    rows += [[english(name), english(value), "", ""] for name, value in more.items() if value]
    spans = [("SPAN", (1, row), (3, row)) for row in range(len(HEADINGS), len(rows))]
    style = [("LINEBELOW", (0, 0), (-1, -1), 0.5, HexColor("#dddddd")), ("VALIGN", (0, 0), (-1, -1), "TOP"), *spans]
    return Table(rows, colWidths=[3.5 * cm, 5 * cm, 5.5 * cm, 3 * cm], style=style)


def recognition_lines(recognition):
    verdict = "Closest match" if recognition["status"] == "match" else "Not sure, one of the closest objects"
    lines = [f"{verdict} (similarity {recognition['similarity']:.2f})"]
    for name, answer in recognition["predicted"].items():
        word = "" if answer["sure"] else "maybe "
        lines.append(f"{name.capitalize()} from the photo: {word}{answer['label']['en']} ({answer['confidence']:.0%})")
    return [english(line) for line in lines]


def page(passport):
    item = passport["object"]
    parts = [english(item["title"], TITLE), photos(passport), Spacer(1, 10), details(item)]
    if passport["recognition"]:
        parts += [english("Recognition", SECTION), *recognition_lines(passport["recognition"])]
    footer = f"Object {item['object_id']} | {item['source_url']} | saved {passport['created'][:10]}"
    return [*parts, Spacer(1, 12), english(footer, SMALL), PageBreak()]


def to_pdf(passports):
    file = io.BytesIO()
    document = SimpleDocTemplate(file, pagesize=A4, title="Museum Lens passport",
                                 leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    document.build([part for passport in passports for part in page(passport)])
    return file.getvalue()

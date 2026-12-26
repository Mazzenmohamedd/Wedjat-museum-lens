"""Shared widgets."""
import base64
import json
from html import escape
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import api
import visit


def L(en, ar):
    return ar if st.session_state.get("lang") == "ar" else en


def txt(value):
    return value[st.session_state.get("lang", "en")]


def photo(object_id):
    try:
        st.image(api.picture(object_id), width="stretch")
    except api.ApiError:
        st.caption(L("No photo", "لا توجد صورة"))


def grid(objects, key, columns=4):
    """Equal cards: a fixed photo box, a two-line title and two buttons side by side."""
    for start in range(0, len(objects), columns):
        for column, item in zip(st.columns(columns), objects[start:start + columns]):
            object_id = item["object_id"]
            with column.container(border=True):
                try:
                    data = base64.b64encode(api.picture(object_id)).decode()
                    box = f'<img src="data:image/jpeg;base64,{data}">'
                except api.ApiError:
                    box = L("No photo", "لا توجد صورة")
                st.html(f'<div class="tile"><div class="shot">{box}</div><b>{escape(item["title"])}</b>'
                        f'<small>{escape(txt(item["period"]))} · {escape(txt(item["material"]))}</small></div>')
                view, add = st.columns([1, 2])
                if view.button("3D", key=f"3d{key}{object_id}", width="stretch"):
                    open_3d(object_id)
                if add.button(L("Add to passport", "أضف للجواز"), key=f"{key}{object_id}", width="stretch"):
                    save_passport(object_id)


def save_passport(object_id, **extra):
    try:
        saved = api.call("POST", "/passports", json={"object_id": object_id, **extra}).json()
    except api.ApiError as error:
        st.error(str(error))
        return
    st.session_state.passports[object_id] = saved["passport_id"]
    visit.keep()
    st.success(L("Saved to passport", "تم الحفظ في الجواز"))


def card(icon, label, value, note=""):
    st.markdown(f'<div class="card"><i>{icon}</i><div><span>{escape(label)}</span><b>{escape(value)}</b>'
                f'<small>{escape(note)}</small></div></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=100)
def cutout(image):
    """(RGBA texture, thickness map) as PNG: GrabCut removes the background, the outline gives the shape."""
    photo = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    k = 600 / max(photo.shape[:2])
    photo = cv2.resize(photo, None, fx=k, fy=k)
    h, w = photo.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.setRNGSeed(0)
    cv2.grabCut(photo, mask, (int(w * .08), int(h * .04), int(w * .84), int(h * .92)),
                np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_RECT)
    keep = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(keep)
    if count > 1:  # keep the largest piece only
        keep = (labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    if keep.mean() < .03:
        keep = np.ones((h, w), np.uint8)
    ys, xs = np.nonzero(keep)
    crop = slice(max(ys.min() - 8, 0), ys.max() + 9), slice(max(xs.min() - 8, 0), xs.max() + 9)
    photo, keep = photo[crop], keep[crop]
    padded = cv2.copyMakeBorder(keep, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    depth = cv2.GaussianBlur(np.sqrt(distance / max(distance.max(), 1)), (0, 0), 5) * keep
    small = cv2.resize(depth, None, fx=.35, fy=.35)
    rgba = np.dstack([photo, keep * 255])
    return (cv2.imencode(".png", rgba)[1].tobytes(), cv2.imencode(".png", (small * 255).astype(np.uint8))[1].tobytes())


RELIEF = """<style>body{margin:0;background:#0F0D0A;overflow:hidden}canvas{cursor:grab;touch-action:none}</style>
<script type="module">
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';
const load = async src => { const i = new Image(); i.src = 'data:image/png;base64,' + src; await i.decode(); return i; };
const img = await load('__PHOTO__'), dep = await load('__DEPTH__');
const c = document.createElement('canvas'); c.width = dep.width; c.height = dep.height;
const g = c.getContext('2d'); g.drawImage(dep, 0, 0);
const d = g.getImageData(0, 0, dep.width, dep.height).data;
const scale = 3 / Math.max(img.width, img.height), W = img.width*scale, H = img.height*scale;
const geo = new THREE.PlaneGeometry(W, H, dep.width-1, dep.height-1), pos = geo.attributes.position;
for (let i=0;i<pos.count;i++) pos.setZ(i, d[i*4]/255 * Math.min(W, H) * 0.3);
geo.computeVertexNormals();
const map = new THREE.Texture(img); map.colorSpace = THREE.SRGBColorSpace; map.needsUpdate = true;
const mat = new THREE.MeshLambertMaterial({map, alphaTest: 0.5, side: THREE.DoubleSide});
const object = new THREE.Group(), back = new THREE.Mesh(geo, mat); back.scale.z = -1;
object.add(new THREE.Mesh(geo, mat), back);
const ring = new THREE.Mesh(new THREE.TorusGeometry(1.5, 0.025, 12, 90), new THREE.MeshBasicMaterial({color: 0xD4AF37}));
ring.rotation.x = Math.PI/2; ring.position.y = -H/2 - 0.08;
const light = new THREE.DirectionalLight(0xffffff, 1.2); light.position.set(2, 2, 4);
const scene = new THREE.Scene(); scene.add(object, ring, light, new THREE.AmbientLight(0xffffff, 2.2));
const camera = new THREE.PerspectiveCamera(40, innerWidth/innerHeight, 0.1, 100); camera.position.z = 5;
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
let drag = null, turned = null;
const el = renderer.domElement;
el.onpointerdown = e => { drag = e.clientX; turned = object.rotation.y; el.setPointerCapture(e.pointerId); };
el.onpointerup = () => drag = null;
el.onpointermove = e => { if (drag !== null) { object.rotation.y += (e.clientX-drag)*0.01; drag = e.clientX; } };
el.onwheel = e => { e.preventDefault(); camera.position.z = Math.min(9, Math.max(2.5, camera.position.z + e.deltaY*0.004)); };
renderer.setAnimationLoop(t => { if (turned === null) object.rotation.y = Math.sin(t/1800)*0.6; renderer.render(scene, camera); });
</script>"""


def relief(image):
    texture, depth = (base64.b64encode(part).decode() for part in cutout(image))
    st.iframe(RELIEF.replace("__PHOTO__", texture).replace("__DEPTH__", depth), height=460)
    st.caption(L("Approximate 3D from one photo. Drag to turn it.", "مجسم تقريبي من صورة واحدة. اسحبي لتدويره."))


@st.dialog("3D", width="large")
def open_3d(object_id):
    try:
        relief(api.picture(object_id, 700))
    except api.ApiError as error:
        st.error(str(error))


@st.cache_data
def backdrops():
    """(data, credit) of the photos behind page banners: yours first, then the credited demo photos."""
    root = Path(__file__).resolve().parents[1]
    found = [(p, "") for p in sorted((root / "frontend/assets/home").glob("*"))
             if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
    index = root / "backend/demo/index.json"
    if index.is_file():
        for item in json.loads(index.read_text(encoding="utf-8")):
            found.append((root / "backend" / item["photo"].lstrip("/"), f'{item["author"]}, {item["license"]}'))
    return [(base64.b64encode(p.read_bytes()).decode(), credit) for p, credit in found[:6]]


def banner(number, glyph, en, ar, sub_en, sub_ar):
    """The golden page header, in the style of the home page."""
    shots = backdrops()
    data, credit = shots[number % len(shots)] if shots else ("", "")
    st.html(f'<div class="banner"><div class="bg" style="background-image:url(data:image/jpeg;base64,{data})"></div>'
            f'<i>{glyph}</i><h1>{L(en, ar)}</h1><p>{L(sub_en, sub_ar)}</p><small>{escape(credit)}</small></div>')

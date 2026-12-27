from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from PIL import Image, ImageOps

from cropper import MIN_SCORE, cut

FOLDER = Path(__file__).resolve().parents[1] / "checkpoints" / "onnx"
THREADS = 2
YOLO_SIZE = 416
GRAY = (128, 128, 128)
MAX_TOKENS = 64
PAD_TOKEN = 1
MODELS = {
    "siglip": ("siglip_photo", 224, ((0.5,) * 3, (0.5,) * 3)),
    "dinov3-base": ("dinov3", 256, ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))),
}


def open_model(name):
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.enable_cpu_mem_arena = False
    return onnxruntime.InferenceSession(FOLDER / f"{name}.onnx", options, providers=["CPUExecutionProvider"])


def run(model, values):
    return model.run(None, {model.get_inputs()[0].name: values})[0]


def normalize(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


class OnnxCropper:
    def __init__(self):
        self.model = open_model("yolo")

    def find(self, images):
        return [self.find_one(np.asarray(image)) for image in images]

    def find_one(self, photo):
        height, width = photo.shape[:2]
        scale = min(YOLO_SIZE / height, YOLO_SIZE / width)
        new_width, new_height = round(width * scale), round(height * scale)
        left, top = round((YOLO_SIZE - new_width) / 2 - 0.1), round((YOLO_SIZE - new_height) / 2 - 0.1)
        square = np.full((YOLO_SIZE, YOLO_SIZE, 3), 114, np.uint8)
        square[top:top + new_height, left:left + new_width] = cv2.resize(photo, (new_width, new_height))

        boxes = run(self.model, square.transpose(2, 0, 1)[None].astype(np.float32) / 255)[0]
        x, y, box_width, box_height, score = boxes[:5, boxes[4].argmax()]
        if score < MIN_SCORE:
            return None
        corners = np.array([x - box_width / 2, y - box_height / 2, x + box_width / 2, y + box_height / 2])
        return ((corners - [left, top, left, top]) / scale).clip(0, [width, height, width, height]).tolist()

    def crop(self, image):
        return cut(image, self.find([image])[0])


class OnnxEncoder:
    device = "cpu"

    def __init__(self, name):
        file, self.size, colors = MODELS[name]
        self.name = name
        self.mean, self.std = np.array(colors, np.float32)
        self.model = open_model(file)
        self.text_model = None

    def prepare(self, image):
        image = ImageOps.pad(image.convert("RGB"), (self.size, self.size), Image.Resampling.BICUBIC, color=GRAY)
        pixels = (np.asarray(image, np.float32) / 255 - self.mean) / self.std
        return pixels.transpose(2, 0, 1)

    def encode_images(self, images):
        output = run(self.model, np.stack([self.prepare(image) for image in images]))
        return normalize(output[:, 0] if self.name == "dinov3-base" else output)

    def patches(self, image):
        tokens = run(self.model, self.prepare(image)[None])[0]
        side = int(len(tokens) ** 0.5)
        return normalize(tokens[-side * side:])

    def encode_text(self, texts):
        if self.text_model is None:
            from tokenizers import Tokenizer
            self.tokenizer = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
            self.tokenizer.enable_truncation(MAX_TOKENS)
            self.tokenizer.enable_padding(length=MAX_TOKENS, pad_id=PAD_TOKEN)
            self.text_model = open_model("siglip_text")
        tokens = self.tokenizer.encode_batch([text.lower() for text in texts])
        return normalize(run(self.text_model, np.array([token.ids for token in tokens], np.int64)))

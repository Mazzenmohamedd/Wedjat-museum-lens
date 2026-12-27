import shutil
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

from encoders import MAX_TOKENS, Encoder, as_tensor

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
FOLDER = CHECKPOINTS / "onnx"
OPSET = 18


class Photo(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return as_tensor(self.model.get_image_features(pixel_values=pixels))


class Text(Photo):
    def forward(self, tokens):
        return as_tensor(self.model.get_text_features(input_ids=tokens))


class Patches(Photo):
    def forward(self, pixels):
        return self.model.forward_features(pixels)


def export(model, example, name):
    torch.onnx.export(model.eval(), (example,), FOLDER / f"{name}.onnx", input_names=["input"],
                      output_names=["output"], dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                      opset_version=OPSET, dynamo=False)
    print(f"saved {name}.onnx", flush=True)


def compress(name):
    file, small = FOLDER / f"{name}.onnx", FOLDER / f"{name}_int8.onnx"
    quantize_dynamic(file, small, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True, reduce_range=True,
                     weight_type=QuantType.QInt8)
    small.replace(file)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    siglip, dinov3 = Encoder("siglip"), Encoder("dinov3-base")
    with torch.inference_mode():
        export(Photo(siglip.model.cpu()), torch.rand(2, 3, siglip.size, siglip.size), "siglip_photo")
        export(Text(siglip.model.cpu()), torch.ones(2, MAX_TOKENS, dtype=torch.int64), "siglip_text")
        export(Patches(dinov3.model.cpu()), torch.rand(2, 3, dinov3.size, dinov3.size), "dinov3")
    compress("siglip_photo")
    shutil.move(YOLO(CHECKPOINTS / "yolo.pt").export(format="onnx", opset=OPSET, simplify=False), FOLDER / "yolo.onnx")
    shutil.copy(Path(siglip.source) / "tokenizer.json", FOLDER / "tokenizer.json")


if __name__ == "__main__":
    main()

"""Convert BEN3 to the ONNX model used by the web app.

Needs torch, transformers, onnx, onnxruntime and onnxscript, plus a clone of
https://github.com/PramaLLC/BEN3 and its ben3.pth weights.

    python scripts/export-ben3.py BEN3/src ben3.pth out-dir

Writes ben3-512.onnx (float32) and ben3-512-int8.onnx (8-bit matrix weights).
The model takes a [1, 3, 512, 512] RGB image scaled 0..1 and returns a
[1, 1, 512, 512] foreground probability mask.
"""

import sys
from pathlib import Path

import torch

SIZE = 512

src, weights, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, src)
from ben3 import BEN3  # noqa: E402

_load = torch.load


def load(*args, **kwargs):
    # Current transformers nests the encoder layers under ".model".
    state = _load(*args, **kwargs)
    return {
        ("encoder.model." + key[len("encoder."):] if key.startswith("encoder.layer.") else key): value
        for key, value in state.items()
    }


torch.load = load
model = BEN3(weights, image_size=SIZE, device="cpu").model.eval()


class Wrapped(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        masks, scores = self.inner((x - self.mean) / self.std)
        masks = torch.sigmoid(masks)
        best = scores.argmax(dim=1)
        return masks[torch.arange(masks.shape[0]), best].unsqueeze(1)


out.mkdir(parents=True, exist_ok=True)
full = out / f"ben3-{SIZE}.onnx"
with torch.no_grad():
    torch.onnx.export(
        Wrapped(model).eval(),
        torch.rand(1, 3, SIZE, SIZE),
        str(full),
        input_names=["image"],
        output_names=["mask"],
        opset_version=17,
        dynamo=False,
    )

from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

quantize_dynamic(
    str(full),
    str(out / f"ben3-{SIZE}-int8.onnx"),
    weight_type=QuantType.QUInt8,
    op_types_to_quantize=["MatMul"],
)
print("wrote", *sorted(p.name for p in out.glob("*.onnx")))

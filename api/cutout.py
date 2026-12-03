"""Background removal with BEN3 in Python.

The mask handling matches segment.js and subject.js, so the same settings give
the same kind of result here as on the web page.
"""

import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

SIZE = 512
MAX_SIDE = 4096
MODEL_URL = (
    "https://github.com/nmadd57/background-remove/releases/download/"
    "models-v1/ben3-512-int8.onnx"
)
LICENCE_URL = MODEL_URL.rsplit("/", 1)[0] + "/DINOV3-LICENSE.txt"
MODEL_SHA256 = "9f49488e9309d83b9900262e6a3729eba871a8aba285acfdde58a08b016b4ef4"


# --- masks -----------------------------------------------------------------


def label_components(mask, threshold=0.15, min_share=0.001):
    """Split a mask into connected regions, ignoring specks.

    Returns labels (0 = none, else a region number from 1, in reading order)
    and the list of areas, whose first entry is unused.
    """
    found, count = ndimage.label(mask > threshold)
    sizes = np.bincount(found.ravel(), minlength=count + 1)
    smallest = max(1, round(mask.size * min_share))
    kept = [i for i in range(1, count + 1) if sizes[i] >= smallest]
    renumber = np.zeros(count + 1, dtype=np.int32)
    renumber[kept] = np.arange(1, len(kept) + 1)
    return renumber[found], [0] + [int(sizes[i]) for i in kept]


def largest(areas):
    """The region with the most pixels, or 0 when there are none."""
    return max(range(1, len(areas)), key=areas.__getitem__, default=0)


def pick_region(labels, x, y, radius=12):
    """The region at (x, y) in mask pixels, or the nearest within radius."""
    x, y = round(x), round(y)
    height, width = labels.shape
    top, left = max(0, y - radius), max(0, x - radius)
    window = labels[top : min(height, y + radius + 1), left : min(width, x + radius + 1)]
    ys, xs = np.nonzero(window)
    if not len(ys):
        return 0
    nearest = np.argmin((xs + left - x) ** 2 + (ys + top - y) ** 2)
    return int(window[ys[nearest], xs[nearest]])


def selected_mask(mask, labels, selected):
    """The mask with every region outside `selected` cleared."""
    return np.where(np.isin(labels, list(selected)) & (labels > 0), mask, 0)


def _fill_holes(mask, max_share):
    labels, areas = label_components(np.where(mask > 0.5, 0.0, 1.0), 0.5, 0)
    edges = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    open_to_edge = set(edges.tolist())
    limit = max_share * mask.size
    fill = [i for i in range(1, len(areas)) if i not in open_to_edge and areas[i] <= limit]
    mask[np.isin(labels, fill)] = 1


def _drop_specks(mask, fraction):
    labels, areas = label_components(mask, 0.15, 0)
    big = areas[largest(areas)]
    drop = [i for i in range(1, len(areas)) if areas[i] < fraction * big]
    mask[np.isin(labels, drop)] = 0


def clean_mask(mask, holes=0.0, specks=0.0, grow=0):
    """Fill small holes, drop separate specks, then grow or shrink the mask."""
    out = np.array(mask, dtype=np.float32)
    if holes > 0:
        _fill_holes(out, holes)
    if specks > 0:
        _drop_specks(out, specks)
    if grow:
        spread = ndimage.maximum_filter if grow > 0 else ndimage.minimum_filter
        out = spread(out, size=2 * abs(grow) + 1, mode="nearest")
    return out


# --- pictures --------------------------------------------------------------


def prepare(image):
    """Apply the camera rotation, convert to RGBA and limit the size."""
    image = ImageOps.exif_transpose(image).convert("RGBA")
    scale = MAX_SIDE / max(image.size)
    if scale < 1:
        size = tuple(max(1, round(side * scale)) for side in image.size)
        image = image.resize(size, Image.LANCZOS)
    return image


def to_input(image):
    """The model's input: 1 x 3 x SIZE x SIZE floats, 0..1, on white."""
    flat = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    small = flat.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    pixels = np.asarray(small, dtype=np.float32) / 255
    return pixels.transpose(2, 0, 1)[None]


def scaled_alpha(mask, size, cutoff=0.5):
    """The mask as a grey image of `size`, with its edge sharpened."""
    low = cutoff - 0.35
    sharp = np.clip((mask - low) / 0.7, 0, 1)
    grey = Image.fromarray(np.rint(sharp * 255).astype(np.uint8))
    return grey.resize(size, Image.BILINEAR)


def apply_mask(image, mask, cutoff=0.5):
    """A copy of the RGBA image with the background made transparent."""
    alpha = np.asarray(scaled_alpha(mask, image.size, cutoff), dtype=np.uint16)
    pixels = np.array(image)
    pixels[..., 3] = (pixels[..., 3] * alpha + 127) // 255
    return Image.fromarray(pixels)


# --- the model -------------------------------------------------------------


def _sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch_model():
    """Path of the model file, downloading it on first use.

    BG_MODEL names an existing file to use instead. BG_MODEL_DIR says where
    the download is kept.
    """
    if os.environ.get("BG_MODEL"):
        return Path(os.environ["BG_MODEL"])
    folder = Path(os.environ.get("BG_MODEL_DIR") or Path.home() / ".cache/background-remove")
    path = folder / "ben3-512-int8.onnx"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    # The model may only be passed on together with its licence.
    urllib.request.urlretrieve(LICENCE_URL, folder / "DINOV3-LICENSE.txt")
    partial = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, partial)
    if _sha256(partial) != MODEL_SHA256:
        partial.unlink()
        raise RuntimeError("The downloaded model is damaged; try again")
    partial.replace(path)
    return path


def load_predictor():
    """A function giving the SIZE x SIZE foreground mask of an RGBA image."""
    import onnxruntime

    session = onnxruntime.InferenceSession(
        str(fetch_model()), providers=["CPUExecutionProvider"]
    )
    name = session.get_inputs()[0].name

    def predict(image):
        return session.run(None, {name: to_input(image)})[0].reshape(SIZE, SIZE)

    return predict

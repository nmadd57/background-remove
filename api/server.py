"""HTTP API for background removal.

    python api/server.py            # http://127.0.0.1:8080, docs at /docs

Environment: BG_HOST, BG_PORT, BG_API_KEY (require it as a bearer token),
BG_MAX_BYTES (largest upload), BG_MODEL and BG_MODEL_DIR (see cutout.py).
"""

import asyncio
import io
import os
import secrets
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

import cutout

MAX_BYTES = int(os.environ.get("BG_MAX_BYTES", 25 * 1024 * 1024))
MAX_PIXELS = 50_000_000

# One picture at a time: the model already uses every core, and this keeps
# memory use bounded.
_working = asyncio.Lock()

# The request body, described by hand because it is read from the request.
_BODY = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["image"],
                    "properties": {"image": {"type": "string", "format": "binary"}},
                }
            },
            "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
        },
    }
}


@asynccontextmanager
async def lifespan(app):
    if not hasattr(app.state, "predict"):
        app.state.predict = await run_in_threadpool(cutout.load_predictor)
    yield


app = FastAPI(title="Background remove", version="1.0.0", lifespan=lifespan)
_bearer = HTTPBearer(auto_error=False)


def authorise(
    given: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
):
    key = os.environ.get("BG_API_KEY")
    if key and not (
        given and secrets.compare_digest(given.credentials.encode(), key.encode())
    ):
        raise HTTPException(401, "Missing or wrong API key", {"WWW-Authenticate": "Bearer"})


async def read_image(request: Request):
    """The uploaded picture, sent as the body or as the form field `image`."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, f"The upload is over {MAX_BYTES} bytes")
    data = bytes(body)
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        request._body = data  # let the form parser read what was already received
        async with request.form() as form:
            field = form.get("image")
            if not isinstance(field, UploadFile):
                raise HTTPException(400, "Send the picture in a file field named image")
            data = await field.read()
    if not data:
        raise HTTPException(400, "No picture was sent")
    return data


def open_image(data):
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, f"The picture is over {MAX_PIXELS} pixels")
        return cutout.prepare(image)
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "The picture has too many pixels") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise HTTPException(415, "That is not a readable picture") from error


def analyse(data):
    image = open_image(data)
    mask = app.state.predict(image)
    labels, areas = cutout.label_components(mask)
    return image, mask, labels, areas


def choose(subjects, points, image, labels, areas):
    """The region numbers to keep."""
    every = set(range(1, len(areas)))
    if points:
        if subjects is not None:
            raise HTTPException(400, "Use either subjects or at, not both")
        chosen = set()
        for point in points:
            try:
                x, y = (float(part) for part in point.split(","))
                if not (0 <= x <= image.width and 0 <= y <= image.height):
                    raise ValueError
            except ValueError as error:
                raise HTTPException(400, f"at={point} is not x,y inside the picture") from error
            region = cutout.pick_region(
                labels, x / image.width * cutout.SIZE, y / image.height * cutout.SIZE
            )
            if not region:
                raise HTTPException(400, f"There is no subject at {point}")
            chosen.add(region)
        return chosen
    if subjects in (None, "all"):
        return every
    if subjects == "largest":
        return {cutout.largest(areas)}
    try:
        chosen = {int(part) for part in subjects.split(",")}
    except ValueError as error:
        raise HTTPException(400, "subjects must be all, largest or numbers like 1,3") from error
    if not chosen <= every:
        raise HTTPException(400, f"This picture has subjects 1 to {len(every)}")
    return chosen


def describe(data):
    image, _, labels, areas = analyse(data)
    found = []
    for number in range(1, len(areas)):
        ys, xs = (labels == number).nonzero()
        sx, sy = image.width / cutout.SIZE, image.height / cutout.SIZE
        found.append(
            {
                "id": number,
                "share": round(areas[number] / labels.size, 4),
                "box": [
                    int(xs.min() * sx),
                    int(ys.min() * sy),
                    min(image.width, round((xs.max() + 1) * sx)),
                    min(image.height, round((ys.max() + 1) * sy)),
                ],
            }
        )
    return {"width": image.width, "height": image.height, "subjects": found}


def remove(data, subjects, points, output, cutoff, specks, holes, grow):
    image, mask, labels, areas = analyse(data)
    if len(areas) == 1:
        raise HTTPException(422, "No subject was found in this picture")
    chosen = choose(subjects, points, image, labels, areas)
    kept = cutout.clean_mask(
        cutout.selected_mask(mask, labels, chosen), holes=holes, specks=specks, grow=grow
    )
    if output == "mask":
        result = cutout.scaled_alpha(kept, image.size, cutoff)
    else:
        result = cutout.apply_mask(image, kept, cutoff)
    png = io.BytesIO()
    result.save(png, "PNG")
    headers = {
        "X-Subjects": str(len(areas) - 1),
        "X-Kept": ",".join(map(str, sorted(chosen))),
    }
    return Response(png.getvalue(), media_type="image/png", headers=headers)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/subjects", dependencies=[Depends(authorise)], openapi_extra=_BODY)
async def subjects_route(request: Request):
    """List the subjects found, with their numbers and bounding boxes."""
    data = await read_image(request)
    async with _working:
        return await run_in_threadpool(describe, data)


@app.post(
    "/v1/remove",
    dependencies=[Depends(authorise)],
    openapi_extra=_BODY,
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
async def remove_route(
    request: Request,
    subjects: Annotated[str | None, Query(description="all (default), largest, or 1,3")] = None,
    at: Annotated[list[str] | None, Query(description="Keep the subject at x,y; repeatable")] = None,
    output: Literal["cutout", "mask"] = "cutout",
    cutoff: Annotated[float, Query(ge=0.2, le=0.8, description="Edge cutoff")] = 0.5,
    specks: Annotated[float, Query(ge=0, le=0.2, description="Drop bits smaller than this share of the largest subject")] = 0,
    holes: Annotated[float, Query(ge=0, le=0.05, description="Fill holes up to this share of the picture")] = 0,
    grow: Annotated[int, Query(ge=-8, le=8, description="Grow or shrink, in 1/512ths of the picture")] = 0,
):
    """Return the picture as a PNG with its background removed."""
    data = await read_image(request)
    async with _working:
        return await run_in_threadpool(
            remove, data, subjects, at, output, cutoff, specks, holes, grow
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("BG_HOST", "127.0.0.1"), port=int(os.environ.get("BG_PORT", 8080)))

"""The HTTP API, with a stand-in for the model."""

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "api"))

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("fastapi")
pytest.importorskip("multipart")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

import cutout  # noqa: E402
import server  # noqa: E402


def two_subjects(image):
    mask = np.zeros((512, 512), np.float32)
    mask[50:150, 50:150] = 1  # subject 1
    mask[200:450, 250:480] = 1  # subject 2, the largest
    return mask


def png(size=(1024, 512)):
    out = io.BytesIO()
    Image.new("RGB", size, "red").save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("BG_API_KEY", raising=False)
    server.app.state.predict = two_subjects
    with TestClient(server.app) as test_client:
        yield test_client


def alpha_at(response, x, y):
    return Image.open(io.BytesIO(response.content)).getpixel((x, y))[3]


def test_removes_background_from_body_or_form(client):
    for sent in ({"content": png()}, {"files": {"image": ("a.png", png())}}):
        response = client.post("/v1/remove", **sent)
        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "image/png"
        assert response.headers["x-kept"] == "1,2"
        assert alpha_at(response, 200, 100) == 255
        assert alpha_at(response, 700, 300) == 255
        assert alpha_at(response, 5, 5) == 0


@pytest.mark.parametrize("query", ["subjects=largest", "subjects=2", "at=700,300"])
def test_chooses_a_subject(client, query):
    response = client.post(f"/v1/remove?{query}", content=png())
    assert response.headers["x-kept"] == "2"
    assert alpha_at(response, 200, 100) == 0
    assert alpha_at(response, 700, 300) == 255


def test_lists_subjects(client):
    found = client.post("/v1/subjects", content=png()).json()
    assert (found["width"], found["height"]) == (1024, 512)
    assert [s["id"] for s in found["subjects"]] == [1, 2]
    assert found["subjects"][0]["box"] == [100, 50, 300, 150]


def test_mask_output(client):
    response = client.post("/v1/remove?output=mask", content=png())
    image = Image.open(io.BytesIO(response.content))
    assert (image.mode, image.size, image.getpixel((200, 100))) == ("L", (1024, 512), 255)


@pytest.mark.parametrize(
    "query,status",
    [
        ("subjects=3", 400),
        ("subjects=x", 400),
        ("at=5,5", 400),
        ("at=nan,1", 400),
        ("at=1", 400),
        ("at=700,300&subjects=all", 400),
        ("cutoff=2", 422),
        ("grow=99", 422),
    ],
)
def test_rejects_bad_settings(client, query, status):
    assert client.post(f"/v1/remove?{query}", content=png()).status_code == status


def test_rejects_bad_uploads(client, monkeypatch):
    assert client.post("/v1/remove", content=b"hello").status_code == 415
    assert client.post("/v1/remove", content=b"").status_code == 400
    assert client.post("/v1/remove", files={"other": ("a", b"x")}).status_code == 400
    monkeypatch.setattr(server, "MAX_BYTES", 100)
    assert client.post("/v1/remove", content=png()).status_code == 413


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("BG_API_KEY", "secret")
    assert client.post("/v1/remove", content=png()).status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert client.post("/v1/subjects", content=png(), headers=wrong).status_code == 401
    right = {"Authorization": "Bearer secret"}
    assert client.post("/v1/remove", content=png(), headers=right).status_code == 200
    assert client.get("/health").status_code == 200


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_cleaning_matches_the_page(tmp_path):
    """clean_mask and label_components give what subject.js gives."""
    random = np.random.default_rng(1)
    mask = (random.random((64, 64)) > 0.35).astype(np.float32)
    mask.tofile(tmp_path / "in")
    settings = {"holes": 0.01, "specks": 0.05, "grow": 1}
    script = f"""(async () => {{
      const fs = require('fs');
      const s = await import('data:text/javascript;base64,' + fs.readFileSync({str(ROOT / "subject.js")!r}).toString('base64'));
      const raw = fs.readFileSync({str(tmp_path / "in")!r});
      const mask = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
      const cleaned = s.cleanMask(mask, 64, {json.dumps(settings)});
      const found = s.labelComponents(mask, 64);
      console.log(JSON.stringify([Array.from(cleaned), Array.from(found.labels), found.areas]));
    }})()"""
    out = subprocess.run(["node", "-e", script], check=True, capture_output=True, text=True)
    cleaned, labels, areas = json.loads(out.stdout)
    assert np.array_equal(cutout.clean_mask(mask, **settings).ravel(), cleaned)
    ours, our_areas = cutout.label_components(mask)
    assert np.array_equal(ours.ravel(), labels)
    assert our_areas == areas

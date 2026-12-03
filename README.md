# Background remove

Cuts the background out of any picture with [BEN3](https://github.com/PramaLLC/BEN3).
The web page runs entirely in the browser, so nothing is uploaded. For scripts
and other programs there is an [HTTP API](#api) that you run yourself.

- `background-remove.html`: a page where you pick, drop or paste a picture,
  click the subjects to keep or drop (all are kept to start with), clean up the result (remove specks, fill small holes, tighten or loosen
  the edge, shrink or grow the cut-out, or paint with an Erase and Restore
  brush), and download a transparent PNG. Live at
  [sticker.build/background-remove](https://sticker.build/background-remove).
- `segment.js`: loads the model with onnxruntime-web (WebGPU, falling back to
  CPU), caches it in the browser, and turns a picture into a foreground mask.
- `subject.js`: splits a mask into separate subjects so some can be dropped, and
  cleans masks up (specks, holes, shrink and grow).
- `api/`: the HTTP API.
- `scripts/export-ben3.py`: converts BEN3 to the ONNX model the page uses.

This repository is a submodule of
[sticker-printer](https://github.com/nmadd57/sticker-printer), whose Pages
deploy publishes these files and the model.

## Using it

Serve the files over HTTP next to each other and open `background-remove.html`.
By default the model is fetched from `https://sticker.build/models/ben3-512-int8.onnx`.
Set `window.BEN3_MODEL_URL` before loading `segment.js` to use another copy, and
`window.BEN3_PROVIDERS = ["wasm"]` to force the CPU.

The first use downloads about 200 MB, which the browser keeps. With WebGPU it
takes a few seconds; on a CPU it takes around half a minute, longer on a phone.

## API

The hosted site only serves files, so the API is a small server you run on your
own machine, in Docker:

    docker build -t background-remove api
    docker run -d -p 127.0.0.1:8080:8080 -v background-remove-models:/models background-remove

or directly, with Python 3.11 or newer:

    pip install -r api/requirements.txt
    python api/server.py

The first start downloads the model (about 200 MB). It runs on the CPU, needs
about 1.2 GB of memory and handles one picture at a time. On a 12-thread
desktop a picture takes just over a second.

    # cut out every subject
    curl --data-binary @photo.jpg http://127.0.0.1:8080/v1/remove -o cutout.png

    # as a form upload, keeping only the largest subject
    curl -F image=@photo.jpg "http://127.0.0.1:8080/v1/remove?subjects=largest" -o cutout.png

    # list the subjects, then keep some of them
    curl --data-binary @photo.jpg http://127.0.0.1:8080/v1/subjects
    curl --data-binary @photo.jpg "http://127.0.0.1:8080/v1/remove?subjects=1,3" -o cutout.png

`POST /v1/subjects` returns the picture's size and, for each subject, its `id`,
its `share` of the picture and its `box` (`[left, top, right, bottom]` in
pixels).

`POST /v1/remove` returns a PNG. All its settings are optional:

| Setting | Values | Meaning |
| --- | --- | --- |
| `subjects` | `all` (default), `largest`, `1,3` | Which subjects to keep |
| `at` | `x,y`, repeatable | Keep the subject at this pixel, instead of `subjects` |
| `output` | `cutout` (default), `mask` | Transparent picture, or the grey mask alone |
| `cutoff` | 0.2 to 0.8, default 0.5 | Higher trims soft edges more |
| `specks` | 0 to 0.2 | Drop bits smaller than this share of the largest subject |
| `holes` | 0 to 0.05 | Fill holes up to this share of the picture |
| `grow` | -8 to 8 | Shrink or grow the cut-out, in 1/512ths of the picture |

The `X-Subjects` and `X-Kept` response headers say how many subjects were found
and which were kept. Errors are JSON with a `detail` message: 400 for a bad
choice, 401 for a wrong key, 413 for too large, 415 for an unreadable file, 422
for a bad setting or when no subject is found. Pictures are returned at their
own size, up to 4096 px on the longest side. Interactive documentation is at
`/docs`.

| Environment | Default | Meaning |
| --- | --- | --- |
| `BG_API_KEY` | none | Require `Authorization: Bearer <key>` |
| `BG_HOST`, `BG_PORT` | `127.0.0.1`, `8080` (Docker listens on all addresses) | Where to listen |
| `BG_MAX_BYTES` | 26214400 | Largest upload |
| `BG_MODEL_DIR` | `~/.cache/background-remove` (`/models` in Docker) | Where the model is kept |
| `BG_MODEL` | none | Use this model file instead of downloading |

Set `BG_API_KEY` before letting other machines reach it, and put it behind a
reverse proxy with HTTPS if it leaves your network. Web pages on other origins
cannot call it, as it sends no CORS headers.

## The model

BEN3 is by Prama LLC (MIT licence, subject to third-party terms). It is built
on Meta's DINOv3, whose weights are inside the model file and are covered by the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license).
The converted model is attached to this repository's `models-v1` release,
together with `DINOV3-LICENSE.txt`, which must stay with it.

Convert it yourself (needs torch, transformers, onnx, onnxruntime and onnxscript):

    git clone https://github.com/PramaLLC/BEN3
    python scripts/export-ben3.py BEN3/src ben3.pth out

It writes a float32 model and an int8 one (8-bit matrix weights, 198 MB). The
int8 model is slightly softer on fine edges such as foliage.

## Tests

    pytest

Needs Node.js. They cover splitting masks into subjects and cleaning them up.
With `api/requirements.txt` and `httpx` installed they also cover the API (with
a stand-in for the model) and check that it cleans masks the same way as the
page.

## License

MIT. See [LICENSE](LICENSE). The BEN3 model file is covered by the licences
above, not by this repository's licence.

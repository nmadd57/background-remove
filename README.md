# Background remove

Cuts the background out of any picture with [BEN3](https://github.com/PramaLLC/BEN3),
running entirely in the browser. Nothing is uploaded.

- `background-remove.html`: a page where you pick, drop or paste a picture,
  choose between picking the subject automatically or clicking the subjects to
  keep, clean up the result (remove specks, fill small holes, tighten or loosen
  the edge, shrink or grow the cut-out, or paint with an Erase and Restore
  brush), and download a transparent PNG. Live at
  [sticker.build/background-remove](https://sticker.build/background-remove).
- `segment.js`: loads the model with onnxruntime-web (WebGPU, falling back to
  CPU), caches it in the browser, and turns a picture into a foreground mask.
- `subject.js`: splits a mask into separate subjects so some can be dropped, and
  cleans masks up (specks, holes, shrink and grow).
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

## License

MIT. See [LICENSE](LICENSE). The BEN3 model file is covered by the licences
above, not by this repository's licence.

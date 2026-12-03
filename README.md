# Background remove

Cuts the background out of any picture with [BEN3](https://github.com/PramaLLC/BEN3),
running entirely in the browser. Nothing is uploaded.

- `background-remove.html`: a page where you pick, drop or paste a picture,
  click the subjects to keep or drop (all are kept to start with), clean up the result (remove specks, fill small holes, tighten or loosen
  the edge, shrink or grow the cut-out, or paint with an Erase and Restore
  brush), and download a transparent PNG. Live at
  [sticker.build/background-remove](https://sticker.build/background-remove).
- `segment.js`: loads the model with onnxruntime-web (WebGPU, falling back to
  CPU), caches it in the browser, and turns a picture into a foreground mask.
- `api.js`: the [API](#api) for other programs.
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

## API

`api.js` lets other pages and scripts use the remover. It runs in the browser
that imports it, so there is no server and nothing is uploaded.

```html
<script type="module">
  import { removeBackground, findSubjects } from "https://sticker.build/api.js";

  const file = await (await fetch("photo.jpg")).blob();

  // Cut out every subject; blob is a transparent PNG.
  const { blob } = await removeBackground(file);

  // Or list the subjects first, then keep some of them.
  const { subjects } = await findSubjects(file);
  const some = await removeBackground(file, { subjects: [subjects[0].id], specks: 0.05 });
</script>
```

The picture can be a `File` or `Blob`, a URL (another site's must allow
cross-origin requests), or an image, canvas, `ImageBitmap` or `ImageData`.

`findSubjects(picture, { onProgress })` resolves to `{ width, height, subjects }`,
where each subject has an `id`, its `share` of the picture and its `box`
(`[left, top, right, bottom]` in pixels).

`removeBackground(picture, options)` resolves to
`{ blob, canvas, width, height, subjects, kept }`. All options may be left out:

| Option | Values | Meaning |
| --- | --- | --- |
| `subjects` | `"all"` (default), `"largest"`, `[1, 3]` | Which subjects to keep |
| `at` | `[[x, y], ...]` | Keep the subjects at these pixels, instead of `subjects` |
| `output` | `"cutout"` (default), `"mask"` | Transparent picture, or the grey mask alone |
| `cutoff` | 0.2 to 0.8, default 0.5 | Higher trims soft edges more |
| `specks` | 0 to 0.2 | Drop bits smaller than this share of the largest subject |
| `holes` | 0 to 0.05 | Fill holes up to this share of the picture |
| `grow` | -8 to 8 | Shrink or grow the cut-out, in 1/512ths of the picture |
| `onProgress` | `(stage, fraction)` | `"download"` (0 to 1), `"prepare"`, then `"run"` |

Bad options throw a `RangeError`, and a picture with no subject throws an
`Error`. Results are at the picture's own size, up to 4096 px on the longest
side. `loadModel(onProgress)` fetches the model ahead of time. Each site that
imports the API downloads its own copy of the model (about 200 MB).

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

Needs Node.js. They cover splitting masks into subjects, choosing them and cleaning them up.

## License

MIT. See [LICENSE](LICENSE). The BEN3 model file is covered by the licences
above, not by this repository's licence.

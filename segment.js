// AI background removal with BEN3, run in the browser (nothing is uploaded).
//
// The model is BEN3 (https://github.com/PramaLLC/BEN3) converted to ONNX at
// 512 px with its matrix weights stored as 8-bit; see scripts/export-ben3.py.
// It downloads once and is kept in the browser's cache.

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
const MODEL_URL = "https://sticker.build/models/ben3-512-int8.onnx";
// Size of the file above once decoded. The server compresses it in transit, so
// content-length is the compressed size and cannot be compared with this.
const MODEL_BYTES = 198306188;
const CACHE_NAME = "sticker-build-models";
export const SIZE = 512;

let sessionPromise = null;
// The session runs one picture at a time.
let running = Promise.resolve();

export const modelUrl = () => globalThis.BEN3_MODEL_URL || MODEL_URL;

// Fetch the model, reporting progress as a 0..1 fraction. Kept in the Cache API
// so later visits do not download it again.
async function download(url, onProgress, expected = 0) {
  const cache = "caches" in globalThis ? await caches.open(CACHE_NAME) : null;
  const hit = cache && (await cache.match(url));
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Model download failed (${response.status})`);
  const reader = response.body.getReader();
  const parts = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    if (expected) onProgress?.(Math.min(1, received / expected));
  }
  if (expected && received !== expected) throw new Error("Model download was cut short");
  const bytes = new Uint8Array(received);
  let at = 0;
  for (const part of parts) {
    bytes.set(part, at);
    at += part.length;
  }
  // Cache only a complete download; failing to cache is not an error.
  try { await cache?.put(url, new Response(bytes)); } catch { /* storage full */ }
  return bytes;
}

async function createSession(onProgress) {
  const [ort, bytes] = await Promise.all([import(ORT_URL), download(modelUrl(), onProgress, globalThis.BEN3_MODEL_URL ? 0 : MODEL_BYTES)]);
  const orders = globalThis.BEN3_PROVIDERS ? [globalThis.BEN3_PROVIDERS] : [["webgpu", "wasm"], ["wasm"]];
  for (const providers of orders) {
    try {
      const session = await ort.InferenceSession.create(bytes, { executionProviders: providers });
      return { ort, session, providers };
    } catch (error) {
      if (providers === orders.at(-1)) throw error;
    }
  }
  return null;
}

// onProgress receives (stage, fraction): "download" 0..1 then "prepare".
export function loadModel(onProgress) {
  sessionPromise ||= createSession((f) => onProgress?.("download", f)).catch((error) => {
    sessionPromise = null;
    throw error;
  });
  return sessionPromise;
}

// RGB pixels as a planar 0..1 float array. The exported model normalises with
// the ImageNet mean and deviation itself.
export function toInput(imageData) {
  const { data, width, height } = imageData;
  const plane = width * height;
  const out = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) out[c * plane + i] = data[i * 4 + c] / 255;
  }
  return out;
}

// Make the background transparent on `canvas` using a SIZE x SIZE mask of 0..1
// foreground probabilities. Values up to `low` become fully transparent and
// from `high` fully opaque. Returns the share of pixels kept.
export function applyMask(canvas, mask, size = SIZE, { low = 0.15, high = 0.85 } = {}) {
  const small = document.createElement("canvas");
  small.width = small.height = size;
  const sctx = small.getContext("2d");
  const maskPixels = sctx.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    // Sharpen slightly so edges are not left half-transparent.
    const m = Math.min(1, Math.max(0, (mask[i] - low) / (high - low)));
    const v = Math.round(m * 255);
    maskPixels.data[i * 4] = maskPixels.data[i * 4 + 1] = maskPixels.data[i * 4 + 2] = v;
    maskPixels.data[i * 4 + 3] = 255;
  }
  sctx.putImageData(maskPixels, 0, 0);
  const big = document.createElement("canvas");
  big.width = canvas.width;
  big.height = canvas.height;
  const bctx = big.getContext("2d");
  bctx.imageSmoothingQuality = "high";
  bctx.drawImage(small, 0, 0, big.width, big.height);
  const scaled = bctx.getImageData(0, 0, big.width, big.height).data;

  const ctx = canvas.getContext("2d");
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  let kept = 0;
  for (let i = 0; i < canvas.width * canvas.height; i++) {
    const a = (img.data[i * 4 + 3] * scaled[i * 4]) / 255;
    img.data[i * 4 + 3] = a;
    if (a >= 128) kept++;
  }
  ctx.putImageData(img, 0, 0);
  return kept / (canvas.width * canvas.height);
}

// Foreground probabilities (SIZE x SIZE, 0..1) for `canvas`.
export async function predictMask(canvas, onProgress) {
  const { ort, session } = await loadModel(onProgress);
  onProgress?.("prepare", 0);
  const small = document.createElement("canvas");
  small.width = small.height = SIZE;
  const ctx = small.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(canvas, 0, 0, SIZE, SIZE);
  const input = new ort.Tensor("float32", toInput(ctx.getImageData(0, 0, SIZE, SIZE)), [1, 3, SIZE, SIZE]);
  onProgress?.("run", 0);
  const run = running.then(() => session.run({ [session.inputNames[0]]: input }));
  running = run.catch(() => {});
  const result = await run;
  return Float32Array.from(result[session.outputNames[0]].data);
}

// Remove the background of `canvas` in place.
export async function removeBackgroundAI(canvas, onProgress) {
  return applyMask(canvas, await predictMask(canvas, onProgress));
}

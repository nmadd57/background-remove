// Background removal for other programs, run in the browser (nothing is
// uploaded). Import it from any page:
//
//   import { removeBackground } from "https://sticker.build/api.js";
//   const { blob } = await removeBackground(file, { subjects: "largest" });

import { SIZE, loadModel, predictMask, applyMask } from "./segment.js";
import { labelComponents, selectedMask, cleanMask, describeRegions, chooseRegions } from "./subject.js";

export { loadModel };

const MAX_SIDE = 4096;
// The same limits as the sliders on the page.
const RANGES = { cutoff: [0.2, 0.8, 0.5], specks: [0, 0.2, 0], holes: [0, 0.05, 0], grow: [-8, 8, 0] };

// A new canvas holding the picture, turned the way the camera meant and no
// larger than MAX_SIDE. `source` is a File or Blob, a URL, or anything
// createImageBitmap accepts (an image, canvas, ImageBitmap or ImageData).
export async function openPicture(source) {
  if (typeof source === "string" || source instanceof URL) {
    const response = await fetch(source);
    if (!response.ok) throw new Error(`Could not fetch the picture (${response.status})`);
    source = await response.blob();
  }
  const bitmap = await createImageBitmap(source, { imageOrientation: "from-image" });
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return canvas;
}

function checked(options) {
  const out = {};
  for (const [name, [min, max, fallback]] of Object.entries(RANGES)) {
    const value = options[name] ?? fallback;
    if (typeof value !== "number" || !(value >= min && value <= max)) {
      throw new RangeError(`${name} must be a number from ${min} to ${max}`);
    }
    out[name] = value;
  }
  return out;
}

async function analyse(source, onProgress) {
  const canvas = await openPicture(source);
  const mask = await predictMask(canvas, onProgress);
  return { canvas, mask, regions: labelComponents(mask, SIZE) };
}

// The subjects in a picture: { width, height, subjects: [{ id, share, box }] }.
export async function findSubjects(source, { onProgress } = {}) {
  const { canvas, regions } = await analyse(source, onProgress);
  const { width, height } = canvas;
  return { width, height, subjects: describeRegions(regions, SIZE, width, height) };
}

// Remove the background. Resolves to { blob, canvas, width, height, subjects,
// kept }, where blob is a PNG. See README.md for the options.
export async function removeBackground(source, options = {}) {
  const { subjects: wanted, at, output = "cutout", onProgress } = options;
  const settings = checked(options);
  if (output !== "cutout" && output !== "mask") throw new RangeError('output must be "cutout" or "mask"');
  const { canvas, mask, regions } = await analyse(source, onProgress);
  const { width, height } = canvas;
  const subjects = describeRegions(regions, SIZE, width, height);
  if (!subjects.length) throw new Error("No subject was found in this picture");
  const chosen = chooseRegions(regions, SIZE, width, height, { subjects: wanted, at });
  const cleaned = cleanMask(selectedMask(mask, regions, chosen), SIZE, settings);
  const edge = { low: settings.cutoff - 0.35, high: settings.cutoff + 0.35 };
  let result = canvas;
  if (output === "mask") {
    // White where the picture is kept, black where it is removed.
    const white = document.createElement("canvas");
    white.width = width;
    white.height = height;
    const ctx = white.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, width, height);
    applyMask(white, cleaned, SIZE, edge);
    ctx.globalCompositeOperation = "destination-over";
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, width, height);
    result = white;
  } else {
    applyMask(result, cleaned, SIZE, edge);
  }
  const blob = await new Promise((resolve) => result.toBlob(resolve, "image/png"));
  if (!blob) throw new Error("Could not make the PNG");
  return { blob, canvas: result, width, height, subjects, kept: [...chosen].sort((a, b) => a - b) };
}

// Pick out separate subjects in a foreground mask, so one can be kept and the
// others dropped.

// Split a size x size mask of 0..1 probabilities into connected regions.
// Regions smaller than `minShare` of the picture are specks and get no label.
// Returns labels (0 = none, else 1-based region number) and each region's area.
export function labelComponents(mask, size, threshold = 0.15, minShare = 0.001) {
  const labels = new Uint16Array(size * size);
  const areas = [0];
  const seen = new Uint8Array(size * size);
  const stack = new Int32Array(size * size);
  const minArea = Math.max(1, Math.round(size * size * minShare));
  for (let start = 0; start < size * size; start++) {
    if (seen[start] || mask[start] <= threshold) continue;
    const members = [];
    let top = 0;
    stack[top++] = start;
    seen[start] = 1;
    while (top) {
      const at = stack[--top];
      members.push(at);
      const x = at % size;
      for (const next of [x > 0 ? at - 1 : -1, x < size - 1 ? at + 1 : -1, at - size, at + size]) {
        if (next < 0 || next >= size * size || seen[next] || mask[next] <= threshold) continue;
        seen[next] = 1;
        stack[top++] = next;
      }
    }
    if (members.length < minArea || areas.length > 65534) continue;
    areas.push(members.length);
    for (const at of members) labels[at] = areas.length - 1;
  }
  return { labels, areas };
}

// The region with the most pixels, or 0 when there are none.
export function largest({ areas }) {
  let best = 0;
  for (let i = 1; i < areas.length; i++) if (!best || areas[i] > areas[best]) best = i;
  return best;
}

// The mask with every region outside `selected` (a Set of region numbers)
// cleared. Pass `invert` to get just the regions that are not selected.
export function selectedMask(mask, { labels }, selected, invert = false) {
  const out = new Float32Array(mask.length);
  for (let i = 0; i < mask.length; i++) {
    const label = labels[i];
    if (label && selected.has(label) !== invert) out[i] = mask[i];
  }
  return out;
}

// The region at (x, y), or the nearest one within `radius` pixels, or 0.
export function pickRegion({ labels }, size, x, y, radius = 12) {
  x = Math.round(x);
  y = Math.round(y);
  let best = 0;
  let bestDistance = Infinity;
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      const px = x + dx, py = y + dy;
      if (px < 0 || py < 0 || px >= size || py >= size) continue;
      const label = labels[py * size + px];
      const distance = dx * dx + dy * dy;
      if (label && distance < bestDistance) {
        best = label;
        bestDistance = distance;
      }
    }
  }
  return best;
}

// Smallest or largest value within `radius` pixels, in both directions.
function spread(mask, size, radius, takeMax) {
  const pick = takeMax ? Math.max : Math.min;
  const pass = (from, across) => {
    const to = new Float32Array(from.length);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        let value = from[y * size + x];
        for (let d = 1; d <= radius; d++) {
          const a = across ? x - d : y - d, b = across ? x + d : y + d;
          if (a >= 0) value = pick(value, from[across ? y * size + a : a * size + x]);
          if (b < size) value = pick(value, from[across ? y * size + b : b * size + x]);
        }
        to[y * size + x] = value;
      }
    }
    return to;
  };
  return pass(pass(mask, true), false);
}

// Background pockets inside the subject, smaller than `maxShare` of the
// picture, become part of the subject. Pockets open to the edge stay.
function fillHoles(mask, size, maxShare) {
  const background = mask.map((v) => (v > 0.5 ? 0 : 1));
  const { labels, areas } = labelComponents(background, size, 0.5, 0);
  const open = new Set();
  for (let i = 0; i < size; i++) {
    for (const at of [i, (size - 1) * size + i, i * size, i * size + size - 1]) open.add(labels[at]);
  }
  const limit = maxShare * size * size;
  for (let i = 0; i < mask.length; i++) {
    const label = labels[i];
    if (label && !open.has(label) && areas[label] <= limit) mask[i] = 1;
  }
}

// Separate bits smaller than `fraction` of the largest subject are removed.
function dropSpecks(mask, size, fraction) {
  const { labels, areas } = labelComponents(mask, size, 0.15, 0);
  const big = areas[largest({ areas })] || 0;
  for (let i = 0; i < mask.length; i++) {
    const label = labels[i];
    if (label && areas[label] < fraction * big) mask[i] = 0;
  }
}

// Clean up a mask. `holes` and `specks` are shares (0 turns them off); `grow`
// is a number of mask pixels to grow (positive) or shrink (negative) by.
export function cleanMask(mask, size, { holes = 0, specks = 0, grow = 0 } = {}) {
  let out = Float32Array.from(mask);
  if (holes > 0) fillHoles(out, size, holes);
  if (specks > 0) dropSpecks(out, size, specks);
  if (grow) out = spread(out, size, Math.abs(Math.round(grow)), grow > 0);
  return out;
}

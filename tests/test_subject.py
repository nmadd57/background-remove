"""Choosing subjects from a foreground mask, run in Node.js."""

import shutil
import subprocess
from pathlib import Path

import pytest

MODULE = (
    Path(__file__).parent.parent
    / "subject.js"
)

SCRIPT = """
const s = await import('data:text/javascript;base64,' +
  require('fs').readFileSync(%r).toString('base64'));
const assert = require('assert');
const size = 40;
const mask = new Float32Array(size * size);
const fill = (x0, y0, x1, y1, v) => {
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) mask[y * size + x] = v;
};
fill(2, 2, 12, 12, 1);     // 100 pixels
fill(20, 20, 38, 38, 1);   // 324 pixels, the largest
fill(30, 2, 31, 3, 1);     // one pixel: a speck
const found = s.labelComponents(mask, size);
assert.strictEqual(found.areas.length, 3);            // two regions, plus the unused slot
assert.deepStrictEqual(found.areas.slice(1), [100, 324]);
assert.strictEqual(found.labels[30 * 0 + 2 * size + 30], 0);   // the speck is dropped
assert.strictEqual(s.largest(found), 2);
assert.strictEqual(s.pickRegion(found, size, 5, 5), 1);
assert.strictEqual(s.pickRegion(found, size, 15, 5), 1);        // near the first region
assert.strictEqual(s.pickRegion(found, size, 25, 22), 2);
assert.strictEqual(s.pickRegion(found, size, 38, 5, 3), 0);     // too far from anything
const kept = s.selectedMask(mask, found, new Set([2]));
assert.strictEqual(kept[5 * size + 5], 0);
assert.strictEqual(kept[25 * size + 25], 1);
const rest = s.selectedMask(mask, found, new Set([2]), true);
assert.strictEqual(rest[5 * size + 5], 1);
assert.strictEqual(rest[25 * size + 25], 0);

// Describing and choosing subjects, for a picture twice as wide as tall.
const described = s.describeRegions(found, size, 80, 40);
assert.deepStrictEqual(described.map((r) => r.id), [1, 2]);
assert.deepStrictEqual(described[0].box, [4, 2, 24, 12]);
assert.strictEqual(described[1].share, 324 / 1600);
const keep = (options) => [...s.chooseRegions(found, size, 80, 40, options)];
assert.deepStrictEqual(keep(), [1, 2]);
assert.deepStrictEqual(keep({ subjects: 'largest' }), [2]);
assert.deepStrictEqual(keep({ subjects: [1] }), [1]);
assert.deepStrictEqual(keep({ at: [[50, 22], [10, 5]] }), [2, 1]);
for (const bad of [{ subjects: [3] }, { subjects: 'x' }, { at: [] }, { at: [[78, 2]] },
                   { at: [[99, 1]] }, { at: [[10, 5]], subjects: 'all' }]) {
  assert.throws(() => keep(bad), RangeError, JSON.stringify(bad));
}

// Cleaning up a mask.
const clean = new Float32Array(size * size);
const box = (x0, y0, x1, y1, v) => {
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) clean[y * size + x] = v;
};
box(5, 5, 35, 35, 1);       // subject, 900 pixels
box(15, 15, 18, 18, 0);     // a 9 pixel hole inside it
box(37, 37, 39, 39, 1);     // a 4 pixel speck
const at = (m, x, y) => m[y * size + x];
assert.strictEqual(at(s.cleanMask(clean, size), 16, 16), 0);
assert.strictEqual(at(s.cleanMask(clean, size, { holes: 0.01 }), 16, 16), 1);   // 9 px is under 16
assert.strictEqual(at(s.cleanMask(clean, size, { holes: 0.001 }), 16, 16), 0);  // limit is 1.6 px
assert.strictEqual(at(s.cleanMask(clean, size), 38, 38), 1);
assert.strictEqual(at(s.cleanMask(clean, size, { specks: 0.05 }), 38, 38), 0);
assert.strictEqual(at(s.cleanMask(clean, size, { specks: 0.05 }), 20, 20), 1);
const grown = s.cleanMask(clean, size, { grow: 2 });
const shrunk = s.cleanMask(clean, size, { grow: -2 });
assert.strictEqual(at(grown, 3, 20), 1);
assert.strictEqual(at(grown, 1, 20), 0);
assert.strictEqual(at(shrunk, 6, 20), 0);
assert.strictEqual(at(shrunk, 8, 20), 1);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_subjects():
    subprocess.run(
        ["node", "-e", f"(async () => {{ {SCRIPT % str(MODULE)} }})()"],
        check=True,
    )

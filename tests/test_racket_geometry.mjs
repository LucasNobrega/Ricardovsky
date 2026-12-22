import assert from "node:assert/strict";
import { geometry, editPoint, fitBox, mark, moveRacket, traceHead, updateRacket } from "../web/js/racket-geometry.js";

const frame = {width: 200, height: 200};
const points = [[50, 20, 2], [50, 60, 1], [50, 100, 2], [30, 40, 1], [70, 45, 2]];
const shape = geometry(points);
assert.deepEqual(shape.center, [50, 60]);
assert.equal(shape.length, 80);
assert.equal(shape.angle, Math.PI / 2);
assert.equal(shape.headRatio, 0.5);
assert.equal(shape.width, Math.hypot(40, 5));
assert.deepEqual(editPoint(points, 1, [80, 50, 1], frame)[1], [50, 50, 1]);
assert.deepEqual(editPoint(points, 2, [170, 20, 2], frame),
  [[50, 20, 2], [110, 20, 1], [170, 20, 2], [80, 50, 1], [87.5, 0, 2]]);
const partial = [[50, 20, 2], null, [50, 100, 2], null, null];
assert.deepEqual(editPoint(partial, 0, [70, 60, 2], frame), [[70, 60, 2], null, [50, 100, 2], null, null]);
assert.deepEqual(editPoint(points, 0, points[2], frame), points);
assert.deepEqual(editPoint(points, 4, [75, 40, 1], frame).slice(0, 4), points.slice(0, 4));
assert.deepEqual(fitBox([[0,0,2],null,[0,200,2],null,null], frame).slice(0,2), [0,0]);

// The edge cuts a racket: with a margin its shape stays whole, and the box covers only the visible part.
const wide = {...frame, margin: 50};
const cut = editPoint(points, 0, [50, -30, 2], wide);
assert.deepEqual(cut[0], [50, -30, 0]);
assert.ok(Math.abs(geometry(cut).headRatio - .5) < .01);
assert.deepEqual(editPoint(cut, 0, [50, 20, 0], wide)[0], [50, 20, 2]); // back in the picture: seen
assert.deepEqual(mark([200.04, 5, 2], frame), [200, 5, 2]); // judged after rounding, as the server does
const diagonal = fitBox([[0, -100, 0], null, [100, 100, 2], null, null], frame);
assert.ok(diagonal[0] > 38 && diagonal[0] < 50 && diagonal[1] === 0, diagonal); // the shaft enters at x = 50
const whole = {points, box: fitBox(points, frame)};
const moved = moveRacket(whole, 0, -40, frame);
assert.equal(moved.points[0][2], 0);
assert.deepEqual(moved.box, fitBox(moved.points, frame));
assert.deepEqual(moveRacket(moved, 0, 40, frame).box, whole.box);

// A wrist offset can bend the raw triplet. Rendering projects the base without
// changing the original keypoints or their visibility.
const bent = [[10, 30, 2], [50, 45, 1], [110, 30, 2], [30, 10, 2], [30, 50, 2]];
const arcs = [];
assert.deepEqual(traceHead({ellipse: (...args) => arcs.push(args)}, geometry(bent)), [50, 30]);
assert.deepEqual(arcs[0].slice(0, 5), [30, 30, 20, 20, 0]);
assert.deepEqual(bent[1], [50, 45, 1]);
const manual = {points, box: [2, 2, 140, 180]};
assert.deepEqual(updateRacket(manual, points, frame).box, manual.box);
const expanded = editPoint(points, 2, [180, 140, 2], frame);
assert.ok(updateRacket(manual, expanded, frame).box[2] >= 180);

// David Ferrer, Indian Wells 2013, frame 1094. The head's two marked
// diameters project at an acute angle. All four landmarks should lie on the rim.
const ferrer = [[1501.1, 472.4, 2], [1451.6, 550.6, 2], [1400.5, 631.4, 2],
  [1467.7, 438.2, 2], [1477, 585.4, 2]];
function outline(pts) {
  let arc;
  traceHead({ellipse: (...args) => { arc = args; }}, geometry(pts));
  assert.ok(arc.every(Number.isFinite));
  return arc;
}
for (const pts of [ferrer, [...ferrer.slice(0, 3), ferrer[4], ferrer[3]], points]) {
  const [cx, cy, a, b, rotation] = outline(pts);
  const s = Math.sin(rotation), c = Math.cos(rotation);
  for (const i of [0, 1, 3, 4]) {
    const x = pts[i][0] - cx, y = pts[i][1] - cy;
    const radius = Math.hypot((x*c + y*s)/a, (y*c - x*s)/b);
    assert.ok(Math.abs(radius - 1) < .002, `point ${i+1} misses the rim at radius ${radius}`);
  }
}
const [x0, y0, x1, y1] = fitBox(ferrer, {width: 1920, height: 1080});
const [cx, cy, a, b, angle] = outline(ferrer);
for (let t = 0; t < 2*Math.PI; t += .05) {
  const x = cx + a*Math.cos(t)*Math.cos(angle) - b*Math.sin(t)*Math.sin(angle);
  const y = cy + a*Math.cos(t)*Math.sin(angle) + b*Math.sin(t)*Math.cos(angle);
  assert.ok(x >= x0 && x <= x1 && y >= y0 && y <= y1);
}
assert.equal(traceHead({}, geometry(partial)), null);
assert.equal(traceHead({}, geometry([...points.slice(0, 3), points[0], points[1]])), null);

// Turning the camera should only rotate the outline, including when either
// the shaft or the projected rim is almost horizontal.
for (const rotation of [-shape.angle, -geometry(ferrer).angle + 1e-5, -angle + 1e-5, Math.PI - angle]) {
  const rotate = ([x, y, v]) => [x*Math.cos(rotation) - y*Math.sin(rotation),
    x*Math.sin(rotation) + y*Math.cos(rotation), v];
  const [x, y, major, minor, direction] = outline(ferrer.map(rotate));
  const [expectedX, expectedY] = rotate([cx, cy]);
  assert.ok(Math.hypot(x - expectedX, y - expectedY) < 1e-6);
  assert.ok(Math.abs(major - a) < 1e-6 && Math.abs(minor - b) < 1e-6);
  assert.ok(Math.abs(Math.sin(direction - angle - rotation)) < 1e-6);
}
const thin = outline([[10, 50, 2], [80, 50, 2], [170, 50, 2], [40, 49.9, 2], [50, 50.1, 2]]);
assert.ok(thin[3] > 0 && thin[3] < .11);

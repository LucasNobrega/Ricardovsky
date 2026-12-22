import assert from "node:assert/strict";
import { geometry, editPoint, fitBox, traceHead, updateRacket } from "../web/js/racket-geometry.js";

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

import assert from "node:assert/strict";
import { reviewList } from "../web/js/stroke-review.js";

const strokes = Object.freeze([{ id: 1, type: "forehand" }, { id: 3, type: "serve" }, { id: 2, type: "forehand" }]);
const review = reviewList(strokes, "forehand");
assert.equal(review.counts.get("forehand"), 2);
assert.equal(review.counts.get("serve"), 1);
assert.deepEqual(review.rows.map(s => s.id), [2, 1]);
const reset = reviewList(strokes, "backhand");
assert.equal(reset.selected, "");
assert.deepEqual(reset.rows.map(s => s.id), [3, 2, 1]);
assert.deepEqual(reviewList([], "serve").rows, []);

const clips = Object.freeze([
  { id: 3, type: "forehand", start_s: 12 },
  { id: 1, type: "forehand", start_s: 4 },
  { id: 2, type: "serve", start_s: 1 },
]);
assert.deepEqual(reviewList(clips, "", true).rows.map(s => s.id), [2, 1, 3]);
assert.deepEqual(reviewList(clips, "forehand", true).rows.map(s => s.id), [1, 3]);
assert.deepEqual(reviewList(clips, "forehand", false).rows.map(s => s.id), [3, 1]);

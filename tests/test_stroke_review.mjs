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

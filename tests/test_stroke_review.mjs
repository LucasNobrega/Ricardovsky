import assert from "node:assert/strict";
import { reviewList, reviewPosition } from "../web/js/stroke-review.js";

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

// Step through just the visible forehands, even when a serve is selected on the timeline.
const chronological = reviewList(clips, "forehand", true).rows;
for (const id of [null, 2, 99]) {
  assert.deepEqual(reviewPosition(chronological, id), {
    previous: undefined, next: clips[1], position: 0, total: 2,
  });
}
assert.deepEqual(reviewPosition(chronological, 1), {
  previous: undefined, next: clips[0], position: 1, total: 2,
});
assert.deepEqual(reviewPosition(chronological, 3), {
  previous: clips[1], next: undefined, position: 2, total: 2,
});
const newest = reviewList(clips, "").rows;
assert.deepEqual(reviewPosition(newest, 2), {
  previous: clips[0], next: clips[1], position: 2, total: 3,
});
assert.deepEqual(reviewPosition([clips[0]], 3), {
  previous: undefined, next: undefined, position: 1, total: 1,
});
assert.deepEqual(reviewPosition([], null), {
  previous: undefined, next: undefined, position: 0, total: 0,
});

// The review queue (TLD-0039)
import { invalid, proposal, queue, rejection } from "../web/js/stroke-review.js";
const det = { id: 9, type: "serve", start_s: 1, contact_s: 1.5, end_s: 2, score: .8 };
const lab = { id: 4, type: "forehand", start_s: 1.1, contact_s: null, end_s: 2.1, score: null };
const card = (kind, detected, label, video_id = 1) => ({ kind, video_id, filename: `v${video_id}`, detected, label });
assert.deepEqual(proposal(card("extra", det, null)), { type: "serve", start_s: 1, contact_s: 1.5, end_s: 2 });
assert.deepEqual(proposal(card("type", det, lab)), { type: "serve", start_s: 1.1, contact_s: null, end_s: 2.1 });
assert.deepEqual(proposal(card("timing", det, lab)), { type: "forehand", start_s: 1, contact_s: 1.5, end_s: 2 });
assert.equal(rejection(card("missed", null, lab)), null);
assert.equal(rejection(card("type", det, lab)), lab);
assert.equal(invalid(det), "");
assert.ok(invalid({ ...det, contact_s: 2.5 }) && invalid({ ...det, end_s: 1 }));
const all = [card("missed", null, lab), card("extra", { ...det, score: .5 }, null), card("extra", det, null, 2)];
assert.deepEqual(queue(all).map((c) => [c.kind, c.video_id]), [["extra", 2], ["extra", 1], ["missed", 1]]);
assert.deepEqual(queue(all, { order: "video" }).map((c) => c.video_id), [1, 2, 1]);
assert.equal(queue(all, { kind: "extra", video: "2" }).length, 1);

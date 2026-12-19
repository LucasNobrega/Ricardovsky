// Live labelling (TLD-0030), web/js/live.js on a fake player and API: node tests/test_live.mjs
import assert from "node:assert/strict";
import { Live } from "../web/js/live.js";

const calls = [];
let nextId = 100;
const api = {
  post: async (url, body) => { calls.push(["POST", url, body]); return { id: nextId++ }; },
  delete: async (url) => { calls.push(["DELETE", url]); },
};
const video = { currentTime: 0, playbackRate: 1 };
const store = { api, video: { id: 7 }, setId: 3, sets: [{ id: 3, source: "auto" }], shown() { return this.sets.find((x) => x.id === this.setId); }, load: async () => {} };
const live = new Live({ video }, store, 0.2);
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);

// E held 1.0 -> 1.5 s: one forehand, both edges shifted back by the lag, into a new manual set (the one shown is auto)
video.currentTime = 1.0;
live.down("e");
live.down("q"); // a second key held with it adds nothing
video.currentTime = 1.5;
live.up("q");
await live.up("e");
const strokes = calls.filter(([m, u]) => m === "POST" && u.endsWith("/strokes"));
assert.equal(strokes.length, 1);
assert.match(calls[0][1], /^\/api\/videos\/7\/stroke-sets$/);
assert.match(calls[0][2].name, /^Live \d\d\/\d\d$/);
assert.equal(strokes[0][1], `/api/stroke-sets/${store.setId}/strokes`);
const s = strokes[0][2];
assert.equal(s.type, "forehand");
assert.equal(s.contact_s, null);
close(s.start_s, 0.8);
close(s.end_s, 1.3);

// at half speed the lag is halved in video time; the second stroke goes to the same (now manual) set
video.playbackRate = 0.5;
video.currentTime = 2.0;
live.down("w");
video.currentTime = 2.5;
await live.up("w");
assert.equal(calls.filter(([, u]) => u.endsWith("/stroke-sets")).length, 1);
close(calls.at(-1)[2].start_s, 1.9);

// Backspace deletes the last live stroke, then the one before
await live.undo();
assert.deepEqual(calls.at(-1), ["DELETE", "/api/strokes/102"]);
await live.undo();
assert.deepEqual(calls.at(-1), ["DELETE", "/api/strokes/101"]);

// a key held through a window blur saves nothing, nor does a key held while paused
const n = calls.length;
live.down("a");
live.blur();
video.currentTime = 3;
await live.up("a");
live.down("d");
await live.up("d");
assert.equal(calls.length, n);
console.log("test_live: ok");

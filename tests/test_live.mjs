// Live labelling (TLD-0030), web/js/live.js on a fake player and API: node tests/test_live.mjs
import assert from "node:assert/strict";
import { Live } from "../web/js/live.js";

const calls = [];
let nextId = 100;
const api = { // the set's strokes follow the calls, as the store's load would
  post: async (url, body) => {
    calls.push(["POST", url, body]);
    const id = nextId++;
    if (url.endsWith("/strokes")) store.strokes.push({ id, ...body });
    return { id };
  },
  delete: async (url) => { calls.push(["DELETE", url]); store.strokes = store.strokes.filter((s) => `/api/strokes/${s.id}` !== url); },
};
const video = { currentTime: 0, playbackRate: 1 };
const store = { api, video: { id: 7 }, setId: 3, strokes: [], added: [], sets: [{ id: 3, source: "auto" }], shown() { return this.sets.find((x) => x.id === this.setId); }, load: async () => {} };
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

// Backspace (or Delete last) deletes the last stroke added, then the one before. A stroke added by hand (the store's
// save pushes its id too) counts; one already deleted from the list is skipped.
store.strokes.push({ id: 50, type: "backhand", start_s: 4, end_s: 5 }, { id: 51, type: "serve", start_s: 6, end_s: 7 });
store.added.push(50, 51);
store.strokes = store.strokes.filter((x) => x.id !== 51); // 51 deleted from the list
await live.undo();
assert.deepEqual(calls.at(-1), ["DELETE", "/api/strokes/50"]);
await live.undo();
assert.deepEqual(calls.at(-1), ["DELETE", "/api/strokes/102"]);
await live.undo();
assert.deepEqual(calls.at(-1), ["DELETE", "/api/strokes/101"]);
const before = calls.length;
await live.undo(); // nothing left: no call
assert.equal(calls.length, before);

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

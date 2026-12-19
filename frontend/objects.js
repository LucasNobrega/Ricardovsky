// Ball and Racket layers (TLD-0011): data/objects/<file>.json from the objects step, drawn on its own canvas over the skeleton.
// The ball: a dot and a fading trail of the last ~0.3 s; points filled from a flight's fit are hollow (not colour
// alone); a bounce shows as a ring for a moment where it happened.
import { $, CONFIG, say } from "./common.js";
import { current, fps, shownFrame } from "./label.js";

let obj = null, filled = new Set(); // the current video's objects file
const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const TRAIL_S = 0.3, EVENT_S = 0.4;

export async function loadObjects() {
  const v = current;
  obj = null;
  drawObjects();
  say($("objects-msg"), "");
  if (!v.exists) return;
  let o = null, msg = "";
  try {
    const r = await fetch(`/api/videos/${v.id}/objects`, { cache: "no-cache" });
    if (r.ok) o = await r.json();
    else if (r.status !== 404) msg = `Could not load the ball track (${r.status}).`;
  } catch (e) {
    msg = `Could not load the ball track: ${e.message}`;
  }
  if (v.id !== current?.id) return;
  if (o && o.version !== 1) [o, msg] = [null, `The objects file is version ${o.version}; this page reads version 1.`];
  [obj, filled] = [o, new Set(o?.ball_fill || [])];
  say($("objects-msg"), msg, !!msg);
  drawObjects();
}

export function drawObjects(f = shownFrame) {
  const c = $("objects"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (!obj) return;
  const k = c.width / obj.width, r = Math.max(3 * devicePixelRatio, c.height / 160) * CONFIG.ui.skeleton_scale;
  if ($("racket-on").checked && obj.racket?.[f]) drawRacket(g, obj.racket[f].kp, k, r);
  if (!$("ball-on").checked) return;
  const n = Math.round(TRAIL_S * fps());
  g.lineWidth = devicePixelRatio;
  for (let i = Math.max(0, f - n); i <= f; i++) { // oldest first, so the current ball is drawn on top
    const p = obj.ball[i];
    if (!p) continue;
    const age = (f - i) / (n + 1), now = i === f;
    g.globalAlpha = now ? 1 : 0.7 * (1 - age);
    g.beginPath();
    g.arc(p[0] * k, p[1] * k, now ? r : r * 0.6, 0, 2 * Math.PI);
    g.fillStyle = token(filled.has(i) ? "--outline" : "--ball");
    g.fill();
    g.strokeStyle = token(filled.has(i) ? "--ball" : "--outline");
    g.lineWidth = (filled.has(i) ? 2 : 1) * devicePixelRatio;
    g.stroke();
  }
  g.globalAlpha = 1;
  const m = Math.round(EVENT_S * fps());
  for (const e of obj.events) { // a ring where the ball bounced or was hit, for a moment
    if (f < e.frame || f > e.frame + m || !obj.ball[e.frame]) continue;
    const [x, y] = obj.ball[e.frame];
    g.beginPath();
    g.arc(x * k, y * k, r * (e.kind === "bounce" ? 3 : 2), 0, 2 * Math.PI);
    g.setLineDash(e.kind === "bounce" ? [] : [3 * devicePixelRatio, 3 * devicePixelRatio]); // bounce solid, hit dashed
    g.strokeStyle = token("--ball");
    g.lineWidth = 2 * devicePixelRatio;
    g.stroke();
    g.setLineDash([]);
  }
}

// the near racket: the head as an ellipse, its long axis top to bottom (keypoints 0, 1) and its width left to right
// (3, 4), and the shaft to the handle (2); a dark stroke under the coloured one, like the skeleton, so it holds on
// any court; low-confidence points fade
function drawRacket(g, kp, k, r) {
  const [top, bottom, handle, left, right] = kp.map(([x, y, conf]) => [x * k, y * k, conf]);
  const path = () => {
    g.beginPath();
    g.ellipse((top[0] + bottom[0]) / 2, (top[1] + bottom[1]) / 2, Math.hypot(top[0] - bottom[0], top[1] - bottom[1]) / 2,
      Math.hypot(left[0] - right[0], left[1] - right[1]) / 2, Math.atan2(bottom[1] - top[1], bottom[0] - top[0]), 0, 2 * Math.PI);
    g.moveTo(bottom[0], bottom[1]);
    g.lineTo(handle[0], handle[1]);
  };
  const lw = Math.max(2 * devicePixelRatio, r / 2);
  path();
  g.strokeStyle = token("--outline");
  g.lineWidth = lw + 2 * devicePixelRatio;
  g.stroke();
  path();
  g.strokeStyle = token("--racket");
  g.lineWidth = lw;
  g.stroke();
  for (const [x, y, conf] of [top, bottom, handle, left, right]) {
    g.globalAlpha = conf < 0.5 ? 0.4 : 1;
    g.beginPath();
    g.arc(x, y, r * 0.6, 0, 2 * Math.PI);
    g.fillStyle = token("--racket");
    g.fill();
    g.strokeStyle = token("--outline");
    g.lineWidth = devicePixelRatio;
    g.stroke();
  }
  g.globalAlpha = 1;
}

// BallLayer and RacketLayer (TLD-0011): data/objects/<file>.json from the objects step (ObjectsFile), drawn on the
// objects canvas over the skeleton. The ball: a dot and a fading trail of the last ~0.3 s; points filled from a
// flight's fit are hollow (not colour alone); a bounce shows as a ring for a moment where it happened.
import { $, CONFIG, say, token } from "../common.js";
import { Layer } from "../overlay.js";

const TRAIL_S = 0.3, EVENT_S = 0.4;

export class ObjectsFile { // one fetch for both layers
  constructor(client) {
    this.api = client;
    this.data = null;
    this.filled = new Set();
    this.id = null;
  }

  async load(v) {
    [this.id, this.data] = [v.id, null];
    say($("objects-msg"), "");
    if (!v.exists) return;
    let o = null, msg = "";
    try {
      o = await this.api.file(`/api/videos/${v.id}/objects`);
    } catch (e) {
      msg = `Could not load the ball track: ${e.message}`;
    }
    if (v.id !== this.id) return;
    if (o && o.version !== 1) [o, msg] = [null, `The objects file is version ${o.version}; this page reads version 1.`];
    [this.data, this.filled] = [o, new Set(o?.ball_fill || [])];
    say($("objects-msg"), msg, !!msg);
  }

  radius(c) { return Math.max(3 * devicePixelRatio, c.height / 160) * CONFIG.ui.skeleton_scale; }
}

export class BallLayer extends Layer {
  constructor(file, player) {
    super("objects");
    this.file = file;
    this.player = player;
  }

  async load(v) { // the racket layer reads the same file
    const loading = this.file.load(v);
    this.changed();
    await loading;
    this.changed();
  }

  draw(f) {
    const obj = this.file.data;
    if (!obj || !$("ball-on").checked) return;
    const g = this.g, k = this.canvas.width / obj.width, r = this.file.radius(this.canvas);
    this.trail(g, obj, f, k, r);
    this.events(g, obj, f, k, r);
  }

  trail(g, obj, f, k, r) {
    const n = Math.round(TRAIL_S * this.player.fps()), filled = this.file.filled;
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
  }

  events(g, obj, f, k, r) { // a ring where the ball bounced or was hit, for a moment
    const m = Math.round(EVENT_S * this.player.fps());
    for (const e of obj.events) {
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
}

// the near racket: the head as an ellipse, its long axis top to bottom (keypoints 0, 1) and its width left to right
// (3, 4), and the shaft to the handle (2); a dark stroke under the coloured one, like the skeleton, so it holds on
// any court; low-confidence points fade. Loaded with the ball (BallLayer.load).
export class RacketLayer extends Layer {
  constructor(file) {
    super("objects");
    this.file = file;
  }

  draw(f) {
    const obj = this.file.data, racket = obj?.racket?.[f];
    if (!racket || !$("racket-on").checked) return;
    const g = this.g, k = this.canvas.width / obj.width, r = this.file.radius(this.canvas);
    const pts = racket.kp.map(([x, y, conf]) => [x * k, y * k, conf]);
    const lw = Math.max(2 * devicePixelRatio, r / 2);
    for (const [colour, width] of [["--outline", lw + 2 * devicePixelRatio], ["--racket", lw]]) {
      this.frame(g, pts);
      g.strokeStyle = token(colour);
      g.lineWidth = width;
      g.stroke();
    }
    for (const [x, y, conf] of pts) {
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

  frame(g, [top, bottom, handle, left, right]) { // the head and the shaft, as one path
    g.beginPath();
    g.ellipse((top[0] + bottom[0]) / 2, (top[1] + bottom[1]) / 2, Math.hypot(top[0] - bottom[0], top[1] - bottom[1]) / 2,
      Math.hypot(left[0] - right[0], left[1] - right[1]) / 2, Math.atan2(bottom[1] - top[1], bottom[0] - top[0]), 0, 2 * Math.PI);
    g.moveTo(bottom[0], bottom[1]);
    g.lineTo(handle[0], handle[1]);
  }
}

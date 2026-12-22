// BallLayer and RacketLayer (TLD-0011): data/objects/<file>.json from the objects step (ObjectsFile), drawn on the
// objects canvas over the skeleton. The ball: a dot and a fading trail of the last ~0.3 s; points filled from a
// flight's fit are hollow (not colour alone); a bounce shows as a ring for a moment where it happened.
import { $, CONFIG, say, token } from "../common.js";
import { Layer } from "../overlay.js";
import { geometry, traceHead } from "../racket-geometry.js";

const baseline = obj => obj?.params?.pipeline === "baseline" || obj?.params?.motion_corrections === false;

// One frame in stride is measured (TLD-0040): the raw view holds the last measured one, and an estimate between two is
// marked when paused only, or it would flicker.
const measuredFrame = (obj, f) => f - f % (obj?.params?.stride ?? 1);
const marked = (obj, f) => f === measuredFrame(obj, f) || $("video").paused;

const TRAIL_S = 0.3, EVENT_S = 0.4;

export class ObjectsFile { // one fetch for both layers
  constructor(client) {
    this.api = client;
    this.data = null;
    this.filled = new Set();
    this.id = null;
    this.onLoad = () => {}; // the file shown changed (PlaySkipper)
  }

  async load(v) {
    [this.id, this.data] = [v.id, null];
    this.onLoad();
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
    this.onLoad();
    const note = baseline(o) ? "Detection baseline · no motion corrections" :
      o && !o.raw ? "Run Ball and racket again to see all raw candidates." : "";
    say($("objects-msg"), msg || note, !!msg);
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
    if ($("raw-on").checked || baseline(obj)) {
      const candidates = $("raw-on").checked ? obj.raw?.ball?.[measuredFrame(obj, f)] : null;
      const hollow = !candidates && this.file.filled.has(f) && marked(obj, f);
      for (const [x, y] of candidates ?? (obj.ball[f] ? [obj.ball[f]] : [])) {
        g.beginPath();
        g.arc(x * k, y * k, r, 0, 2 * Math.PI);
        g.fillStyle = token(hollow ? "--outline" : "--ball");
        g.fill();
        g.lineWidth = (hollow ? 2 : 1) * devicePixelRatio;
        g.strokeStyle = token(hollow ? "--ball" : "--outline");
        g.stroke();
      }
      return;
    }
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
// any court; low-confidence points fade; a racket the tracker filled between detections (TLD-0028) is dashed.
// Loaded with the ball (BallLayer.load).
export class RacketLayer extends Layer {
  constructor(file) {
    super("objects");
    this.file = file;
  }

  draw(f) {
    const obj = this.file.data, selected = obj?.racket?.[f];
    const enabled = $("racket-on").checked, raw = $("raw-on").checked;
    $("racket-estimate").hidden = !(enabled && !raw && selected?.inferred);
    const visible = selected && !(raw && (selected.tracked || selected.inferred));
    const rows = raw && obj?.raw?.racket ? obj.raw.racket[measuredFrame(obj, f)] ?? [] : visible ? [selected] : [];
    const issues = new Set(rows.flatMap(row => row.geometry?.issues ?? []));
    const warning = $("racket-warning");
    warning.hidden = !enabled || !issues.size;
    warning.textContent = issues.size ? "Check racket · " + [...issues].join(", ") : "";
    if (!enabled) return;
    for (const racket of rows) this.drawRacket(racket, obj, raw || baseline(obj), marked(obj, f));
    if (!raw && selected?.grips) {
      const g = this.g, k = this.canvas.width / obj.width;
      g.setLineDash([]);
      for (const [side, [x, y]] of Object.entries(selected.grips)) {
        g.beginPath();
        g.arc(x * k, y * k, this.file.radius(this.canvas) * 2, 0, Math.PI * 2);
        g.strokeStyle = token("--" + side);
        g.lineWidth = 2 * devicePixelRatio;
        g.stroke();
      }
    }
  }

  drawRacket(racket, obj, measured, mark) {
    const g = this.g, k = this.canvas.width / obj.width, r = this.file.radius(this.canvas);
    // Older files saved the physical butt separately from the wrist attachment.
    const points = racket.kp.slice();
    if (racket.handle_estimate && (measured || obj.params?.pipeline !== "motion")) points[2] = racket.handle_estimate;
    const pts = points.map(([x, y, conf]) => [x * k, y * k, conf]);
    const shape = measured ? null : geometry(pts);
    const lw = Math.max(2 * devicePixelRatio, r / 2);
    // Dotted for pose projections, dashed for short gaps and solid for detections.
    g.setLineDash(racket.inferred ? [lw, 1.5 * lw] : racket.tracked && mark ? [3 * lw, 2 * lw] : []);
    for (const [colour, width] of [["--outline", lw + 2 * devicePixelRatio], ["--racket", lw]]) {
      g.beginPath();
      const base = traceHead(g, shape);
      if (base) pts[1] = [...base, pts[1][2]];
      if (measured) {
        g.moveTo(pts[3][0], pts[3][1]);
        g.lineTo(pts[4][0], pts[4][1]);
        g.moveTo(pts[0][0], pts[0][1]);
        g.lineTo(pts[1][0], pts[1][1]);
      } else g.moveTo(pts[1][0], pts[1][1]);
      g.lineTo(pts[2][0], pts[2][1]);
      g.strokeStyle = token(colour);
      g.lineWidth = width;
      g.stroke();
    }
    g.setLineDash([]);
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
}

// PlaySkipper (#52): the rallies the objects step found (the file's play, [[start_s, end_s]]) as a band under the
// timeline, and "Skip dead time": while playing, a moment outside every rally jumps to the next one.
export class PlaySkipper {
  constructor(file, player) {
    this.file = file;
    this.player = player;
    const box = $("skip-dead");
    box.checked = localStorage.getItem("skip-dead") === "1";
    box.onchange = () => { localStorage.setItem("skip-dead", box.checked ? "1" : "0"); box.blur(); };
    file.onLoad = () => this.show();
    player.tickListeners.push((t) => this.skip(t));
  }

  get play() { return this.file.data?.play; }

  show() {
    const play = this.play, d = this.player.duration() || this.file.data?.frames / this.file.data?.fps;
    $("skip-dead").disabled = !play;
    const kept = play ? play.reduce((s, [a, b]) => s + b - a, 0) : 0;
    $("skip-label").title = !this.file.data ? "Run Ball to find the rallies"
      : !play ? "This ball track has no rallies: run Ball again"
      : `${play.length} ${play.length === 1 ? "rally" : "rallies"}: ${clock(kept)} of ${clock(d)} kept`;
    $("play-segments").replaceChildren(...(play && d ? play : []).map(([a, b]) => {
      const el = document.createElement("span");
      el.className = "seg";
      el.style.left = `${(100 * a) / d}%`;
      el.style.width = `${(100 * (b - a)) / d}%`;
      return el;
    }));
  }

  skip(t) {
    const play = this.play, v = this.player.video;
    if (!play || !$("skip-dead").checked || v.paused || play.some(([a, b]) => t >= a - 0.05 && t < b)) return;
    const next = play.find(([a]) => a > t);
    if (next) this.player.seek(next[0]);
    else v.pause(); // after the last rally
  }
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;

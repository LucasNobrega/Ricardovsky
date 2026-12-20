// CourtMap (TLD-0017, TLD-0018): the court seen from above, the near baseline at the bottom as the camera sees it; a
// heatmap of where the player's feet were (0.5 m cells), a dot at the frame on screen, and the path of the stroke under
// the playhead. Below it, the video's movement stats and that stroke's. GET /api/videos/{id}/court-track and
// /api/stroke-sets/{id}/movement.
import { $, say, token, typeInfo } from "../common.js";

const CELL = 0.5, SIDE = 4, BACK = 6; // metres: heatmap cell; margin beyond the sidelines and behind the baselines
const WIDTH = 240; // CSS pixels
const m = (x) => `${x.toFixed(1)} m`;

export class CourtMap {
  constructor(client, player, store) {
    this.api = client;
    this.player = player;
    this.store = store;
    this.canvas = $("court-map");
    this.video = null;
    this.data = null; // {fps, track: [[x, y] | null] per frame, points: court model in metres, lines, stats}
    this.base = null; // the heatmap and the lines, drawn once per load
    this.moves = new Map(); // stroke id -> its movement, for the set shown
    this.shownStroke = undefined;
    player.frameListeners.push((f) => this.draw(f));
    store.listeners.push(() => this.loadMoves());
  }

  async open(v) {
    this.video = v;
    $("map-empty").hidden = true;
    [this.data, this.base] = [null, null];
    this.canvas.hidden = true;
    $("move-stats").replaceChildren();
    say($("court-map-msg"), v.exists ? "Loading…" : "");
    if (!v.exists) return;
    let r;
    try {
      r = await this.api.file(`/api/videos/${v.id}/court-track`);
    } catch (e) {
      return say($("court-map-msg"), `Could not load the court track: ${e.message}`, true);
    }
    if (v.id !== this.video.id) return; // another video was selected meanwhile
    if (!r) return say($("court-map-msg"), "No body pose yet: run Body pose.");
    const seen = r.track.filter(Boolean), far = seen.filter(([, y]) => y > 0).length;
    if (!seen.length) { // no court: no map, but each stroke's split step still reads in hip widths
      say($("court-map-msg"), "No feet on a court yet: run Court, or place the court of a shot.");
      this.data = r;
      return this.loadMoves();
    }
    say($("court-map-msg"), `Feet on the court in ${seen.length} of ${r.track.length} frames ` +
      `(${Math.round((100 * seen.length) / r.track.length)}%)` +
      (far ? `; ${far} on the far half: the far player, whose strokes the Strokes step skips.` : "."));
    this.data = r;
    this.half = Math.max(...r.points.map(([, y]) => Math.abs(y))); // baseline to net
    this.base = this.render(r);
    this.canvas.hidden = false;
    this.stats();
    this.loadMoves(); // the strokes may have loaded first
  }

  async loadMoves() {
    const id = this.store.setId, v = this.video;
    this.moves = new Map();
    this.shownStroke = undefined;
    if (id && this.data) {
      try {
        const rows = await this.api.get(`/api/stroke-sets/${id}/movement`);
        if (id !== this.store.setId || v !== this.video) return;
        this.moves = new Map(rows.map((r) => [r.id, r]));
      } catch { /* the stats line says nothing per stroke; the map still works */ }
    }
    this.stats();
    this.draw();
  }

  stats() { // the video's numbers, and the split steps of the set shown
    if (!this.data) return;
    const s = this.data.stats, z = s.zones_s, rows = !this.base ? [] : [ // no court: the split steps only
      ["Tracked", `${s.seconds.toFixed(1)} s`],
      ["Covered", `${m(s.distance_m)}, top speed ${s.top_speed == null ? "—" : `${s.top_speed.toFixed(1)} m/s`}`],
      ["Foot moves", `${s.steps} (rough)`],
      ["Near half", `behind the baseline ${z.behind.toFixed(1)} s, to the service line ${z.middle.toFixed(1)} s, ` +
        `inside it ${z.inside.toFixed(1)} s`],
    ];
    const rallies = [...this.moves.values()].filter((r) => { // a split step is looked for before every contact but a serve's
      const s = this.store.strokes.find((x) => x.id === r.id);
      return s && s.type !== "serve" && s.contact_s != null;
    });
    const split = rallies.filter((r) => r.split_s != null);
    if (rallies.length) {
      const mean = (xs) => xs.reduce((t, x) => t + x, 0) / xs.length;
      const m = split.map((r) => r.split_width_m).filter((x) => x != null);
      const h = split.map((r) => r.split_width_hips).filter((x) => x != null);
      rows.push(["Split steps", `before ${split.length} of ${rallies.length} strokes` +
        (split.length ? `, landing ${mean(split.map((r) => r.split_s)).toFixed(2)} s before contact on average` : "") +
        (m.length ? `, feet ${mean(m).toFixed(2)} m apart` : h.length ? `, feet ${mean(h).toFixed(1)}× hip width apart` : "")]);
    }
    $("move-stats").replaceChildren(...rows.flatMap(([k, val]) => [
      Object.assign(document.createElement("dt"), { textContent: k }),
      Object.assign(document.createElement("dd"), { textContent: val })]));
  }

  // metres -> canvas pixels: x to the right, the far baseline up
  frame(points) {
    const hx = Math.max(...points.map(([x]) => Math.abs(x))) + SIDE, hy = Math.max(...points.map(([, y]) => Math.abs(y))) + BACK;
    const k = (WIDTH * devicePixelRatio) / (2 * hx);
    return { w: Math.round(2 * hx * k), h: Math.round(2 * hy * k), k, at: ([x, y]) => [(x + hx) * k, (hy - y) * k], hx, hy };
  }

  render(r) {
    const f = this.frame(r.points), c = document.createElement("canvas"), g = c.getContext("2d");
    Object.assign(this.canvas, { width: f.w, height: f.h });
    this.canvas.style.width = `${WIDTH}px`;
    [c.width, c.height] = [f.w, f.h];
    this.f = f;
    const counts = new Map(); // "i,j" -> frames, cells from the view's top-left corner
    for (const p of r.track) {
      if (!p) continue;
      const key = `${Math.floor((p[0] + f.hx) / CELL)},${Math.floor((f.hy - p[1]) / CELL)}`;
      counts.set(key, (counts.get(key) || 0) + 1);
    }
    const most = Math.max(...counts.values()), cell = CELL * f.k;
    g.fillStyle = token("--muted"); // neutral: the stroke paths drawn over it keep their type colours
    for (const [key, n] of counts) { // sqrt: a few frames still show beside the spots where the player waits
      const [i, j] = key.split(",").map(Number);
      g.globalAlpha = 0.15 + 0.85 * Math.sqrt(n / most);
      g.fillRect(i * cell, j * cell, cell, cell);
    }
    g.globalAlpha = 1;
    g.strokeStyle = token("--court");
    g.lineWidth = devicePixelRatio;
    g.beginPath();
    for (const [a, b] of r.lines) {
      g.moveTo(...f.at(r.points[a]));
      g.lineTo(...f.at(r.points[b]));
    }
    const d = Math.max(...r.points.map(([x]) => Math.abs(x))); // the net, across the doubles court
    g.moveTo(...f.at([-d, 0]));
    g.lineTo(...f.at([d, 0]));
    g.stroke();
    return c;
  }

  draw(frame = this.player.shown) {
    if (!this.data) return;
    const t = frame / this.data.fps;
    const s = this.store.strokes.find((x) => x.start_s <= t && t <= x.end_s) || null;
    if (s !== this.shownStroke) { // the text changes with the stroke, not every frame
      this.shownStroke = s;
      this.strokeText(s);
    }
    if (!this.base) return; // no court: the text only
    const g = this.canvas.getContext("2d");
    g.clearRect(0, 0, this.canvas.width, this.canvas.height);
    g.drawImage(this.base, 0, 0);
    if (s) this.path(g, s);
    const p = this.data.track[frame];
    if (p) this.dot(g, p, 4, token("--text"));
  }

  path(g, s) { // the feet from the stroke's start to its end, in its type's colour; a ring at contact
    const fps = this.data.fps, pts = [];
    for (let i = Math.round(s.start_s * fps); i <= Math.round(s.end_s * fps); i++) if (this.data.track[i]) pts.push(this.f.at(this.data.track[i]));
    for (const outline of [true, false]) {
      g.lineWidth = (outline ? 4 : 2) * devicePixelRatio;
      g.strokeStyle = token(outline ? "--outline" : `--stroke-${s.type}`);
      g.beginPath();
      pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
      g.stroke();
    }
    const c = s.contact_s != null && this.data.track[Math.round(s.contact_s * fps)];
    if (c) this.dot(g, c, 6, null, token(`--stroke-${s.type}`));
  }

  dot(g, p, r, fill, ring = token("--outline")) {
    const [x, y] = this.f.at(p);
    g.beginPath();
    g.arc(x, y, r * devicePixelRatio, 0, 2 * Math.PI);
    if (fill) {
      g.fillStyle = fill;
      g.fill();
    }
    g.lineWidth = 2 * devicePixelRatio;
    g.strokeStyle = ring;
    g.stroke();
  }

  strokeText(s) {
    const r = s && this.moves.get(s.id);
    if (!r) return ($("move-stroke").textContent = s ? `${typeInfo(s.type)[1]}: no movement for this stroke yet.` : "");
    const parts = [];
    if (r.contact) {
      const [x, y] = r.contact, back = -this.half - y;
      parts.push(`hit from ${m(Math.abs(back))} ${back >= 0 ? "behind" : "inside"} the baseline, ` +
        `${m(Math.abs(x))} ${x < 0 ? "left" : "right"} of the centre`);
    }
    if (r.stance) parts.push(`${r.stance} stance (${r.stance_deg}°)`);
    if (r.base_m != null) parts.push(`feet ${r.base_m.toFixed(2)} m apart`);
    if (r.moved_m != null) parts.push(`moved ${m(r.moved_m)} from the start, top ${r.top_speed.toFixed(1)} m/s`);
    if (r.split_s != null) {
      const wide = r.split_width_m != null ? `, feet ${r.split_width_m.toFixed(2)} m apart`
        : r.split_width_hips != null ? `, feet ${r.split_width_hips.toFixed(1)}× hip width apart` : "";
      parts.push(`split step ${r.split_s.toFixed(2)} s before contact${wide}`);
    }
    $("move-stroke").textContent = `${typeInfo(s.type)[1]} at ${s.start_s.toFixed(2)} s: ${parts.join(" · ") || "feet not seen"}.`;
  }
}

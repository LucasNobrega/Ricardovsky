// CourtMap (TLD-0017): the court seen from above, the near baseline at the bottom as the camera sees it; a heatmap of
// where the player's feet were (0.5 m cells) and a dot at the frame on screen. GET /api/videos/{id}/court-track.
import { $, say, token } from "../common.js";

const CELL = 0.5, SIDE = 4, BACK = 6; // metres: heatmap cell; margin beyond the sidelines and behind the baselines
const WIDTH = 240; // CSS pixels

export class CourtMap {
  constructor(client, player) {
    this.api = client;
    this.player = player;
    this.canvas = $("court-map");
    this.video = null;
    this.data = null; // {fps, track: [[x, y] | null] per frame, points: court model in metres, lines}
    this.base = null; // the heatmap and the lines, drawn once per load
    player.frameListeners.push((f) => this.draw(f));
  }

  async open(v) {
    this.video = v;
    $("map-empty").hidden = true;
    [this.data, this.base] = [null, null];
    this.canvas.hidden = true;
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
    if (!seen.length) return say($("court-map-msg"), "No feet on a court yet: run Court, or place the court of a shot.");
    say($("court-map-msg"), `Feet on the court in ${seen.length} of ${r.track.length} frames ` +
      `(${Math.round((100 * seen.length) / r.track.length)}%)` +
      (far ? `; ${far} on the far half: the far player, whose strokes the Strokes step skips.` : "."));
    this.data = r;
    this.base = this.render(r);
    this.canvas.hidden = false;
    this.draw();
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
    g.fillStyle = token("--accent");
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
    if (!this.base) return;
    const g = this.canvas.getContext("2d"), p = this.data.track[frame];
    g.clearRect(0, 0, this.canvas.width, this.canvas.height);
    g.drawImage(this.base, 0, 0);
    if (!p) return;
    const [x, y] = this.f.at(p), r = 4 * devicePixelRatio;
    g.beginPath();
    g.arc(x, y, r, 0, 2 * Math.PI);
    g.fillStyle = token("--text");
    g.fill();
    g.lineWidth = 2 * devicePixelRatio;
    g.strokeStyle = token("--outline");
    g.stroke();
  }
}

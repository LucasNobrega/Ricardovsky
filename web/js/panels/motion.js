// MotionPanel (TLD-0029): the stroke under the playhead as movement of the body chain. A chart of each segment's angular
// speed over the stroke (each scaled to its own peak, a dot at the peak: the kinetic chain, proximal to distal), a line
// at contact and one at the playhead; under it the stroke's measures. GET /api/stroke-sets/{id}/motion.
import { $, say, token, typeInfo } from "../common.js";

const CHAIN = [["pelvis", "Pelvis", "--court"], ["trunk", "Trunk", "--right"], ["elbow", "Elbow", "--accent"], ["racket", "Racket", "--racket"]];
const W = 240, H = 110; // CSS pixels

export class MotionPanel {
  constructor(client, player, store) {
    this.api = client;
    this.player = player;
    this.store = store;
    this.canvas = $("motion-chart");
    this.rows = new Map(); // stroke id -> its motion, for the set shown
    this.shown = undefined; // the stroke drawn
    $("motion-legend").replaceChildren(...CHAIN.map(([, label, c]) => {
      const li = document.createElement("li");
      li.style.setProperty("--c", `var(${c})`);
      li.textContent = label;
      return li;
    }));
    player.frameListeners.push((f) => this.draw(f));
    store.listeners.push(() => this.load());
  }

  open() {
    this.rows = new Map();
    this.shown = undefined;
    this.canvas.hidden = true;
    $("motion-stats").replaceChildren();
    say($("motion-msg"), "");
  }

  async load() {
    const id = this.store.setId;
    this.rows = new Map();
    this.shown = undefined;
    if (id) {
      try {
        const rows = await this.api.get(`/api/stroke-sets/${id}/motion`);
        if (id !== this.store.setId) return;
        this.rows = new Map(rows.map((r) => [r.id, r]));
      } catch (e) {
        say($("motion-msg"), e.status === 404 ? "No body pose yet: run Body pose." : `Could not load the motion: ${e.message}`, e.status !== 404);
        return;
      }
    }
    this.draw(this.player.shown);
  }

  draw(frame) {
    const t = frame / this.player.fps(), s = this.store.strokes.find((x) => x.start_s <= t && t <= x.end_s) || null;
    const r = s && this.rows.get(s.id);
    if (s !== this.shown) {
      this.shown = s;
      this.text(s, r);
    }
    this.canvas.hidden = !r;
    if (r) this.chart(s, r, t);
  }

  chart(s, r, now) {
    const c = this.canvas, k = devicePixelRatio, g = c.getContext("2d");
    if (c.width !== W * k) Object.assign(c, { width: W * k, height: H * k });
    g.clearRect(0, 0, c.width, c.height);
    const ts = r.series.t, span = ts.at(-1) || 1, x = (sec) => (sec / span) * c.width, y = (v) => c.height - 4 * k - v * (c.height - 8 * k);
    const vline = (sec, colour, dash) => {
      g.strokeStyle = colour;
      g.setLineDash(dash);
      g.beginPath();
      g.moveTo(x(sec), 0);
      g.lineTo(x(sec), c.height);
      g.stroke();
      g.setLineDash([]);
    };
    g.lineWidth = k;
    if (r.contact_s != null) vline(r.contact_s - s.start_s, token("--text"), [3 * k, 3 * k]);
    for (const [key, , colour] of CHAIN) {
      const v = r.series[key], top = Math.max(...v.map((a) => Math.abs(a ?? 0)));
      if (!top) continue;
      g.strokeStyle = g.fillStyle = token(colour);
      g.lineWidth = 2 * k;
      g.beginPath();
      let pen = false;
      v.forEach((a, i) => {
        if (a == null) return (pen = false);
        const px = x(ts[i]), py = y(Math.abs(a) / top);
        pen ? g.lineTo(px, py) : g.moveTo(px, py);
        pen = true;
      });
      g.stroke();
      const at = r.sequence?.[key];
      if (at != null) { // the peak the sequencing read, on the contact's clock
        g.beginPath();
        g.arc(x(r.contact_s + at - s.start_s), y(1), 3.5 * k, 0, 2 * Math.PI);
        g.fill();
      }
    }
    g.lineWidth = k;
    vline(now - s.start_s, token("--muted"), []);
  }

  text(s, r) {
    const rows = [];
    if (!s) say($("motion-msg"), "");
    else if (!r) say($("motion-msg"), `${typeInfo(s.type)[1]}: no motion for this stroke yet.`);
    else {
      const n = (v, unit, d = 0) => (v == null ? "—" : `${v.toFixed(d)}${unit}`);
      const order = r.sequence && CHAIN.filter(([k]) => r.sequence[k] != null)
        .map(([k, label]) => `${label} ${n(1000 * r.sequence[k], " ms")}`).join(", ");
      say($("motion-msg"), `${typeInfo(s.type)[1]} at ${s.start_s.toFixed(2)} s` +
        (r.proximal_to_distal == null ? "" : r.proximal_to_distal ? ": the chain fires in order" : ": the chain fires out of order"));
      if (order) rows.push(["Peaks", order]);
      rows.push(["Head speed", `${n(r.head_speed, " m/s", 1)} at contact, top ${n(r.head_speed_peak, "", 1)}`]);
      rows.push(["Swing path", n(r.swing_path_deg, "° upward")]);
      rows.push(["Racket drop", n(r.drop, "", 2)]);
      rows.push(["Lag", `${n(r.lag_forward_deg, "°")} swinging, ${n(r.lag_contact_deg, "°")} at contact`]);
      const pt = (p) => (p ? `${p[0].toFixed(2)} out, ${p[1].toFixed(2)} up` : "—");
      rows.push(["Contact", `${pt(r.contact_point)} from the hips`]);
      rows.push(["Finish", `${pt(r.finish)} from the shoulders`]);
    }
    $("motion-stats").replaceChildren(...rows.flatMap(([k, val]) => [
      Object.assign(document.createElement("dt"), { textContent: k }),
      Object.assign(document.createElement("dd"), { textContent: val })]));
  }
}

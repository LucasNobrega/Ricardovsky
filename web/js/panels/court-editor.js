// CourtEditor (TLD-0014): the line under the video describing the shot's court, and its corrections. Edit court
// makes the court canvas take the pointer: drag a point and release, the server re-fits a whole court through it.
import { $, say } from "../common.js";

export class CourtEditor {
  constructor(client, layer, player) {
    this.api = client;
    this.layer = layer;
    this.player = player;
    this.canvas = layer.canvas;
    layer.onShot = (s) => this.showShot(s);
    this.pointer();
    const button = (id, fn) => ($(id).onclick = (e) => { e.currentTarget.blur(); const s = this.shot(); if (s) fn(s); });
    $("court-edit").onclick = (e) => { e.currentTarget.blur(); this.setEditing(!layer.editing); };
    button("court-place", (s) => this.save(s, undefined, `/api/court-shots/${s.id}/reset`, "POST").then(() => this.setEditing(true)));
    button("court-reset", (s) => this.save(s, undefined, `/api/court-shots/${s.id}/reset`, "POST"));
    button("court-remove", (s) => this.save(s, { keypoints: null }));
  }

  open() { this.setEditing(false); }

  shot() { return this.layer.shotAt(this.player.shown); }

  describe(s) {
    const { model, shots } = this.layer;
    if (!model) return "";
    if (!shots.length) return "No court yet: run Court in the Pipeline panel below the video.";
    if (!s) return "";
    const n = shots.indexOf(s) + 1, range = `frames ${s.start_frame}–${s.end_frame - 1}`;
    const what = !s.keypoints ? (s.edited ? "no court (removed by you)" : "no court found")
      : s.edited ? `edited by you, ${s.pinned.length} point${s.pinned.length === 1 ? "" : "s"} placed`
      : `automatic, fit ${Math.round(100 * s.score)} %`;
    return `Court · shot ${n} of ${shots.length} (${range}) · ${what}`;
  }

  showShot(s) {
    say($("court-msg"), this.describe(s));
    $("court-tools").hidden = !s;
    if (!s) return;
    $("court-place").hidden = !!s.keypoints;
    $("court-remove").hidden = !s.keypoints;
    $("court-reset").hidden = !s.edited || !s.auto;
  }

  setEditing(on) {
    this.layer.editing = on;
    this.layer.drag = null;
    $("court-edit").setAttribute("aria-pressed", String(on));
    $("court-edit").textContent = on ? "Done editing" : "Edit court";
    this.canvas.classList.toggle("editing", on);
    if (on) {
      this.player.video.pause();
      $("court-on").checked = true; // editing a hidden court makes no sense
    }
    say($("court-hint"), on ? "Drag a point of the court to where that line corner is; the court re-fits on release. " +
      "Points you placed are filled. With 4 or more placed, the court goes exactly through them." : "");
    this.layer.changed();
  }

  async save(s, body, path = `/api/court-shots/${s.id}`, method = "PUT") {
    try {
      this.layer.replace(s, await this.api.request(method, path, body));
    } catch (e) {
      say($("court-msg"), `Not saved: ${e.message}`, true); // stays until the shot changes
      this.layer.changed();
    }
  }

  toSource(e) { // event -> source pixels
    const r = this.canvas.getBoundingClientRect(), k = this.layer.video.width / r.width;
    return [(e.clientX - r.left) * k, (e.clientY - r.top) * k];
  }

  nearest(s, e) { // the point within 14 CSS px of the pointer, or -1
    const [x, y] = this.toSource(e), reach = 14 * this.layer.video.width / this.canvas.getBoundingClientRect().width;
    let best = -1, dist = reach;
    s.keypoints.forEach(([px, py], i) => {
      const d = Math.hypot(px - x, py - y);
      if (d < dist) [best, dist] = [i, d];
    });
    return best;
  }

  pointer() { // only while editing (the canvas ignores the pointer otherwise, so clicks reach the video)
    const layer = this.layer, c = this.canvas;
    c.addEventListener("pointerdown", (e) => {
      const s = this.shot(), i = layer.editing && s?.keypoints ? this.nearest(s, e) : -1;
      if (i < 0) return;
      c.setPointerCapture(e.pointerId);
      layer.drag = { shot: s, i, kp: s.keypoints.map((p) => [...p]) };
      layer.changed();
    });
    c.addEventListener("pointermove", (e) => {
      if (!layer.drag) return;
      layer.drag.kp[layer.drag.i] = this.toSource(e);
      layer.changed();
    });
    c.addEventListener("pointerup", () => {
      if (!layer.drag) return;
      const { shot, i, kp } = layer.drag;
      layer.drag = null;
      this.save(shot, { keypoints: kp, pinned: [...new Set([...shot.pinned, i])] });
    });
    c.addEventListener("lostpointercapture", () => { // e.g. Escape out of the window: drop the drag
      layer.drag = null;
      layer.changed();
    });
  }
}

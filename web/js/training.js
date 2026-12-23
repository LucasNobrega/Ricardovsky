// Training data page (TLD-0026), the entry module: a frame decoded by the server, every object of the task in it as a box
// and its named points, drawn and edited on a canvas; saved whole per frame. The next frame is fetched while you label.
// Coordinates are source pixels. GET /api/labelling/tasks, {task}/next, {task}/{video}/{frame}, PUT the same, stats.
import { $, api, say, token } from "./common.js";
import { editPoint, fitBox, mark, moveRacket, updateRacket } from "./racket-geometry.js";
import { RacketPreview } from "./racket-preview.js";

const HIT = 8; // CSS pixels: how close the pointer grabs a point or a corner
const MARGIN = 0.25; // the room shown on each side of the frame, as a share of its width
const tasks = await api.get("/api/labelling/tasks");

class FrameEditor {
  constructor() {
    this.canvas = $("frame");
    this.task = Object.keys(tasks)[0];
    this.cur = null; // the frame shown: {video_id, filename, frame, fps, width, height, label, guess}
    this.img = null;
    this.objects = []; // [{box: [x0, y0, x1, y1], points: [[x, y, v] | null]}]
    this.source = "manual"; // "guess" while the guess is untouched
    this.sel = -1; // the selected object
    this.placing = null; // the point of the selected object the next click places
    this.undo = []; // the objects before each edit
    this.back = []; // the frames shown before, for Z on an untouched frame
    this.pre = null; // the next frame, fetched while this one is labelled
    this.asked = false; // N on an untouched guess asks once per visit
    this.outside = false; // room around the frame, for a racket it cuts
    this.view = this.home(); // zoom, and the source pixel at the canvas's top left
    this.drag = null;
    this.drafts = new Map();
    this.preview = new RacketPreview(api, () => this.draw());
    this.controls();
    this.pointer();
    new ResizeObserver(() => this.fit()).observe($("canvas-box"));
  }

  get points() { return tasks[this.task].points; }

  get margin() { return this.cur && this.outside ? Math.round(this.cur.width * MARGIN) : 0; }

  get frame() { return { width: this.cur.width, height: this.cur.height, margin: this.margin }; }

  home() { return { z: 1, ox: -this.margin, oy: -this.margin }; }

  showOutside(on) {
    if (!on && this.objects.some(o => o.points.some(p => p?.[2] === 0))) {
      say($("msg"), "This frame has points outside the picture. Move or remove them first.");
      on = true;
    }
    $("outside").checked = on;
    if (on === this.outside) return;
    this.outside = on;
    this.view = this.home();
    this.fit();
  }

  // Points outside the picture always need the room to be seen.
  reveal() { if (this.objects.some(o => o.points.some(p => p?.[2] === 0))) this.showOutside(true); }

  controls() {
    $("task").replaceChildren(...Object.entries(tasks).map(([k, t]) => new Option(t.label, k)));
    const reload = (e) => {
      e.target.blur();
      this.drafts.clear();
      this.back = [];
      this.carryOption();
      this.loadProgress();
      this.show(null, null, "Loading…", false);
      this.next();
    };
    $("task").onchange = (e) => { this.task = e.target.value; reload(e); };
    $("mode").onchange = reload;
    $("video").onchange = (e) => {
      const id = $("video").value;
      const url = new URL(location.href);
      if (id) url.searchParams.set("video", id);
      else url.searchParams.delete("video");
      history.replaceState(null, "", url);
      this.videoMode();
      reload(e);
    };
    $("video-search").oninput = () => {
      const terms = $("video-search").value.toLowerCase().trim().split(/\s+/);
      for (const option of $("video").options) {
        option.hidden = !!option.value && !terms.every(t => option.text.toLowerCase().includes(t));
      }
    };
    $("previous").onclick = () => this.seek((this.cur?.frame ?? this.total) - 1);
    $("forward").onclick = () => this.seek(this.cur.frame + 1);
    const slider = $("frame-slider"), number = $("frame-number");
    number.onfocus = () => number.select();
    slider.oninput = () => { number.value = slider.value; };
    slider.onchange = () => {
      slider.blur();
      this.seek(slider.valueAsNumber);
    };
    $("frame-timeline").onsubmit = (e) => {
      e.preventDefault();
      number.blur();
      this.seek(number.valueAsNumber);
    };
    $("save").onclick = () => this.save("done");
    $("none").onclick = () => this.saveEmpty();
    $("undo").onclick = () => this.undoOne();
    $("reset-zoom").onclick = () => this.resetZoom();
    $("skip").onclick = () => this.save("skipped");
    $("outside").checked = false; // a reload may restore the box, not the view
    $("outside").onchange = (e) => {
      e.target.blur();
      this.showOutside(e.target.checked);
    };
    document.addEventListener("keydown", (e) => this.key(e));
  }

  key(e) {
    if (this.drag || e.ctrlKey || e.metaKey || e.altKey || e.target.matches("select, input, textarea")) return;
    if ((e.key === " " || e.key === "Enter") && e.target.matches("button, summary")) return;
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key, n = Number(k);
    if ((k === "ArrowLeft" || k === "ArrowRight") && !$("frame-nav").hidden) {
      e.preventDefault();
      if (!e.repeat) $(k === "ArrowLeft" ? "previous" : "forward").click();
      return;
    }
    const keys = {
      n: () => this.save("done"), " ": () => this.save("done"), 0: () => this.saveEmpty(), r: () => this.resetZoom(),
      s: () => this.save("skipped"), o: () => this.showOutside(!this.outside), z: () => this.undoOne(),
      Delete: () => this.sel >= 0 && this.edit(() => { this.objects.splice(this.sel, 1); this.sel = -1; this.placing = null; }),
      Backspace: () => keys.Delete(), Escape: () => { this.placing = null; this.hint(); this.draw(); },
    };
    if (n >= 1 && n <= this.points.length && this.sel >= 0) keys[k] = () => { this.placing = n - 1; this.hint(); };
    if (!keys[k] || !this.cur) return;
    e.preventDefault();
    if (!e.repeat) keys[k]();
  }

  // --- frames ---
  query(pending) {
    const q = new URLSearchParams({ mode: $("mode").value });
    if ($("video").value) q.set("video", $("video").value);
    if (pending) q.set("pending_video", pending.video_id), q.set("pending_frame", pending.frame);
    return `/api/labelling/${this.task}/next?${q}`;
  }

  async fetchFrame(url) { // the frame's JSON and its picture, decoded; img null when the server can't decode the frame
    const f = await api.get(url), res = await fetch(`/api/videos/${f.video_id}/frames/${f.frame}.jpg`);
    return { f, img: res.ok ? await createImageBitmap(await res.blob()) : null };
  }

  async next(skipped = 0, saved = null) {
    const request = this.request = {};
    if (!skipped) say($("msg"), "");
    let got;
    try {
      got = await (this.pre || this.fetchFrame(this.query()));
      if (request !== this.request) return;
    } catch (e) {
      if (request !== this.request) return;
      this.pre = null;
      if (e.status === 404 && $("mode").value === "sequential" && e.message.includes("All frames reviewed")) {
        this.show(null, null, "All frames reviewed. Use ← to open the last frame.", false);
        $("previous").disabled = !this.total;
        return;
      }
      return this.show(null, null, e.status === 404 && $("mode").value !== "active" ? "No frames match this sampling mode. Select a video and choose Every frame to review adjacent frames." : `Could not load a frame: ${e.message}`);
    }
    if (!got.img) { // past the end of a file replaced by a shorter one (the server has corrected its length), or a bad frame
      this.pre = null;
      if (skipped >= 5) return this.show(null, null, `${got.f.filename}: its frames can't be decoded. Check the file, or pick another video.`);
      say($("msg"), `Skipped ${got.f.filename} frame ${got.f.frame}: it can't be decoded.`);
      return this.next(skipped + 1);
    }
    // The next frame is prefetched before the current label is saved.
    if (saved && saved.video === got.f.video_id && saved.frame + 1 === got.f.frame) {
      got.f.previous = saved.objects;
    }
    this.show(got.f, got.img);
  }

  async loadProgress() {
    const marks = this.marks = {};
    $("frame-progress").hidden = $("frame-marks").hidden = true;
    if ($("mode").value !== "sequential") return;
    try {
      const saved = await api.get(`/api/labelling/${this.task}/${$("video").value}/timeline`);
      if (marks !== this.marks) return;
      this.marks = { ...saved, ...marks };
      $("frame-progress").hidden = $("frame-marks").hidden = false;
      this.progress();
    } catch {
      if (marks === this.marks) say($("msg"), "Could not load timeline markers.", true);
    }
  }

  progress() {
    if ($("frame-progress").hidden || !this.total) return;
    const colors = { labelled: token("--ok"), empty: token("--accent"), skipped: token("--right"),
      draft: token("--racket"), unreviewed: token("--control") };
    const bar = $("frame-marks"), g = bar.getContext("2d");
    bar.width = Math.max(1, Math.round(bar.clientWidth * devicePixelRatio));
    const counts = { labelled: 0, empty: 0, skipped: 0, draft: 0, unreviewed: this.total };
    g.fillStyle = colors.unreviewed;
    g.fillRect(0, 0, bar.width, bar.height);
    const states = { ...this.marks };
    for (const [frame, draft] of this.drafts) if (draft.undo.length) states[frame] = "draft";
    if (this.cur && this.undo.length) states[this.cur.frame] = "draft";
    for (const [frame, status] of Object.entries(states)) {
      if (+frame >= this.total) continue;
      counts[status]++;
      counts.unreviewed--;
      g.fillStyle = colors[status];
      g.fillRect(Math.floor(frame * bar.width / this.total), 0, Math.ceil(bar.width / this.total), bar.height);
    }
    $("frame-progress").replaceChildren(...Object.entries(counts).map(([status, count]) => {
      const item = document.createElement("span");
      item.style.setProperty("--mark", colors[status]);
      item.textContent = `${count} ${status}${status === "draft" && count !== 1 ? "s" : ""}`;
      return item;
    }));
  }

  timeline(frame) {
    $("frame-timeline").hidden = $("mode").value !== "sequential" || !this.total;
    if ($("frame-timeline").hidden) return;
    $("frame-slider").max = $("frame-number").max = this.total - 1;
    $("frame-slider").value = $("frame-number").value = frame ?? 0;
    $("frame-end").textContent = `/ ${this.total - 1}`;
  }

  async seek(n) {
    if (this.drag) return;
    const request = this.request = {};
    if (n === this.cur?.frame) return this.timeline(n);
    try {
      const got = await this.fetchFrame(`/api/labelling/${this.task}/${$("video").value}/${n}`);
      if (request !== this.request) return;
      if (!got.img) throw new Error("Could not decode the image.");
      if (this.cur && (this.undo.length || this.cur.previous?.length)) {
        const { objects, source, sel, placing, undo } = this;
        this.drafts.set(this.cur.frame, { objects, source, sel, placing, undo });
      }
      say($("msg"), "");
      this.show(got.f, got.img);
    } catch (e) {
      if (request !== this.request) return;
      this.timeline(this.cur?.frame);
      say($("msg"), `Could not open frame ${n}. ${e.message}`, true);
    }
  }

  show(f, img, msg, error = true) {
    const sequential = $("mode").value === "sequential";
    $("frame-nav").hidden = !sequential;
    if (sequential && f?.total_frames) this.total = f.total_frames;
    this.timeline(f?.frame);
    $("previous").disabled = !f || f.frame === 0;
    $("forward").disabled = !f || f.frame + 1 >= this.total;
    this.drag = null;
    this.asked = false;
    $("point-tools").replaceChildren();
    $("place-hint").textContent = "";
    if (this.task !== "racket" || this.cur?.video_id !== f?.video_id) this.view = null;
    this.cur = f;
    this.view ??= this.home();
    this.img = img;
    this.pre = null;
    if (!f) {
      this.progress();
      say($("frame-info"), msg, error);
      return this.draw();
    }
    const l = f.label;
    const copy = !l && this.carryOption() && f.previous?.length === 1;
    this.objects = structuredClone(l ? l.objects : copy ? f.previous : f.guess);
    this.source = l ? l.source : copy ? "manual" : f.guess.length ? "guess" : "manual";
    Object.assign(this, { sel: copy ? 0 : -1, placing: null, undo: [] });
    const draft = sequential && this.drafts.get(f.frame);
    if (draft) Object.assign(this, draft);
    if (sequential) f.total_frames = this.total;
    say($("frame-info"), `${f.filename} · frame ${f.frame}${f.total_frames ? " / " + (f.total_frames - 1) : ""} · ${(f.frame / f.fps).toFixed(2)} s` +
      (f.reason ? " · " + f.reason : "") +
      (draft ? " · draft" : copy ? " · copied from previous frame" : l ? ` · already ${l.status === "skipped" ? "skipped" : "labelled"}` : f.guess.length ? " · the model's guess, dashed" : ""));
    this.reveal();
    this.fit();
    this.hint();
    this.pre = this.fetchFrame(this.query(f)); // the next one, while this one is labelled
    this.pre.catch(() => {}); // a failure shows when it's used
  }

  saveEmpty() {
    if (!this.cur || this.drag) return;
    this.edit(() => {
      this.objects = [];
      this.sel = -1;
      this.placing = null;
    });
    this.save("done", true);
  }

  async save(status, empty = false) {
    const f = this.cur;
    if (!f || this.drag) return;
    // N on frames nobody boxed once saved dozens as "no racket" with the racket in plain view
    if (status === "done" && !this.objects.length && !empty) return say($("msg"), "Nothing is boxed. 0 saves it as none here, S skips it.");
    if (status === "done" && this.source === "guess" && this.objects.length && !this.asked) {
      this.asked = true;
      return say($("msg"), "The guess unchanged: is every racket in the frame boxed? N again to save it.");
    }
    const request = this.request;
    const objects = structuredClone(this.objects);
    try {
      await api.put(`/api/labelling/${this.task}/${f.video_id}/${f.frame}`, { status, objects, source: this.source });
    } catch (e) {
      return say($("msg"), `Not saved: ${e.message}`, true);
    }
    if (request !== this.request) return;
    const n = objects.length, what = tasks[this.task].label.toLowerCase();
    this.drafts.delete(f.frame);
    this.marks[f.frame] = status === "skipped" ? "skipped" : n ? "labelled" : "empty";
    this.back.push([f.video_id, f.frame]);
    this.counts();
    await this.next(0, { video: f.video_id, frame: f.frame, objects: status === "done" ? objects : [] });
    say($("msg"), status === "skipped" ? "Skipped." : n ? `Saved ${n} ${what}${n > 1 ? "s" : ""}.` : "Saved: nothing to label.");
  }

  async undoOne() {
    if (this.drag) return;
    if (this.cur && this.undo.length) {
      Object.assign(this, this.undo.pop());
      this.asked = false;
      say($("msg"), "Edit undone.");
      this.reveal();
      this.hint();
      return this.draw();
    }
    const prev = this.back.pop();
    if (!prev) return say($("msg"), "Nothing to undo.");
    const shown = this.cur, img = this.img, request = this.request = {};
    try {
      const got = await this.fetchFrame(`/api/labelling/${this.task}/${prev[0]}/${prev[1]}`);
      if (request !== this.request) return;
      if (!got.img) return say($("msg"), `Frame ${prev[1]} can't be decoded any more.`, true);
      this.show(got.f, got.img);
      if (shown) this.pre = Promise.resolve({ f: shown, img });
    } catch (e) {
      say($("msg"), `Could not go back: ${e.message}`, true);
    }
  }

  remember() {
    const { objects, source, sel, placing } = this;
    this.undo.push(structuredClone({ objects, source, sel, placing }));
  }

  edit(fn) { // every change: undoable, and the guess is no longer the model's
    this.remember();
    fn();
    this.source = "manual";
    this.hint();
    this.draw();
  }

  hint() {
    this.progress();
    const o = this.objects[this.sel];
    let text = this.task === "racket" ? "Drag from head tip (1) to handle end (3) to start a racket." : "";
    if (o && this.task === "racket" && this.placing === 1 && o.points[0] && o.points[2]) {
      text = "Click the head base (2). It snaps to the axis. Middle-click if hidden.";
    } else if (this.drawingWidth()) {
      text = "Drag from head left (4) to head right (5), or click each side separately.";
    } else if (o && this.placing !== null) {
      text = `Click the ${tasks[this.task].point_labels[this.placing]} (${this.placing + 1}), middle-click if it is hidden. Esc stops.`;
    } else if (o) text = "Drag inside to move. Drag 1 or 3 to rotate and scale, 2 to slide the base, or 4 and 5 to adjust width.";
    $("place-hint").textContent = text;
    const tools = $("point-tools");
    tools.replaceChildren();
    if (!o) return;
    tasks[this.task].point_labels.forEach((label, k) => {
      const row = document.createElement("div"), point = o.points[k];
      const button = (title, action) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = title;
        b.setAttribute("aria-label", title + " " + label);
        b.onclick = action;
        row.append(b);
      };
      row.append(`${k + 1}. ${label}`);
      if (point) {
        if (point[2]) button(point[2] === 2 ? "Hide" : "Show", () => this.changePoint(this.sel, k, true));
        else row.append(Object.assign(document.createElement("span"), { textContent: "outside" }));
        button("Remove", () => this.changePoint(this.sel, k));
      } else {
        button("Place", () => { this.placing = k; this.hint(); });
      }
      tools.append(row);
    });
  }

  // --- view: canvas pixels <-> source pixels ---
  fit() {
    const box = $("canvas-box"), f = this.cur, k = devicePixelRatio;
    const w = box.clientWidth, m = 2 * this.margin, ratio = f ? (f.height + m) / (f.width + m) : 9 / 16;
    const h = f ? Math.min(w * ratio, innerHeight - 160) : w * ratio;
    const cw = Math.min(w, h / ratio);
    this.canvas.style.width = `${cw}px`;
    this.canvas.style.height = `${h}px`;
    this.canvas.width = Math.round(cw * k);
    this.canvas.height = Math.round(h * k);
    this.draw();
  }

  scale() { return this.cur ? (this.canvas.width / (this.cur.width + 2 * this.margin)) * this.view.z : 1; } // canvas pixels per source pixel

  toSrc(e) {
    const r = this.canvas.getBoundingClientRect(), s = this.scale(), k = devicePixelRatio;
    return [this.view.ox + ((e.clientX - r.left) * k) / s, this.view.oy + ((e.clientY - r.top) * k) / s];
  }

  clamp([x, y], m = this.margin) {
    return [Math.min(Math.max(x, -m), this.cur.width + m), Math.min(Math.max(y, -m), this.cur.height + m)];
  }

  // --- mouse ---
  pointer() {
    const c = this.canvas;
    c.addEventListener("pointerdown", (e) => this.down(e));
    c.addEventListener("mousedown", (e) => e.button === 1 && e.preventDefault()); // no autoscroll on middle-click
    c.addEventListener("pointermove", (e) => this.move(e));
    c.addEventListener("pointerup", (e) => this.up(e));
    c.addEventListener("pointercancel", () => {
      if (!this.drag) return;
      if (this.drag.kind !== "width") Object.assign(this, this.undo.pop());
      this.drag = null;
      this.hint();
      this.draw();
    });
    c.addEventListener("contextmenu", e => {
      e.preventDefault();
      if (!this.cur || this.drag) return;
      const hit = this.nearestPoint(this.toSrc(e));
      if (hit) this.changePoint(hit.i, hit.k);
    });
    c.addEventListener("wheel", (e) => this.zoom(e), { passive: false });
  }

  changePoint(i, k, toggle = false) {
    if (this.drag) return;
    const points = this.objects[i].points;
    this.edit(() => {
      if (toggle) points[k][2] = points[k][2] === 2 ? 1 : 2;
      else points[k] = null; // keep the task's fixed point order
      if (this.sel !== i) {
        this.sel = i;
        this.placing = null;
      }
    });
    const label = tasks[this.task].point_labels[k];
    say($("msg"), `${label} ${!points[k] ? "removed" : points[k][2] === 1 ? "hidden" : "visible"}. Z to undo.`);
  }

  nearestPoint(p) {
    let distance = HIT * devicePixelRatio / this.scale(), hit = null;
    this.objects.forEach((o, i) => o.points.forEach((q, k) => {
      if (!q) return;
      const d = Math.hypot(q[0] - p[0], q[1] - p[1]);
      if (d < distance || (hit && d === distance && i === this.sel)) {
        distance = d;
        hit = { i, kind: "point", k };
      }
    }));
    return hit;
  }

  hit(p) { // what is under the pointer: a point, a corner, a box (the selected one first)
    const point = this.nearestPoint(p);
    if (point) return point;
    const near = HIT * devicePixelRatio / this.scale(), d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
    const order = [...this.objects.keys()].sort((a, b) => (b === this.sel) - (a === this.sel));
    for (const i of order) {
      const o = this.objects[i], [x0, y0, x1, y1] = o.box;
      const corners = [[x0, y0], [x1, y0], [x0, y1], [x1, y1]], c = corners.findIndex((q) => d(q, p) < near);
      if (c >= 0) return { i, kind: "corner", c };
    }
    for (const i of order) {
      const [x0, y0, x1, y1] = this.objects[i].box;
      if (p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1) return { i, kind: "box" };
    }
    return null;
  }

  drawingWidth() {
    const o = this.objects[this.sel];
    return this.task === "racket" && this.placing === 3 && o && !o.points[3] && !o.points[4];
  }

  down(e) {
    const hidden = e.button === 1; // middle-click: the point is hidden, placed where it would be
    if (!this.cur || this.drag || (e.button !== 0 && !hidden)) return;
    const p = this.clamp(this.toSrc(e));
    const h = this.hit(p);
    if (this.placing !== null && this.sel >= 0 && (hidden || h?.kind !== "point" || h.i !== this.sel)) {
      if (!hidden && this.drawingWidth()) {
        this.canvas.setPointerCapture(e.pointerId);
        this.drag = { kind: "width", from: p, to: p };
        return;
      }
      return this.place(p, hidden);
    }
    if (hidden) return;
    this.canvas.setPointerCapture(e.pointerId);
    this.remember(); // a drag is one edit; a click that moves nothing is popped on up
    if (!h) return (this.drag = { kind: this.task === "racket" && !e.shiftKey ? "axis" : "new", from: p, to: p });
    this.sel = h.i;
    this.drag = { ...h, from: p, orig: structuredClone(this.objects[h.i]), moved: false };
    this.hint();
    this.draw();
  }

  place(p, hidden) {
    this.edit(() => {
      const o = this.objects[this.sel];
      const point = mark([...p, hidden ? 1 : 2], this.cur);
      if (this.task === "racket") {
        Object.assign(o, updateRacket(o, editPoint(o.points, this.placing, point, this.frame), this.cur));
      } else o.points[this.placing] = point;
      const rest = o.points.findIndex((q, k) => k > this.placing && !q);
      this.placing = rest >= 0 ? rest : null;
    });
  }

  move(e) {
    const d = this.drag;
    if (!this.cur) return;
    const p = this.clamp(this.toSrc(e));
    if (!d) {
      const hit = this.hit(p);
      this.canvas.style.cursor = hit?.kind === "point" ? "grab" : this.placing !== null ? "crosshair"
        : hit?.kind === "box" ? "move" : hit ? ([0, 3].includes(hit.c) ? "nwse-resize" : "nesw-resize") : "crosshair";
      return;
    }
    if (d.to) {
      d.to = p;
      return this.draw();
    }
    const o = this.objects[d.i], dx = p[0] - d.from[0], dy = p[1] - d.from[1];
    d.moved = true;
    if (d.kind === "point") {
      const point = [...p, d.orig.points[d.k][2]];
      if (this.task === "racket") {
        Object.assign(o, updateRacket(d.orig, editPoint(d.orig.points, d.k, point, this.frame), this.cur));
      } else o.points[d.k] = point;
    } else if (d.kind === "box") {
      // A point can sit outside a resized box. Keep the whole annotation in view.
      const [x0, y0, x1, y1] = d.orig.box;
      const points = d.orig.points.filter(Boolean);
      const xs = [x0, x1, ...points.map(q => q[0])], ys = [y0, y1, ...points.map(q => q[1])];
      const m = this.margin;
      const mx = Math.min(Math.max(dx, -m - Math.min(...xs)), this.cur.width + m - Math.max(...xs));
      const my = Math.min(Math.max(dy, -m - Math.min(...ys)), this.cur.height + m - Math.max(...ys));
      Object.assign(o, moveRacket(d.orig, mx, my, this.cur));
    } else { // a corner: the opposite one stays, and the box stays in the picture
      const q = this.clamp(p, 0);
      const b = d.orig.box, ax = d.c % 2 ? b[0] : b[2], ay = d.c < 2 ? b[3] : b[1];
      o.box = [Math.min(ax, q[0]), Math.min(ay, q[1]), Math.max(ax, q[0]), Math.max(ay, q[1])];
    }
    this.draw();
  }

  up(e) {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (d.to) d.to = this.clamp(this.toSrc(e));
    if (d.kind === "axis" || d.kind === "width") {
      const point = p => mark([...p, 2], this.cur);
      const a = point(d.from), b = point(d.to);
      const short = Math.hypot(a[0] - b[0], a[1] - b[1]) < 2;
      if (d.kind === "width") {
        if (short) return this.place(d.from, false);
        this.edit(() => {
          const o = this.objects[this.sel];
          this.objects[this.sel] = updateRacket(o, [...o.points.slice(0, 3), a, b], this.cur);
          this.placing = null;
        });
        return;
      }
      if (short) {
        this.undo.pop();
        this.sel = -1;
      } else {
        const points = [a, null, b, null, null];
        this.objects.push({points, box: fitBox(points, this.cur)});
        this.sel = this.objects.length - 1;
        this.placing = 1;
        this.source = "manual";
      }
    } else if (d.kind === "new") {
      const a = this.clamp(d.from, 0), b = this.clamp(d.to, 0);
      const [x0, x1] = [a[0], b[0]].sort((p, q) => p - q), [y0, y1] = [a[1], b[1]].sort((p, q) => p - q);
      if (x1 - x0 < 2 || y1 - y0 < 2) { // a click on empty space: deselect
        this.undo.pop();
        this.sel = -1;
      } else {
        this.objects.push({ box: [x0, y0, x1, y1].map((v) => Math.round(v * 10) / 10), points: this.points.map(() => null) });
        this.sel = this.objects.length - 1;
        this.placing = 0;
        this.source = "manual";
      }
    } else if (!d.moved) {
      this.undo.pop();
      if (this.placing !== null && d.kind === "point") return this.place(d.from, false);
    } else {
      const o = this.objects[d.i];
      o.box = o.box.map((v) => Math.round(v * 10) / 10);
      o.points = o.points.map((q) => q && mark(q, this.cur));
      this.source = "manual";
    }
    this.hint();
    this.draw();
  }

  resetZoom() {
    this.view = this.home();
    this.draw();
  }

  zoom(e) {
    if (!this.cur) return;
    e.preventDefault();
    const [sx, sy] = this.toSrc(e), z = Math.min(Math.max(this.view.z * (e.deltaY < 0 ? 1.25 : 0.8), 1), 12);
    const r = this.canvas.getBoundingClientRect(), k = devicePixelRatio, m = this.margin, s = (this.canvas.width / (this.cur.width + 2 * m)) * z;
    const maxX = this.cur.width + m - this.canvas.width / s, maxY = this.cur.height + m - this.canvas.height / s;
    this.view = { z, ox: Math.min(Math.max(sx - ((e.clientX - r.left) * k) / s, -m), maxX),
      oy: Math.min(Math.max(sy - ((e.clientY - r.top) * k) / s, -m), maxY) };
    this.draw();
  }

  // --- drawing ---
  draw() {
    const g = this.canvas.getContext("2d"), c = this.canvas;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, c.width, c.height);
    this.preview.frame(this.cur);
    if (!this.cur || !this.img) return;
    const s = this.scale(), k = devicePixelRatio;
    g.setTransform(s, 0, 0, s, -this.view.ox * s, -this.view.oy * s);
    g.drawImage(this.img, 0, 0);
    const colour = token("--racket"), line = (w) => (g.lineWidth = (w * k) / s);
    if (this.margin) {
      line(1);
      g.strokeStyle = token("--muted");
      g.strokeRect(0, 0, this.cur.width, this.cur.height);
    }
    const segment = (a, b) => {
      if (!a || !b) return;
      g.beginPath();
      g.moveTo(a[0], a[1]);
      g.lineTo(b[0], b[1]);
      for (const [w, col] of [[3, token("--outline")], [1.5, colour]]) {
        line(w);
        g.strokeStyle = col;
        g.stroke();
      }
    };
    this.objects.forEach((o, i) => {
      const [x0, y0, x1, y1] = o.box;
      g.setLineDash(this.source === "guess" ? [(6 * k) / s, (4 * k) / s] : []);
      for (const [w, col] of [[4, token("--outline")], [i === this.sel ? 2.5 : 1.5, colour]]) {
        line(w);
        g.strokeStyle = col;
        g.strokeRect(x0, y0, x1 - x0, y1 - y0);
      }
      if (this.task === "racket") {
        line(1.5);
        g.strokeStyle = colour;
        this.preview.draw(g, o, segment, !!this.drag, i === Math.max(0, this.sel));
      }
      g.setLineDash([]);
      o.points.forEach((q, n) => {
        if (!q) return;
        g.beginPath();
        g.arc(q[0], q[1], (4 * k) / s, 0, 2 * Math.PI);
        g.fillStyle = q[2] === 2 ? colour : token("--bg"); // hidden: hollow
        g.fill();
        line(1.5);
        g.strokeStyle = q[2] === 2 ? token("--outline") : colour;
        g.stroke();
        g.font = `${(12 * k) / s}px system-ui`;
        g.fillStyle = token("--text");
        g.fillText(q[2] ? String(n + 1) : `${n + 1} out`, q[0] + (6 * k) / s, q[1] - (6 * k) / s);
      });
    });
    const d = this.drag;
    if (d?.kind === "axis" || d?.kind === "width") segment(d.from, d.to);
    if (d?.kind === "new") {
      line(1.5);
      g.strokeStyle = colour;
      g.strokeRect(d.from[0], d.from[1], d.to[0] - d.from[0], d.to[1] - d.from[1]);
    }
  }

  // --- counts and videos ---
  async counts() {
    let rows;
    try {
      rows = await api.get(`/api/labelling/${this.task}/stats`);
    } catch {
      return;
    }
    const sum = (key) => rows.reduce((t, r) => t + r[key], 0);
    $("totals").textContent = `${sum("done") + sum("empty")} frames labelled (${sum("empty")} with nothing in them), ` +
      `${sum("skipped")} skipped, ${sum("objects")} ${tasks[this.task].label.toLowerCase()}s.`;
    $("counts").replaceChildren(...rows.map((r) => {
      const tr = document.createElement("tr");
      for (const v of [r.filename, r.done, r.empty, r.skipped, r.objects]) tr.append(Object.assign(document.createElement("td"), { textContent: v }));
      return tr;
    }));
  }

  carryOption() {
    const enabled = this.task === "racket" && $("mode").value === "sequential" && !!$("video").value;
    $("carry-option").hidden = !enabled;
    return enabled && $("carry").checked;
  }

  videoMode() {
    const selected = !!$("video").value;
    this.total = this.lengths.get($("video").value);
    $("mode").querySelector('[value="sequential"]').disabled = !selected;
    $("mode").value = selected ? "sequential" : "random";
    this.carryOption();
  }

  async videos() {
    const vs = await api.get("/api/videos");
    const available = vs.filter(v => v.exists).sort((a, b) => a.filename.localeCompare(b.filename));
    this.lengths = new Map(available.map(v => [String(v.id), Math.round(v.fps * v.duration_s)]));
    $("video").append(...available.map(v => new Option(v.filename, v.id)));
    const id = new URLSearchParams(location.search).get("video");
    if (available.some(v => String(v.id) === id)) $("video").value = id;
    this.videoMode();
  }
}

const editor = new FrameEditor();
await editor.videos();
editor.loadProgress();
editor.counts();
editor.next();

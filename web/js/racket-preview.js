// Preview strategies are read-only. The numbered dots always come from the original label.
import { geometry, traceHead } from "./racket-geometry.js";

function projected({g, points, segment}) {
  g.beginPath();
  if (traceHead(g, geometry(points))) g.stroke();
  segment(points[0], points[2]);
  segment(points[3], points[4]);
}

function ellipse({g, points, segment}) {
  const [tip, base, butt, left, right] = points;
  if (tip && base && left && right) {
    const dx = base[0] - tip[0], dy = base[1] - tip[1];
    g.beginPath();
    g.ellipse((tip[0] + base[0])/2, (tip[1] + base[1])/2, Math.hypot(dx, dy)/2,
      Math.hypot(left[0] - right[0], left[1] - right[1])/2, Math.atan2(dy, dx), 0, 2*Math.PI);
    g.stroke();
  }
  segment(tip, base);
  segment(base, butt);
  segment(left, right);
}

function path(g, points, closed = true) {
  g.beginPath();
  g.moveTo(...points[0]);
  for (let i = 1; i < points.length; i++) g.lineTo(...points[i]);
  if (closed) g.closePath();
  g.stroke();
}

function rigid(ctx) {
  const {g, fit} = ctx;
  if (!fit) return projected(ctx);
  const [near, far] = fit.rotation[2][2] < 0 ? [fit.front, fit.back] : [fit.back, fit.front];
  g.save();
  g.globalAlpha = .45;
  path(g, far);
  for (let i = 0; i < near.length; i += 10) path(g, [near[i], far[i]], false);
  g.restore();
  path(g, near);
  path(g, fit.throat, false);
  path(g, fit.grip);
}

const strategies = new Map([["ellipse_2d", ellipse], ["projected_2d", projected], ["rigid_3d", rigid]]);

export class RacketPreview {
  constructor(api, redraw) {
    this.api = api;
    this.redraw = redraw;
    this.mode = document.getElementById("racket-renderer");
    this.focal = document.getElementById("racket-focal");
    this.note = document.getElementById("racket-fit");
    this.cache = new WeakMap();
    const saved = localStorage.getItem("racketRenderer");
    if (strategies.has(saved)) this.mode.value = saved;
    this.mode.onchange = () => {
      localStorage.setItem("racketRenderer", this.mode.value);
      this.mode.blur();
      redraw();
    };
    this.focal.onchange = () => {
      if (!this.focal.validity.valid) this.focal.value = "";
      if (this.video) localStorage.setItem("racketFocal-" + this.video, this.focal.value);
      this.focal.blur();
      redraw();
    };
  }

  frame(frame) {
    if (frame && frame.video_id !== this.video) {
      this.video = frame.video_id;
      this.focal.value = localStorage.getItem("racketFocal-" + this.video) ?? "";
    }
    this.current = frame;
    this.note.textContent = "";
    document.getElementById("focal-control").hidden = this.mode.value !== "rigid_3d";
    if (!frame) return;
    const auto = frame.court_focal_px || frame.width;
    this.focal.placeholder = auto + (frame.court_focal_px ? " · court" : " · assumed");
    this.pixels = this.focal.valueAsNumber || auto;
  }

  // One request per completed edit. An older response can only update its own cache entry.
  request(obj) {
    const {width, height} = this.current;
    const body = {width, height, focal: this.pixels, points: obj.points.map(([x, y]) => [x, y])};
    const key = JSON.stringify(body), previous = this.cache.get(obj);
    if (previous?.key === key) return previous;
    const entry = {key, message: "Fitting 3D…"};
    this.cache.set(obj, entry);
    this.api.post("/api/labelling/racket/project", body).then(fit => {
      entry.fit = fit;
      entry.message = fit ? `3D fit · ${fit.error.toFixed(1)} px RMS${fit.ambiguous ? " · angle ambiguous" : ""}`
        : "Unstable 3D fit · showing projected 2D";
    }).catch(() => {
      entry.message = "3D unavailable · showing projected 2D";
    }).finally(() => {
      if (this.cache.get(obj) === entry) this.redraw();
    });
    return entry;
  }

  draw(g, obj, segment, dragging, selected) {
    const render = strategies.get(this.mode.value);
    let entry;
    if (render === rigid && !dragging && obj.points.every(Boolean)) entry = this.request(obj);
    if (selected && render === rigid) {
      this.note.textContent = entry?.message ?? (dragging ? "Release to fit 3D" : "Place all five points to fit 3D");
    }
    render({g, points: obj.points, segment, fit: entry?.fit});
  }
}

// Overlay (TLD-0015): the box over the picture, its canvases and the layer toggles. A layer is one class with
// load(video) and draw(frame); the overlay clears the canvases and draws every layer, in the order they were added.
import { $, CONFIG } from "./common.js";

export class Layer {
  constructor(canvasId = null) {
    this.canvas = canvasId && $(canvasId); // null: a layer of DOM elements
    this.overlay = null; // set by Overlay.add
  }

  async load() {} // load(video): fetch the video's data, then changed()

  draw() {} // draw(frame): on this.canvas, already cleared

  changed() { this.overlay?.draw(); } // its data changed: redraw the overlay

  get g() { return this.canvas.getContext("2d"); }
}

// [checkbox, localStorage key, first-visit default from [ui] layers]
const TOGGLES = [["overlay-on", "overlay", "overlay"], ["skeleton-on", "skeleton", "skeleton"], ["raw-on", "rawPoints", "raw_points"],
  ["court-on", "court", "court"], ["ball-on", "ball", "ball"], ["racket-on", "racket", "racket"]];

export class Overlay {
  constructor(player) {
    this.player = player;
    this.layers = [];
    player.frameListeners.push((f) => this.draw(f));
    new ResizeObserver(() => this.fit()).observe(player.video);
    player.video.addEventListener("loadedmetadata", () => this.fit());
    for (const [id, key, setting] of TOGGLES) { // kept across reloads
      $(id).checked = (localStorage.getItem(key) ?? (CONFIG.ui.layers[setting] ? "1" : "0")) === "1";
      $(id).onchange = (e) => { localStorage.setItem(key, e.target.checked ? "1" : "0"); this.draw(); };
    }
  }

  add(...layers) {
    for (const l of layers) l.overlay = this;
    this.layers.push(...layers);
    return this;
  }

  open(video) {
    for (const l of this.layers) l.load(video);
  }

  get canvases() { return [...new Set(this.layers.map((l) => l.canvas).filter(Boolean))]; }

  fit() { // #overlay = the picture's box inside <video> (object-fit: contain letterboxes it)
    const v = this.player.video, W = v.clientWidth, H = v.clientHeight, vw = v.videoWidth || W, vh = v.videoHeight || H;
    const k = Math.min(W / vw, H / vh), w = vw * k, h = vh * k;
    Object.assign($("overlay").style, { left: `${(W - w) / 2}px`, top: `${(H - h) / 2}px`, width: `${w}px`, height: `${h}px` });
    for (const c of this.canvases) { // device pixels, so lines stay sharp on HiDPI screens
      c.width = Math.round(w * devicePixelRatio);
      c.height = Math.round(h * devicePixelRatio);
    }
    this.draw();
  }

  draw(f = this.player.shown) {
    for (const c of this.canvases) c.getContext("2d").clearRect(0, 0, c.width, c.height);
    for (const l of this.layers) l.draw(f);
  }
}

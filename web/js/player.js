// Player (TLD-0004, TLD-0015): the <video>, its frames, seeking and the transport controls. Frame i covers
// [i/fps, (i+1)/fps). Seeking to the exact boundary can show frame i-1, so frame seeks land on the midpoint; marks
// store the frame's start i/fps (epsilon absorbs float error on reload).
import { $, CONFIG } from "./common.js";

export class Player {
  constructor(video) {
    this.video = video;
    this.meta = null; // the video row shown (GET /api/videos)
    this.shown = 0; // the frame on screen
    this.frameListeners = []; // fn(frame), on every frame shown
    this.tickListeners = []; // fn(seconds), on every clock update
    for (const ev of ["timeupdate", "seeked", "play", "pause", "loadedmetadata"]) video.addEventListener(ev, () => this.render());
    // the overlay follows the frame on screen: rVFC's mediaTime is that frame's timestamp (≈ i/fps, so round, not
    // floor). seeked covers paused seeks; timeupdate is the fallback where rVFC is missing.
    video.addEventListener("seeked", () => this.frame(this.frameOf(video.currentTime)));
    if ("requestVideoFrameCallback" in video) {
      const onFrame = (now, m) => { this.render(); this.frame(Math.round(m.mediaTime * this.fps())); video.requestVideoFrameCallback(onFrame); };
      video.requestVideoFrameCallback(onFrame);
    } else {
      video.addEventListener("timeupdate", () => this.frame(this.frameOf(video.currentTime)));
    }
    video.addEventListener("error", () => {
      if (this.meta && video.getAttribute("src")) {
        this.show(false, `This browser can't play ${this.meta.filename}. Convert it to H.264 MP4, e.g. ` +
          "ffmpeg -i input -c:v libx264 -c:a aac output.mp4, then reload.");
      }
    });
    this.controls();
  }

  controls() {
    $("play").onclick = () => this.toggle();
    this.video.onclick = () => this.toggle();
    $("prev-frame").onclick = () => this.step(-1);
    $("next-frame").onclick = () => this.step(1);
    $("back-1s").onclick = () => this.seek(this.video.currentTime - 1);
    $("fwd-1s").onclick = () => this.seek(this.video.currentTime + 1);
    $("speed").replaceChildren(...CONFIG.ui.playback_rates.map((r) => new Option(`${r}×`, r, r === 1, r === 1)));
    $("speed").onchange = (e) => (this.video.playbackRate = Number(e.target.value));
    $("seek").oninput = (e) => this.seek(Number(e.target.value));
  }

  open(v) { // a video was selected: it opens on frame 0
    this.meta = v;
    this.shown = 0;
    this.video.pause();
    if (!v.exists) {
      this.video.removeAttribute("src");
      this.video.load();
      this.show(false, `${v.filename} is missing from data/. Put the file back and reload.`);
    } else {
      this.video.src = `/api/videos/${v.id}/file`;
      this.video.playbackRate = Number($("speed").value);
      this.show(true, "");
    }
    this.render();
  }

  show(on, msg) { // the player, or a message in its place
    $("player").hidden = !on;
    $("viewer-msg").hidden = on;
    $("viewer-msg").textContent = msg;
  }

  fps() { return this.meta?.fps || 30; }
  duration() { return Number.isFinite(this.video.duration) ? this.video.duration : this.meta?.duration_s || 0; }
  frameOf(t) { return Math.floor(t * this.fps() + 1e-6); }
  seekFrame(i) { this.seek((i + 0.5) / this.fps()); }
  seek(t) { this.video.currentTime = Math.min(Math.max(t, 0), this.duration()); }

  step(n) {
    this.video.pause();
    this.seekFrame(this.frameOf(this.video.currentTime) + n);
  }

  toggle() {
    if (this.video.paused) return this.video.play();
    this.video.pause();
    // after a pause currentTime can sit in the frame before or after the one on screen: land on the frame shown
    // (rVFC's), so the clock, the marks and the overlay all agree with the picture
    if ("requestVideoFrameCallback" in this.video) this.seekFrame(this.shown);
  }

  changeSpeed(dir) {
    const s = $("speed");
    s.selectedIndex = Math.min(Math.max(s.selectedIndex + dir, 0), s.options.length - 1);
    this.video.playbackRate = Number(s.value);
  }

  frame(f) {
    this.shown = f;
    for (const fn of this.frameListeners) fn(f);
  }

  render() { // the clock, the seek bar and the play button
    const t = this.video.currentTime, seekBar = $("seek");
    seekBar.max = this.duration();
    seekBar.value = t;
    seekBar.setAttribute("aria-valuetext", `${t.toFixed(2)} seconds`);
    $("clock").textContent = `${t.toFixed(2)} / ${this.duration().toFixed(2)} s · frame ${this.frameOf(t)}`;
    $("play").textContent = this.video.paused ? "Play" : "Pause";
    for (const fn of this.tickListeners) fn(t);
  }
}

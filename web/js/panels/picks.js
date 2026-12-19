// PlayerPicker (#49, TLD-0023): "Pick near player" / "Pick far player", then a click on the video: the pose step follows
// the person under each click instead of choosing by size, so a coach or a line judge is never taken. Several picks per
// player are fine (one per camera shot, or where the track was lost).
import { $, say } from "../common.js";

const NAMES = { near: "near player", far: "far player" };

export class PlayerPicker {
  constructor(client, player, canvas) {
    this.api = client;
    this.player = player;
    this.canvas = canvas; // the top overlay canvas, which takes the pointer only while picking
    this.video = null;
    this.half = null; // "near" or "far" while picking
    for (const half of ["near", "far"]) $(`pick-${half}`).onclick = (e) => { e.currentTarget.blur(); this.start(this.half === half ? null : half); };
    $("pick-clear").onclick = (e) => { e.currentTarget.blur(); this.save({ near: [], far: [] }); };
    canvas.addEventListener("pointerdown", (e) => this.pick(e));
  }

  open(v) {
    this.video = v;
    this.start(null);
    this.show();
  }

  start(half) {
    this.half = half;
    for (const h of ["near", "far"]) $(`pick-${h}`).setAttribute("aria-pressed", String(h === half));
    this.canvas.classList.toggle("picking", !!half);
    if (half) {
      this.player.video.pause();
      say($("pick-msg"), `Click on the ${NAMES[half]} in the picture.`);
    } else this.show();
  }

  show() {
    const v = this.video, p = v?.picks;
    $("pick-clear").hidden = !p || !(p.near.length + p.far.length);
    if (!v) return;
    const list = (half) => p[half].length ? `${NAMES[half]} at ${p[half].map(([f]) => `${(f / v.fps).toFixed(2)} s`).join(", ")}` : "";
    const picked = ["near", "far"].map(list).filter(Boolean).join("; ");
    say($("pick-msg"), picked ? `Picked: ${picked}. Run Body pose to follow them.` : "");
  }

  pick(e) {
    if (!this.half) return;
    const r = this.canvas.getBoundingClientRect(), k = this.video.width / r.width; // CSS px -> source pixels
    const click = [this.player.shown, (e.clientX - r.left) * k, (e.clientY - r.top) * k];
    const half = this.half;
    this.start(null);
    this.save({ ...this.video.picks, [half]: [...this.video.picks[half], click] });
  }

  async save(picks) {
    try {
      this.video.picks = (await this.api.request("PUT", `/api/videos/${this.video.id}/picks`, picks)).picks;
      this.show();
    } catch (e) {
      say($("pick-msg"), `Not saved: ${e.message}`, true);
    }
  }
}

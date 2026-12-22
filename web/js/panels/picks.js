// PlayerPicker (#49, TLD-0023; TLD-0041): "Select player" boxes the people the pose file knows in this frame, and a
// click on one (or its letter under the picture) makes the pose step follow them instead of the largest person.
// Several selections per player are fine: one per camera shot, or where the track was lost.
import { $, say, token } from "../common.js";
import { Layer } from "../overlay.js";
import { gaps, pointOn, under } from "../people.js";

const NAMES = { near: "player", far: "far player" };
const HALVES = Object.keys(NAMES);
const RERUN = "run Body pose, then Ball and racket, then Strokes in the Pipeline panel";

export class PlayerPicker extends Layer {
  constructor(client, player, skeleton, canvasId) {
    super(canvasId); // the top canvas, which takes the pointer only while selecting
    this.api = client;
    this.player = player;
    this.skeleton = skeleton; // its pose file lists the people
    this.video = null;
    this.half = null; // "near" or "far" while selecting
    this.hot = -1; // the person whose button is under the pointer or the focus
    skeleton.onLoad = () => this.show();
    for (const half of HALVES) $(`pick-${half}`).onclick = (e) => { e.currentTarget.blur(); this.start(this.half === half ? null : half); };
    $("pick-clear").onclick = (e) => { e.currentTarget.blur(); this.save({ near: [], far: [] }); };
    $("pick-gap").onclick = (e) => { e.currentTarget.blur(); this.nextGap(); };
    this.canvas.addEventListener("pointerdown", (e) => this.click(e));
    this.canvas.addEventListener("pointermove", (e) => this.half && this.highlight(this.point(e).i));
    document.addEventListener("keydown", (e) => { // before the page's own Esc
      if (!this.half || e.key !== "Escape") return;
      e.stopPropagation();
      this.start(null);
    }, true);
  }

  open(v) {
    this.video = v;
    this.start(null);
  }

  // the pose file's measured frame for frame f (TLD-0040)
  measured(f) { return f - f % (this.skeleton.pose?.params?.stride ?? 1); }

  // everybody detected in frame f, left to right, who can be told apart by a click; null: the file doesn't list them
  people(f) {
    const all = this.skeleton.pose?.detections;
    if (!all) return null;
    const here = all[this.measured(f)] ?? [];
    return here.map((p, i) => ({ box: p.box, at: pointOn(here, i) })).filter((p) => p.at).sort((a, b) => a.box[0] - b.box[0]);
  }

  // the clicks on this half that belong to another frame: another shot, or another person
  others(half) { return this.video.picks[half].filter(([f]) => this.measured(f) !== this.measured(this.player.shown)); }

  start(half) {
    this.half = half;
    this.hot = -1;
    if (half && !this.player.video.paused) this.player.toggle(); // lands on the frame shown
    for (const h of HALVES) $(`pick-${h}`).setAttribute("aria-pressed", String(h === half));
    this.canvas.classList.toggle("picking", !!half);
    $("pick-people").hidden = !half;
    $("pick-replace").checked = false;
    this.show();
  }

  ask(people) { // what to click, and a button per person
    const n = people?.length ?? 0, list = $("pick-list");
    const text = !people ? `Click the ${NAMES[this.half]} in the picture. Nobody is highlighted: the pose file of this video doesn't list the people in it.`
      : n ? `Click the ${NAMES[this.half]}, or choose a letter. Esc cancels.` : "Nobody was detected in this frame. Step to a frame where the player is clear.";
    if ($("pick-ask").textContent !== text) say($("pick-ask"), text); // once, not on every frame drawn
    $("pick-replace").parentElement.hidden = !this.others(this.half).length;
    if (list.children.length === n) return; // stepping keeps the focus
    list.replaceChildren(...Array.from({ length: n }, (_, i) => {
      const b = Object.assign(document.createElement("button"), { type: "button", textContent: letter(i) });
      b.setAttribute("aria-label", `Person ${letter(i)}`);
      b.onclick = () => this.choose(this.people(this.player.shown)[i].at);
      b.onpointerenter = b.onfocus = () => this.highlight(i);
      b.onpointerleave = b.onblur = () => this.highlight(-1);
      return b;
    }));
  }

  highlight(i) {
    if (i === this.hot) return;
    this.hot = i;
    this.changed();
  }

  show() { // who is selected, and what is left to do
    this.changed();
    const v = this.video;
    if (!v) return;
    const pose = this.skeleton.pose, picks = v.picks, used = pose?.params?.picks ?? { near: [], far: [] };
    const some = picks.near.length + picks.far.length > 0;
    const same = pose && HALVES.every((h) => JSON.stringify(picks[h]) === JSON.stringify(used[h]));
    $("pick-clear").hidden = !some;
    $("picks").replaceChildren(...HALVES.flatMap((half) => picks[half].map((pick) => {
      const li = document.createElement("li"), at = `${(pick[0] / v.fps).toFixed(2)} s`;
      const button = (text, label, onclick) => {
        const b = Object.assign(document.createElement("button"), { type: "button", textContent: text, onclick });
        b.setAttribute("aria-label", label);
        li.append(b);
      };
      const name = NAMES[half][0].toUpperCase() + NAMES[half].slice(1);
      button(`${name} at ${at}`, `Go to the ${NAMES[half]} selected at ${at}`, () => { this.player.video.pause(); this.player.seekFrame(pick[0]); });
      button("×", `Remove the ${NAMES[half]} selected at ${at}`, () => this.save({ ...picks, [half]: picks[half].filter((p) => p !== pick) }));
      return li;
    })));
    this.lost = same && picks.near.length ? gaps(pose.smooth, v.fps) : [];
    $("pick-gap").hidden = !this.lost.length;
    const [mode, detail] = pose === undefined ? ["", ""] : this.state(pose, some, same); // undefined: still loading
    say($("pick-mode"), mode);
    say($("pick-msg"), detail);
    $("pick-bar").hidden = !some && !detail; // plain automatic tracking keeps its line for the timeline
  }

  state(pose, some, same) { // [on the picture, under it]
    if (!some) return same || !pose ? ["Automatic: largest person", ""] : ["Automatic, not applied yet", `To apply it, ${RERUN}.`];
    if (!same) return ["Selected, not tracked yet", `To track the selection, ${RERUN}. A camera cut or somebody in front can end the tracking: select the player once per shot.`];
    if (this.video.picks.far.length && !pose.far) return ["Far player not tracked", `The far player needs a court: run Court first, then ${RERUN}.`];
    const n = this.lost.length, seconds = this.lost.reduce((s, [a, b]) => s + b - a + 1, 0) / this.video.fps;
    return ["Tracking your selection", !n ? "" : `Lost for ${seconds.toFixed(0)} s in ${n} place${n > 1 ? "s" : ""}: ` +
      `a cut, somebody in front, or out of the picture. If the player is there, select them again, then ${RERUN}.`];
  }

  nextGap() { // half a second in: right after a cut the tracker doesn't know anybody yet
    const f = this.player.frameOf(this.player.video.currentTime), later = Math.round(this.video.fps / 2);
    const [a] = this.lost.find(([from]) => from + later > f) ?? this.lost[0];
    this.player.video.pause();
    this.player.seekFrame(a + later);
  }

  point(e) { // CSS px -> source pixels, and the person there
    const r = this.canvas.getBoundingClientRect(), k = this.video.width / r.width;
    const at = [(e.clientX - r.left) * k, (e.clientY - r.top) * k], people = this.people(this.player.shown);
    return { at, known: !!people, i: under(people ?? [], ...at) };
  }

  click(e) {
    if (!this.half) return;
    const { at, known, i } = this.point(e);
    if (known && i < 0) return say($("pick-ask"), "Nobody was detected there. Click a person with a box, or step to another frame.", true);
    this.choose(at);
  }

  choose(at) {
    const half = this.half, kept = $("pick-replace").checked ? [] : this.others(half);
    const picks = { ...this.video.picks, [half]: [...kept, [this.measured(this.player.shown), ...at]] };
    this.start(null);
    this.save(picks);
  }

  async save(picks) {
    const v = this.video;
    try {
      v.picks = (await this.api.request("PUT", `/api/videos/${v.id}/picks`, picks)).picks;
      if (v === this.video) this.show();
    } catch (e) {
      if (v === this.video) say($("pick-msg"), `Not saved: ${e.message}`, true);
    }
  }

  draw(f) { // while selecting, everybody; paused on a selection's frame, the person selected
    if (!this.video) return;
    if (this.half) {
      const people = this.people(f);
      this.ask(people);
      people?.forEach((p, i) => this.box(p.box, letter(i), i === this.hot));
    } else if (this.player.video.paused) {
      for (const half of HALVES) for (const [at, x, y] of this.video.picks[half]) {
        if (this.measured(at) !== this.measured(f)) continue;
        const here = this.people(f) ?? [], i = under(here, x, y);
        this.box(i < 0 ? [x, y, 40, 40] : here[i].box, `Selected ${NAMES[half]}`, true); // no box known: around the click
      }
    }
  }

  box([cx, cy, w, h], text, strong) {
    const g = this.g, k = this.canvas.width / this.video.width, dpr = devicePixelRatio, lw = (strong ? 4 : 2) * dpr;
    const x = (cx - w / 2) * k, y = (cy - h / 2) * k, size = 16 * dpr;
    g.setLineDash([]);
    for (const [colour, width] of [["--outline", lw + 2 * dpr], ["--accent", lw]]) {
      g.strokeStyle = token(colour);
      g.lineWidth = width;
      g.strokeRect(x, y, w * k, h * k);
    }
    g.font = `700 ${size}px system-ui, sans-serif`;
    g.textAlign = "left";
    const top = Math.max(y - 1.4 * size, 0);
    g.fillStyle = token("--accent");
    g.fillRect(x - lw / 2, top, g.measureText(text).width + size, 1.4 * size);
    g.fillStyle = token("--bg");
    g.fillText(text, x - lw / 2 + size / 2, top + 1.05 * size);
  }
}

const letter = (i) => (i < 26 ? "" : String(Math.floor(i / 26))) + String.fromCharCode(65 + i % 26);

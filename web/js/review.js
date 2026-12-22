// Review page (TLD-0039), the entry module: one card at a time where the detector and the labels disagree. The clip
// loops, one key answers, the next card loads. GET /api/review, POST /api/review/answers, DELETE .../answers/{id}.
import { $, api, CONFIG, say, typeInfo, TYPES } from "./common.js";
import { SkeletonLayer } from "./layers/skeleton.js";
import { Overlay } from "./overlay.js";
import { Player } from "./player.js";
import { invalid, KINDS, proposal, queue, rejection } from "./stroke-review.js";

const AROUND_S = 0.7; // shown on each side of the stroke
const NAMES = { extra: "Extra detections", timing: "Different timing", type: "Different type", missed: "Missed strokes" };
const name = (type) => typeInfo(type)[1];
const time = (t) => t.toFixed(2);

const QUESTIONS = { // [question, Enter, X]
  extra: (c) => [`Is this a ${name(c.detected.type).toLowerCase()}?`, "Yes, add the label", "Not a stroke"],
  missed: (c) => [`Is this ${name(c.label.type).toLowerCase()} label right?`, "Yes, keep it", "Delete the label"],
  type: (c) => ["Which type is it?", `${name(c.detected.type)} (detector)`, `${name(c.label.type)} (your label)`],
  timing: () => ["Which timing is right?", "The detector's", "Your label's"],
};

class Review {
  constructor() {
    this.player = new Player($("video"));
    this.skeleton = new SkeletonLayer(api, () => this.video);
    this.overlay = new Overlay(this.player).add(this.skeleton);
    $("skeleton-on").checked = true; // this page always starts with it, whatever the Strokes page remembers
    $("players-on").value = "near";
    $("raw-on").checked = false;
    if (CONFIG.ui.playback_rates.includes(0.5)) $("speed").value = "0.5";
    this.cards = [];
    this.done = []; // the answers of this visit, newest last: {id, card}
    this.video = this.card = this.draft = null;
    this.busy = false;
    this.player.tickListeners.push((t) => this.tick(t));
    this.controls();
  }

  controls() {
    $("accept").onclick = () => this.submit(this.draft);
    $("reject").onclick = () => this.card && this.submit(rejection(this.card), false);
    $("skip").onclick = () => this.skip();
    $("undo").onclick = () => this.undo();
    for (const id of ["kind", "only", "order"]) $(id).onchange = () => { $(id).blur(); this.refill(); };
    for (const id of ["speed", "skeleton-on"]) $(id).addEventListener("change", () => $(id).blur()); // a focused control eats the keys
    $("types").replaceChildren(...TYPES.map(([type, label], n) => {
      const b = Object.assign(document.createElement("button"), { type: "button", textContent: `${n + 1} ${label}` });
      b.style.setProperty("--c", `var(--stroke-${type})`);
      b.onclick = () => this.retype(type);
      return b;
    }));
    for (const b of document.querySelectorAll("[data-mark]")) b.onclick = () => this.mark(b.dataset.mark);
    document.addEventListener("keydown", (e) => this.key(e));
  }

  key(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat || e.target.matches("select, input")) return;
    if ((e.key === " " || e.key === "Enter") && e.target.matches("button, a")) return; // it presses what has the focus
    const p = this.player, keys = {
      enter: () => $("accept").click(), x: () => $("reject").click(), s: () => this.skip(), z: () => this.undo(),
      q: () => this.mark("start_s"), w: () => this.mark("contact_s"), e: () => this.mark("end_s"),
      " ": () => p.toggle(), ",": () => p.step(-1), ".": () => p.step(1),
    };
    TYPES.forEach(([type], n) => (keys[n + 1] = () => this.retype(type)));
    const run = keys[e.key.toLowerCase()];
    if (!run) return;
    e.preventDefault();
    run();
  }

  // --- the queue ---
  async load(first = null) { // first: the card to show, after an undo
    const [videos, data] = await Promise.all([api.get("/api/videos"), api.get("/api/review")]);
    this.videos = new Map(videos.map((v) => [v.id, v]));
    this.cards = data.cards;
    this.answered = data.answered;
    say($("checked"), data.checked ? `Checked ${data.checked.slice(0, 10)}. Run make check-strokes again after many corrections.` : "");
    this.checked = data.checked;
    this.refill(first);
  }

  refill(first = null) {
    const count = (kind) => this.cards.filter((c) => c.kind === kind).length;
    const kind = $("kind").value, only = $("only").value;
    $("kind").replaceChildren(new Option(`Everything (${this.cards.length})`, ""), ...KINDS.map((k) => new Option(`${NAMES[k]} (${count(k)})`, k)));
    $("kind").value = kind;
    const files = new Map(this.cards.map((c) => [String(c.video_id), c.filename]));
    $("only").replaceChildren(new Option("All videos", ""), ...[...files].map(([id, file]) => new Option(file, id)));
    $("only").value = files.has(only) ? only : "";
    this.queue = queue(this.cards, { kind, video: $("only").value, order: $("order").value });
    const at = first ? this.queue.findIndex((c) => c.kind === first.kind && c.video_id === first.video_id &&
      (c.label ?? c.detected).start_s === (first.label ?? first.detected).start_s) : -1;
    if (at > 0) this.queue.unshift(...this.queue.splice(at, 1));
    this.show();
  }

  show() {
    this.card = this.queue[0] ?? null;
    this.progress();
    $("card").hidden = !this.card;
    $("skip").disabled = this.queue.length < 2;
    if (!this.card) {
      this.player.video.pause();
      return this.player.show(false, !this.checked ? "No check yet. Run make check-strokes, then reload this page."
        : this.cards.length ? "Nothing left with these filters." : "All reviewed.");
    }
    const c = this.card, v = this.videos.get(c.video_id), spans = [c.detected, c.label].filter(Boolean);
    this.draft = proposal(c);
    this.from = Math.max(0, Math.min(...spans.map((s) => s.start_s)) - AROUND_S);
    this.to = Math.min(v.duration_s, Math.max(...spans.map((s) => s.end_s)) + AROUND_S);
    const [question, yes, no] = QUESTIONS[c.kind](c);
    $("question").textContent = question;
    $("accept").textContent = `${yes} (Enter)`;
    $("reject").textContent = `${no} (X)`;
    $("types-h").textContent = c.kind === "timing" ? "Change the type, then Enter" : "Or it is a…";
    $("where").textContent = `${c.filename} · ${time(spans[0].start_s)} s` + (c.detected ? ` · detector ${Math.round(100 * (c.detected.score ?? 0))}% sure` : "");
    this.row("row-detected", c.detected);
    this.row("row-label", c.label);
    this.describe();
    if (this.video?.id !== v.id) {
      this.video = v;
      this.player.open(v);
      this.overlay.open(v);
    } else if (v.exists) this.player.show(true, "");
    this.replay();
  }

  row(id, s) {
    const span = this.to - this.from, pct = (t) => `${(100 * t) / span}%`;
    if (!s) return $(id).replaceChildren();
    const bar = document.createElement("div");
    bar.className = "seg";
    bar.textContent = name(s.type);
    bar.style.cssText = `left:${pct(s.start_s - this.from)};width:${pct(s.end_s - s.start_s)};--c:var(--stroke-${s.type})`;
    if (s.contact_s !== null) {
      const tick = Object.assign(document.createElement("span"), { className: "tick" });
      tick.style.left = `${(100 * (s.contact_s - s.start_s)) / (s.end_s - s.start_s)}%`;
      bar.append(tick);
    }
    $(id).replaceChildren(bar);
  }

  describe() {
    const d = this.draft;
    $("draft").textContent = `Enter saves: ${name(d.type)}, ${time(d.start_s)}–${time(d.end_s)} s, ` +
      (d.contact_s === null ? "no contact" : `contact ${time(d.contact_s)} s`);
  }

  progress() {
    const kept = (k) => this.answered[k]?.kept ?? 0, removed = (k) => this.answered[k]?.removed ?? 0;
    const total = KINDS.reduce((n, k) => n + kept(k) + removed(k), 0), extras = kept("extra") + removed("extra");
    $("left").textContent = `${this.queue.length} left · ${total} answered`;
    $("tally").textContent = extras ? `${kept("extra")} of ${extras} extra detections were real strokes.` : "";
    $("undo").disabled = !this.done.length;
  }

  // --- the clip ---
  replay() {
    this.player.seek(this.from);
    this.player.video.play().catch(() => {}); // a file missing or a browser that blocks it: the message or Play is there
  }

  tick(t) {
    if (!this.card) return;
    if (!this.player.video.paused && (t >= this.to || this.player.video.ended)) this.replay();
    $("playhead").style.setProperty("--at", Math.min(Math.max((t - this.from) / (this.to - this.from), 0), 1));
    const { contact_s } = this.draft, n = t - (contact_s ?? Infinity);
    $("ov-contact").hidden = !(n >= -1e-3 && n < CONFIG.ui.contact_show_s);
  }

  // --- the answers ---
  mark(which) {
    if (!this.card || this.busy) return;
    this.draft[which] = this.player.frameOf(this.player.video.currentTime) / this.player.fps(); // the frame shown
    this.describe();
  }

  retype(type) {
    if (!this.card || this.busy) return;
    if (this.card.kind !== "timing") return this.submit({ ...this.draft, type });
    this.draft.type = type; // two questions on one card: the timing still needs its answer
    this.describe();
  }

  async submit(value, check = true) {
    if (!this.card || this.busy) return;
    const problem = check && invalid(value);
    if (problem) return say($("msg"), problem, true);
    const c = this.card;
    this.busy = true;
    try {
      const { id } = await api.post("/api/review/answers", { video_id: c.video_id, kind: c.kind, detected: c.detected, label: c.label, value });
      this.done.push({ id, card: c });
    } catch (e) {
      say($("msg"), `Not saved: ${e.message}`, true);
      if (e.status === 409) await this.load().catch(() => {}); // the label changed elsewhere: ask with what is there now
      return;
    } finally {
      this.busy = false;
    }
    const tally = (this.answered[c.kind] ??= {}), key = value ? "kept" : "removed";
    tally[key] = (tally[key] ?? 0) + 1;
    this.cards = this.cards.filter((x) => x !== c);
    this.queue = this.queue.filter((x) => x !== c);
    say($("msg"), !value ? (c.kind === "extra" ? "Not a stroke." : "Label deleted.") : `Saved: ${name(value.type)}.`);
    this.show();
  }

  skip() {
    if (this.busy || this.queue.length < 2) return;
    this.queue.push(this.queue.shift());
    say($("msg"), "Skipped: it comes back at the end.");
    this.show();
  }

  async undo() {
    const last = this.done.at(-1);
    if (!last || this.busy) return;
    this.busy = true;
    try {
      await api.delete(`/api/review/answers/${last.id}`);
      this.done.pop();
      await this.load(last.card);
      say($("msg"), "Undone.");
    } catch (e) {
      if (e.status === 409 || e.status === 404) this.done.pop(); // it can never be undone: do not block the ones before
      say($("msg"), `Not undone: ${e.message}`, true);
      this.progress();
    } finally {
      this.busy = false;
    }
  }
}

const review = new Review();
review.load().catch((e) => say($("viewer-msg"), `Could not load the queue: ${e.message}`, true));

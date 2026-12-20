// PipelinePanel (TLD-0007): Run, Cancel and progress for each step; the host worker runs the jobs, the page polls only
// while one is active. A strokes run adds a stroke set (TLD-0012). onDone[step]() reloads what a finished job wrote.
import { $, say } from "../common.js";
import { timing } from "../pipeline-timing.js";

const ACTIVE = ["queued", "running", "cancelling"];
const STEPS = { pose: "Body pose", court: "Court", objects: "Ball and racket", strokes: "Strokes" }; // jobs.step -> name; the #<step>-state/-run/-cancel/-progress ids
const two = (n) => String(n).padStart(2, "0");
const stamp = (iso) => { // UTC from the API → local dd/mm/yyyy HH:MM
  const d = new Date(iso);
  return `${two(d.getDate())}/${two(d.getMonth() + 1)}/${d.getFullYear()} ${two(d.getHours())}:${two(d.getMinutes())}`;
};

export class PipelinePanel {
  constructor(client, onDone) {
    this.api = client;
    this.onDone = onDone; // {step: fn()}
    this.video = null;
    this.latest = {}; // the current video's latest job of each step
    this.seq = 0; // every refresh() supersedes the ones before it (and their timers)
    this.timer = null;
    for (const step in STEPS) {
      $(`${step}-run`).onclick = (e) => this.action(e, `start ${STEPS[step].toLowerCase()}`, `/api/videos/${this.video.id}/jobs`, { step });
      $(`${step}-cancel`).onclick = (e) => this.latest[step] && this.action(e, "cancel", `/api/jobs/${this.latest[step].id}/cancel`);
    }
  }

  open(v) { // a video was selected: drop the previous one's state, then load this one's
    this.video = v;
    this.latest = {};
    for (const step in STEPS) {
      $(`${step}-run`).hidden = $(`${step}-cancel`).hidden = true; // until this video's jobs answer
      say($(`${step}-state`), "loading…");
    }
    say($("pipeline-msg"), "");
    this.refresh();
  }

  active() { return Object.values(this.latest).some((j) => ACTIVE.includes(j.status)); }

  async refresh() {
    const seq = ++this.seq, v = this.video;
    clearTimeout(this.timer);
    let r;
    try {
      r = await this.api.get(`/api/videos/${v.id}/jobs`);
    } catch (e) {
      if (seq !== this.seq) return;
      say($("pipeline-msg"), `Could not load the pipeline: ${e.message}`, true);
      if (this.active()) this.timer = setTimeout(() => this.refresh(), 1000); // the server may be restarting
      return;
    }
    if (seq !== this.seq) return; // another video was selected, or a newer refresh started, meanwhile
    const was = this.latest;
    this.latest = r.jobs;
    if (ACTIVE.includes(was.pose?.status) && r.jobs.pose?.status === "done") v.has_pose = true; // strokes can run now
    this.render(r.worker_online);
    for (const step in STEPS) {
      if (ACTIVE.includes(was[step]?.status) && r.jobs[step]?.status === "done") this.onDone[step](); // its result, without a reload
    }
    if (this.active()) this.timer = setTimeout(() => this.refresh(), 1000);
  }

  render(online) {
    const v = this.video;
    $("pipeline-empty").hidden = true;
    $("steps").hidden = false;
    $("step-video").textContent = v.exists
      ? `✓ ${v.width}×${v.height} · ${v.fps.toFixed(3)} fps · ${v.duration_s.toFixed(1)} s`
      : "missing from data/";
    for (const step in STEPS) this.step(step, online);
  }

  state(step, j) {
    const v = this.video, needsPose = step === "strokes" || step === "objects";
    if (!j) return step === "pose" && v.has_pose ? "✓ pose file from make pose" : needsPose && !v.has_pose ? "needs the body pose" : "not run yet";
    return {
      queued: "queued",
      running: `${Math.round(100 * j.progress)} %`,
      cancelling: "cancelling…",
      done: `✓ ${[j.finished_at && stamp(j.finished_at), timing(j, v.duration_s), j.message].filter(Boolean).join(" · ")}`,
      failed: `failed: ${j.message || "unknown error"}`,
      cancelled: "cancelled",
    }[j.status];
  }

  step(step, online) {
    const v = this.video, j = this.latest[step] || null, s = j?.status, needsPose = step === "strokes" || step === "objects";
    let text = this.state(step, j);
    if (ACTIVE.includes(s) && !online) text += " · worker offline: run make deploy";
    say($(`${step}-state`), text, s === "failed");
    $(`${step}-progress`).hidden = s !== "running";
    $(`${step}-progress`).value = j?.progress || 0;
    const run = $(`${step}-run`);
    run.hidden = ACTIVE.includes(s);
    run.disabled = !v.exists || (needsPose && !v.has_pose);
    // a strokes run never replaces anything: each one adds a stroke set
    run.textContent = step === "strokes" ? "Add analysis" : s === "failed" ? "Retry"
      : s === "done" || (!j && step === "pose" && v.has_pose) ? "Re-run" : "Run";
    $(`${step}-cancel`).hidden = s !== "queued" && s !== "running";
    const live = $("pipeline-live"); // announce the state, not every percent
    if (live.dataset[step] !== `${v.id}:${s}`) {
      live.dataset[step] = `${v.id}:${s}`;
      live.textContent = `${STEPS[step]} ${s === "running" ? "running" : text}`;
    }
  }

  async action(e, what, path, body) {
    e.currentTarget.blur(); // a focused button would take Space/Enter from the labelling shortcuts
    say($("pipeline-msg"), "");
    try {
      await this.api.post(path, body);
    } catch (err) {
      if (err.status !== 409) say($("pipeline-msg"), `Could not ${what}: ${err.message}`, true); // 409: the state moved on, the refresh shows it
    }
    await this.refresh();
  }
}

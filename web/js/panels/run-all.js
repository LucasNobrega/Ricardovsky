// RunAll (TLD-0043): every step of the chosen videos in one request, with what it replaces and roughly how long it takes;
// under it the queue over every video, and Cancel all queued. Home and the Pipeline panel have the same ids for it.
import { $, say } from "../common.js";
import { estimate, rough } from "../pipeline-timing.js";

export const STEPS = { pose: "Body pose", court: "Court", objects: "Ball and racket", strokes: "Strokes" }; // jobs.step -> name
const REPLACED = ["court", "pose", "objects"]; // a video's has_<step>: there is a result to replace (Strokes adds a set)
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

export class RunAll {
  constructor(client, videos, onChange) {
    this.api = client;
    this.videos = videos; // () => the chosen videos
    this.onChange = onChange; // jobs were queued, or ended
    this.queue = { jobs: [], pace: {}, worker_online: true };
    this.ids = null; // of the jobs in the queue at the last refresh
    this.seq = 0;
    $("run-court").onchange = () => this.render();
    $("run-all").onclick = () => this.run();
    $("queue-cancel").onclick = () => this.cancel();
  }

  async refresh() {
    const seq = ++this.seq;
    clearTimeout(this.timer);
    const r = await this.api.get("/api/jobs").catch(() => this.queue); // the header says the server is offline: keep the last one
    if (seq !== this.seq) return;
    const before = this.ids;
    this.ids = r.jobs.map((j) => j.id).join();
    this.queue = r;
    this.render();
    if (before !== null && before !== this.ids) this.onChange();
    if (r.jobs.length) this.timer = setTimeout(() => this.refresh(), 5000);
  }

  todo() { // a video with a step still queued or running is left out, as the server does
    const busy = new Set(this.queue.jobs.map((j) => j.video_id));
    return this.videos().filter((v) => v.exists && !busy.has(v.id));
  }

  render() {
    const chosen = this.videos().length, todo = this.todo(), court = $("run-court").checked;
    const steps = Object.keys(STEPS).filter((step) => step !== "court" || court);
    const work = todo.flatMap((v) => steps.map((step) => ({ step, duration_s: v.duration_s })));
    $("run-all").disabled = !todo.length;
    $("run-all").textContent = todo.length > 1 ? `Run all steps on ${todo.length} videos` : "Run all steps";
    const old = REPLACED.filter((step) => steps.includes(step))
      .map((step) => [STEPS[step], todo.filter((v) => v[`has_${step}`]).length]).filter(([, n]) => n)
      .map(([name, n]) => (todo.length > 1 ? `${name} (${plural(n, "video")})` : name));
    const out = chosen - todo.length;
    say($("run-note"), [
      !chosen && "Choose videos in the list to run every step on them.",
      todo.length && `${plural(todo.length, "video")}, ${plural(work.length, "step")}, ${rough(estimate(work, this.queue.pace))}.`,
      old.length && `Replaces the earlier ${old.join(", ")}${court && todo.some((v) => v.has_court) ? "; your court edits stay" : ""}.`,
      todo.length && "Strokes adds a new set.",
      out && (chosen === 1 ? "This video still has steps queued or running." : `${plural(out, "video")} left out: steps still queued or running.`),
    ].filter(Boolean).join(" "));
    this.renderQueue();
  }

  renderQueue() {
    const { jobs, pace, worker_online } = this.queue;
    const queued = jobs.filter((j) => j.status === "queued"), running = jobs.find((j) => j.status !== "queued");
    $("queue").hidden = !jobs.length;
    $("queue-cancel").hidden = !queued.length;
    $("queue-text").textContent = [
      running && `Running: ${STEPS[running.step]} of ${running.filename}, ${Math.round(100 * running.progress)} %.`,
      queued.length && `Queue: ${plural(queued.length, "step")} on ${plural(new Set(queued.map((j) => j.video_id)).size, "video")}.`,
      `Time left: ${rough(estimate(jobs, pace))}.`,
      !worker_online && "Worker offline: run make deploy.",
    ].filter(Boolean).join(" ");
  }

  async run() {
    $("run-all").disabled = true; // until the queue is read again
    await this.send("start the steps", "/api/jobs", { video_ids: this.todo().map((v) => v.id), court: $("run-court").checked },
      (r) => `Queued ${plural(r.queued, "step")}.${r.skipped.length ? ` ${plural(r.skipped.length, "video")} left out: steps still queued or running.` : ""}`);
  }

  async cancel() {
    if (!confirm("Cancel every queued step, on every video? A step already running goes on.")) return;
    await this.send("cancel the queue", "/api/jobs/cancel", undefined, (r) => `Cancelled ${plural(r.cancelled, "queued step")}.`);
  }

  async send(what, path, body, done) {
    try {
      say($("run-msg"), done(await this.api.post(path, body)));
    } catch (e) {
      say($("run-msg"), `Could not ${what}: ${e.message}`, true);
    }
    await this.refresh();
  }
}

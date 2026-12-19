// Pipeline panel (TLD-0007): the host worker runs the jobs; the page polls only while one is active.
// Steps: body pose, court (TLD-0014), and strokes (TLD-0012), each run of which adds a stroke set.
import { $, api, say } from "./common.js";
import { loadCourt } from "./court.js";
import { loadObjects } from "./objects.js";
import { current } from "./label.js";
import { loadPose } from "./skeleton.js";
import { loadStrokes } from "./strokes.js";

const ACTIVE = ["queued", "running", "cancelling"];
const STEPS = { pose: "Body pose", court: "Court", objects: "Ball and racket", strokes: "Strokes" }; // jobs.step -> name; the #<step>-state/-run/-cancel/-progress ids
let latest = {}; // the current video's latest job of each step
let jobsSeq = 0, pollTimer = null; // every loadJobs() call supersedes the ones before it (and their timers)
const two = (n) => String(n).padStart(2, "0");
const stamp = (iso) => { // UTC from the API → local dd/mm/yyyy HH:MM
  const d = new Date(iso);
  return `${two(d.getDate())}/${two(d.getMonth() + 1)}/${d.getFullYear()} ${two(d.getHours())}:${two(d.getMinutes())}`;
};

export function openPipeline() { // a video was selected: drop the previous one's state, then load this one's
  latest = {};
  for (const step in STEPS) {
    $(`${step}-run`).hidden = $(`${step}-cancel`).hidden = true; // until this video's jobs answer
    say($(`${step}-state`), "loading…");
  }
  say($("pipeline-msg"), "");
  loadJobs();
}

async function loadJobs() {
  const seq = ++jobsSeq, v = current;
  clearTimeout(pollTimer);
  let r;
  try {
    r = await api("GET", `/api/videos/${v.id}/jobs`);
  } catch (e) {
    if (seq !== jobsSeq) return;
    say($("pipeline-msg"), `Could not load the pipeline: ${e.message}`, true);
    if (anyActive()) pollTimer = setTimeout(loadJobs, 1000); // the server may be restarting
    return;
  }
  if (seq !== jobsSeq) return; // another video was selected, or a newer refresh started, meanwhile
  const was = latest;
  latest = r.jobs;
  renderPipeline(r.worker_online);
  const finished = (step) => ACTIVE.includes(was[step]?.status) && latest[step]?.status === "done";
  if (finished("pose")) { // the new skeleton, without a reload
    current.has_pose = true;
    loadPose();
    renderPipeline(r.worker_online); // strokes can run now
  }
  if (finished("strokes")) loadStrokes(); // the new stroke set
  if (finished("court")) loadCourt(); // the new shots
  if (finished("objects")) loadObjects(); // the new ball track
  if (anyActive()) pollTimer = setTimeout(loadJobs, 1000);
}
const anyActive = () => Object.values(latest).some((j) => ACTIVE.includes(j.status));

function renderPipeline(online) {
  const v = current;
  $("pipeline-empty").hidden = true;
  $("steps").hidden = false;
  $("step-video").textContent = v.exists
    ? `✓ ${v.width}×${v.height} · ${v.fps.toFixed(3)} fps · ${v.duration_s.toFixed(1)} s`
    : `missing from data/`;
  for (const step in STEPS) renderStep(step, online);
}

function renderStep(step, online) {
  const v = current, j = latest[step] || null, s = j?.status, strokes = step === "strokes";
  const needsPose = strokes || step === "objects";
  const never = step === "pose" && v.has_pose ? "✓ pose file from make pose" : needsPose && !v.has_pose ? "needs the body pose" : "not run yet";
  let text = !j ? never : {
    queued: "queued",
    running: `${Math.round(100 * j.progress)} %`,
    cancelling: "cancelling…",
    done: `✓ ${j.finished_at ? stamp(j.finished_at) : ""}${j.message ? ` · ${j.message}` : ""}`,
    failed: `failed: ${j.message || "unknown error"}`,
    cancelled: "cancelled",
  }[s];
  if (ACTIVE.includes(s) && !online) text += " · worker offline: run make deploy";
  say($(`${step}-state`), text, s === "failed");
  $(`${step}-progress`).hidden = s !== "running";
  $(`${step}-progress`).value = j?.progress || 0;
  $(`${step}-run`).hidden = ACTIVE.includes(s);
  $(`${step}-run`).disabled = !v.exists || (needsPose && !v.has_pose);
  // a strokes run never replaces anything: each one adds a stroke set
  $(`${step}-run`).textContent = strokes ? "Add analysis" : s === "failed" ? "Retry" : s === "done" || (!j && step === "pose" && v.has_pose) ? "Re-run" : "Run";
  $(`${step}-cancel`).hidden = s !== "queued" && s !== "running";
  // announce the state, not every percent
  const live = $("pipeline-live");
  if (live.dataset[step] !== `${v.id}:${s}`) {
    live.dataset[step] = `${v.id}:${s}`;
    live.textContent = `${STEPS[step]} ${s === "running" ? "running" : text}`;
  }
}

async function jobAction(e, what, path, body) {
  e.currentTarget.blur(); // a focused button would take Space/Enter from the labelling shortcuts
  say($("pipeline-msg"), "");
  try {
    await api("POST", path, body);
  } catch (err) {
    if (err.status !== 409) say($("pipeline-msg"), `Could not ${what}: ${err.message}`, true); // 409: the state moved on, the refresh shows it
  }
  await loadJobs();
}
for (const step in STEPS) {
  $(`${step}-run`).onclick = (e) => jobAction(e, `start ${STEPS[step].toLowerCase()}`, `/api/videos/${current.id}/jobs`, { step });
  $(`${step}-cancel`).onclick = (e) => latest[step] && jobAction(e, "cancel", `/api/jobs/${latest[step].id}/cancel`);
}

// Pipeline panel (TLD-0007): the host worker runs the jobs; the page polls only while one is active.
import { $, api, say } from "./common.js";
import { current } from "./label.js";
import { loadPose } from "./skeleton.js";

const ACTIVE = ["queued", "running", "cancelling"];
let poseJob = null; // the current video's latest pose job, or null
let jobsSeq = 0, pollTimer = null; // every loadJobs() call supersedes the ones before it (and their timers)
const two = (n) => String(n).padStart(2, "0");
const stamp = (iso) => { // UTC from the API → local dd/mm/yyyy HH:MM
  const d = new Date(iso);
  return `${two(d.getDate())}/${two(d.getMonth() + 1)}/${d.getFullYear()} ${two(d.getHours())}:${two(d.getMinutes())}`;
};

export function openPipeline() { // a video was selected: drop the previous one's state, then load this one's
  poseJob = null;
  $("pose-run").hidden = $("pose-cancel").hidden = true; // until this video's jobs answer
  say($("pose-state"), "loading…");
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
    if (ACTIVE.includes(poseJob?.status)) pollTimer = setTimeout(loadJobs, 1000); // the server may be restarting
    return;
  }
  if (seq !== jobsSeq) return; // another video was selected, or a newer refresh started, meanwhile
  const was = poseJob?.status;
  poseJob = r.jobs.pose || null;
  renderPipeline(r.worker_online);
  if (ACTIVE.includes(was) && poseJob?.status === "done") loadPose(); // the new skeleton, without a reload
  if (ACTIVE.includes(poseJob?.status)) pollTimer = setTimeout(loadJobs, 1000);
}

function renderPipeline(online) {
  const v = current, j = poseJob, s = j?.status;
  $("pipeline-empty").hidden = true;
  $("steps").hidden = false;
  $("step-video").textContent = v.exists
    ? `✓ ${v.width}×${v.height} · ${v.fps.toFixed(3)} fps · ${v.duration_s.toFixed(1)} s`
    : `missing from data/`;
  let text = !j ? (v.has_pose ? "✓ pose file from make pose" : "not run yet") : {
    queued: "queued",
    running: `${Math.round(100 * j.progress)} %`,
    cancelling: "cancelling…",
    done: `✓ ${j.finished_at ? stamp(j.finished_at) : ""}${j.message ? ` · ${j.message}` : ""}`,
    failed: `failed: ${j.message || "unknown error"}`,
    cancelled: "cancelled",
  }[s];
  if (ACTIVE.includes(s) && !online) text += " · worker offline: run make worker";
  say($("pose-state"), text, s === "failed");
  $("pose-progress").hidden = s !== "running";
  $("pose-progress").value = j?.progress || 0;
  $("pose-run").hidden = ACTIVE.includes(s);
  $("pose-run").disabled = !v.exists;
  $("pose-run").textContent = s === "done" || (!j && v.has_pose) ? "Re-run" : s === "failed" ? "Retry" : "Run";
  $("pose-cancel").hidden = s !== "queued" && s !== "running";
  // announce the state, not every percent
  const said = `Body pose ${s === "running" ? "running" : text}`;
  if ($("pipeline-live").dataset.status !== `${v.id}:${s}`) {
    $("pipeline-live").dataset.status = `${v.id}:${s}`;
    $("pipeline-live").textContent = said;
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
$("pose-run").onclick = (e) => jobAction(e, "start body pose", `/api/videos/${current.id}/jobs`, { step: "pose" });
$("pose-cancel").onclick = (e) => poseJob && jobAction(e, "cancel", `/api/jobs/${poseJob.id}/cancel`);

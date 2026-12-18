// Home page (TLD-0005): totals and the video library.
import { $, api, CONFIG, detail, dmy, say, TYPES } from "./common.js";

const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function row(v) {
  const tr = document.createElement("tr");
  const file = Object.assign(document.createElement("th"), { scope: "row", textContent: v.filename });
  const cells = [[v.player], [dmy(v.played_on)], [v.tournament], [mmss(v.duration_s), "num"], [String(v.stroke_count), "num"]];
  tr.append(file, ...cells.map(([text, cls]) => Object.assign(document.createElement("td"), { textContent: text || "—", className: cls || "" })));
  const pose = Object.assign(document.createElement("td"), { textContent: "…" });
  // ponytail: one request per video; fold the latest pose job into GET /api/videos if the library grows past a few dozen
  api("GET", `/api/videos/${v.id}/jobs`).then((r) => {
    const j = r.jobs.pose;
    pose.textContent = !j ? (v.has_pose ? "✓" : "—") : j.status === "running" ? `${Math.round(100 * j.progress)} %` : j.status === "cancelling" ? "cancelling…" : j.status;
    if (j?.status === "done" || (!j && v.has_pose)) pose.innerHTML = '✓<span class="sr-only"> done</span>';
    pose.classList.toggle("error", j?.status === "failed");
  }).catch(() => (pose.textContent = "?"));
  const status = document.createElement("td"), action = document.createElement("td");
  if (v.exists) {
    status.textContent = v.stroke_count ? "Labelled" : "Not labelled";
    const a = Object.assign(document.createElement("a"), { href: `/label?video=${v.id}`, textContent: "Label", className: "action" });
    a.setAttribute("aria-label", `Label ${v.filename}`);
    action.append(a);
  } else {
    status.innerHTML = '<span class="badge">Missing</span>'; // not linked: there is nothing to play
  }
  tr.append(pose, status, action);
  return tr;
}

async function loadHome() {
  let videos;
  try {
    videos = await api("GET", "/api/videos");
  } catch (e) {
    say($("totals"), "");
    return say($("videos-msg"), `Could not load videos: ${e.message}`, true);
  }
  say($("videos-msg"), videos.length ? "" : "No videos yet. Upload one, or drop a video into data/ and reload.");
  $("videos").hidden = !videos.length;
  $("videos").tBodies[0].replaceChildren(...videos.map(row));
  const total = videos.reduce((n, v) => n + v.stroke_count, 0);
  $("totals").textContent = `${plural(videos.length, "video")} · ${plural(total, "labelled stroke")}`;
  let strokes;
  try { // ponytail: one request per labelled video (its best stroke set, TLD-0012); add a totals endpoint if the library grows past a few dozen
    strokes = (await Promise.all(videos.filter((v) => v.stroke_count).map((v) => api("GET", `/api/stroke-sets/${v.best_set_id}/strokes`)))).flat();
  } catch (e) {
    return say($("totals"), `${$("totals").textContent} (per type: ${e.message})`, true);
  }
  $("type-totals").replaceChildren(...TYPES.map(([type, label]) => {
    const li = document.createElement("li");
    li.innerHTML = '<span class="chip"></span> <span></span>';
    li.firstChild.textContent = label;
    li.firstChild.style.setProperty("--c", `var(--stroke-${type})`);
    li.lastChild.textContent = strokes.filter((s) => s.type === type).length;
    return li;
  }));
}

// --- upload (TLD-0007): raw PUT body, so the byte progress is real; the server probes it like a file dropped in data/ ---
const { max_mb: MAX_MB, extensions } = CONFIG.upload; // the server's limits, [upload] in ricardovsky.toml
$("upload").accept = extensions.join(",");
$("upload-hint").textContent = `${extensions.map((e) => e.slice(1).toUpperCase()).join(", ")}, up to ${MAX_MB} MB.`;
$("upload-btn").onclick = () => $("upload").click();
$("upload").onchange = (e) => {
  const file = e.target.files[0];
  e.target.value = ""; // picking the same file again still fires change
  if (!file) return;
  if (file.size > MAX_MB * 1024 ** 2) {
    return say($("upload-msg"), `Not uploaded: ${file.name} is ${Math.ceil(file.size / 1024 ** 2)} MB; the limit is ${MAX_MB} MB.`, true);
  }
  const bar = $("upload-progress"), pct = $("upload-pct"), btn = $("upload-btn");
  const done = (msg) => { bar.hidden = pct.hidden = true; btn.disabled = false; say($("upload-msg"), msg, true); };
  bar.value = 0;
  pct.textContent = "0 %";
  bar.hidden = pct.hidden = false;
  btn.disabled = true;
  say($("upload-msg"), `Uploading ${file.name}…`);
  const xhr = new XMLHttpRequest();
  xhr.open("PUT", `/api/videos/upload/${encodeURIComponent(file.name)}`);
  xhr.upload.onprogress = (p) => {
    if (!p.lengthComputable) return;
    bar.value = p.loaded / p.total;
    pct.textContent = `${Math.floor((100 * p.loaded) / p.total)} %`;
  };
  xhr.onload = () => {
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch {}
    if (xhr.status >= 200 && xhr.status < 300) return location.assign(`/label?video=${body.id}`);
    done(`Not uploaded: ${body.detail ? detail(body) : xhr.statusText} (${xhr.status})`);
  };
  xhr.onerror = () => done("Not uploaded: the server could not be reached.");
  xhr.send(file);
};

const old = new URLSearchParams(location.hash.slice(1)).get("video"); // #video=<id> links from before TLD-0005
if (old) location.replace(`/label?video=${encodeURIComponent(old)}`);
else loadHome();

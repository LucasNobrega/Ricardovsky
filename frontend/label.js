"use strict";
// Labelling page (TLD-0004, TLD-0005); common.js loads first.
const video = $("video");
let videos = [];
let current = null; // the selected video object from GET /api/videos

// --- video switcher, selection in ?video=<id> ---
async function loadVideos() {
  try {
    videos = await api("GET", "/api/videos");
  } catch (e) {
    return showPlayer(false, `Could not load videos: ${e.message}`);
  }
  if (!videos.length) showPlayer(false, "No videos yet. Drop a video into data/ and reload.");
  $("players").replaceChildren(...[...new Set(videos.map((v) => v.player).filter(Boolean))]
    .map((name) => Object.assign(document.createElement("option"), { value: name })));
  current = videos.find((v) => v.id === current?.id) || null;
  const pickOne = new Option("Pick a video…", "");
  pickOne.disabled = true;
  $("video-select").replaceChildren(pickOne, ...videos.map((v) => new Option(v.exists ? v.filename : `${v.filename} (missing)`, v.id)));
  $("video-select").value = current?.id ?? "";
  selectFromUrl();
}

function selectFromUrl() {
  const id = new URLSearchParams(location.search).get("video");
  const v = videos.find((x) => x.id === Number(id));
  if (v && v.id !== current?.id) select(v);
  if (!v && id && videos.length) showPlayer(false, `There is no video ${id}. Pick one from the Video menu.`);
}
window.addEventListener("popstate", selectFromUrl);
$("video-select").onchange = (e) => {
  e.target.blur(); // a focused <select> eats the shortcuts and turns ←/→ into video switches
  // the first pick on a bare /label replaces it, so Back never lands on "/label" with a video still shown
  history[location.search.includes("video=") ? "pushState" : "replaceState"](null, "", `?video=${e.target.value}`);
  selectFromUrl();
};

function select(v) {
  current = v;
  $("video-select").value = v.id;
  fillMeta();
  selectedId = null;
  strokes = []; // no stale overlay from the previous video while its strokes load
  shownFrame = 0; // the new video opens on frame 0
  resetMarks();
  $("stroke-form").disabled = !v.exists;
  loadStrokes();
  loadPose();
  poseJob = null; // nor the previous video's pipeline state
  $("pose-run").hidden = $("pose-cancel").hidden = true; // until this video's jobs answer
  say($("pose-state"), "loading…");
  say($("pipeline-msg"), "");
  loadJobs();
  video.pause();
  if (!v.exists) {
    video.removeAttribute("src");
    video.load();
    showPlayer(false, `${v.filename} is missing from data/. Put the file back and reload.`);
  } else {
    video.src = `/api/videos/${v.id}/file`;
    video.playbackRate = Number($("speed").value);
    showPlayer(true, "");
  }
  render();
}

function showPlayer(on, msg) {
  $("player").hidden = !on;
  $("viewer-msg").hidden = on;
  $("viewer-msg").textContent = msg;
}

video.addEventListener("error", () => {
  if (current && video.getAttribute("src")) {
    showPlayer(false, `This browser can't play ${current.filename}. Convert it to H.264 MP4, e.g. ` +
      "ffmpeg -i input -c:v libx264 -c:a aac output.mp4, then reload.");
  }
});

// --- player ---
const fps = () => current?.fps || 30;
const duration = () => (Number.isFinite(video.duration) ? video.duration : current?.duration_s || 0);
// Frame i covers [i/fps, (i+1)/fps). Seeking to the exact boundary can show frame i-1, so frame seeks
// land on the midpoint; marks store the frame's start i/fps (epsilon absorbs float error on reload).
const frameOf = (t) => Math.floor(t * fps() + 1e-6);
const seekFrame = (i) => seek((i + 0.5) / fps());

function seek(t) {
  video.currentTime = Math.min(Math.max(t, 0), duration());
}
function stepFrame(n) {
  video.pause();
  seekFrame(frameOf(video.currentTime) + n);
}
function togglePlay() {
  if (video.paused) return video.play();
  video.pause();
  // after a pause currentTime can sit in the frame before or after the one on screen: land on the
  // frame shown (rVFC's), so the clock, the marks and the overlay all agree with the picture
  if ("requestVideoFrameCallback" in video) seekFrame(shownFrame);
}
function changeSpeed(dir) {
  const s = $("speed");
  s.selectedIndex = Math.min(Math.max(s.selectedIndex + dir, 0), s.options.length - 1);
  video.playbackRate = Number(s.value);
}

function render() {
  const t = video.currentTime, seekBar = $("seek");
  seekBar.max = duration();
  seekBar.value = t;
  seekBar.setAttribute("aria-valuetext", `${t.toFixed(2)} seconds`);
  $("clock").textContent = `${t.toFixed(2)} / ${duration().toFixed(2)} s · frame ${frameOf(t)}`;
  $("play").textContent = video.paused ? "Play" : "Pause";
  const sel = strokes.find((x) => x.id === selectedId);
  if (sel && $("loop").checked && !video.paused && t >= sel.end_s) seekFrame(frameOf(sel.start_s));
}
for (const ev of ["timeupdate", "seeked", "play", "pause", "loadedmetadata"]) video.addEventListener(ev, render);
video.addEventListener("loadedmetadata", renderStrokes); // segment positions use the real duration
// The overlay follows the frame on screen: rVFC's mediaTime is that frame's timestamp (≈ i/fps, so round,
// not floor). seeked covers paused seeks; timeupdate is the fallback where rVFC is missing.
video.addEventListener("seeked", () => renderOverlay(frameOf(video.currentTime)));
if ("requestVideoFrameCallback" in video) {
  const onFrame = (now, m) => { render(); renderOverlay(Math.round(m.mediaTime * fps())); video.requestVideoFrameCallback(onFrame); };
  video.requestVideoFrameCallback(onFrame);
} else {
  video.addEventListener("timeupdate", () => renderOverlay(frameOf(video.currentTime)));
}

// --- overlay over the picture: stroke + contact badges, skeleton canvas ---
const CONTACT_SHOW_S = 0.2; // long enough to see at 1×; frame-stepping shows it exactly from the contact frame
let shownFrame = 0;

function fitOverlay() { // #overlay = the picture's box inside <video> (object-fit: contain letterboxes it)
  const W = video.clientWidth, H = video.clientHeight, vw = video.videoWidth || W, vh = video.videoHeight || H;
  const k = Math.min(W / vw, H / vh), w = vw * k, h = vh * k;
  Object.assign($("overlay").style, { left: `${(W - w) / 2}px`, top: `${(H - h) / 2}px`, width: `${w}px`, height: `${h}px` });
  const c = $("pose"); // device pixels, so lines stay sharp on HiDPI screens
  c.width = Math.round(w * devicePixelRatio);
  c.height = Math.round(h * devicePixelRatio);
  drawPose();
}
new ResizeObserver(fitOverlay).observe(video);
video.addEventListener("loadedmetadata", fitOverlay);

function renderOverlay(f = shownFrame) {
  shownFrame = f;
  $("ov-info").hidden = !$("overlay-on").checked;
  // strokes come in start_s order, so the last window containing f is the one that started latest
  const s = strokes.filter((x) => frameOf(x.start_s) <= f && f <= frameOf(x.end_s)).at(-1);
  const el = $("ov-stroke");
  el.hidden = !s;
  if (s) {
    el.textContent = `${typeInfo(s.type)[1].toUpperCase()} ${s.start_s.toFixed(2)}–${fmt(s.end_s)}`;
    el.style.setProperty("--c", `var(--stroke-${s.type})`);
  }
  const n = Math.max(1, Math.round(CONTACT_SHOW_S * fps()));
  $("ov-contact").hidden = !strokes.some((x) => x.contact_s !== null && f >= frameOf(x.contact_s) && f < frameOf(x.contact_s) + n);
  drawPose();
}
// layer toggles, kept across reloads; [checkbox, localStorage key, default]
for (const [id, key, on] of [["overlay-on", "overlay", true], ["skeleton-on", "skeleton", true], ["raw-on", "rawPoints", false]]) {
  $(id).checked = (localStorage.getItem(key) ?? (on ? "1" : "0")) === "1";
  $(id).onchange = (e) => { localStorage.setItem(key, e.target.checked ? "1" : "0"); renderOverlay(); };
}

// --- skeleton (TLD-0006): data/poses/<file>.json from the pose engine, contract v1 ---
let pose = null; // the current video's pose file, or null
const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const sideOf = (name) => (name.startsWith("l_") ? "left" : name.startsWith("r_") ? "right" : "center");

async function loadPose() {
  const v = current;
  pose = null; // never draw the previous video's skeleton
  drawPose();
  say($("pose-msg"), "");
  if (!v.exists) return;
  let p = null, msg = "", warn = false;
  try {
    const r = await fetch(`/api/videos/${v.id}/pose`, { cache: "no-cache" }); // a re-run of make pose shows on reload
    if (r.status === 404) msg = "No skeleton for this video yet: run Body pose in the Pipeline panel below the video.";
    else if (!r.ok) [msg, warn] = [`Could not load the skeleton (${r.status}).`, true];
    else p = await r.json();
  } catch (e) {
    [msg, warn] = [`Could not load the skeleton: ${e.message}`, true];
  }
  if (v.id !== current?.id) return; // another video was selected meanwhile (Save details swaps in a new object for the same id)
  if (p && p.version !== 1) [p, msg, warn] = [null, `The pose file is version ${p.version}; this page reads version 1.`, true];
  const frames = Math.round(v.duration_s * v.fps);
  if (p && (Math.abs(p.frames - frames) > 1 || Math.abs(p.fps - v.fps) > 0.01)) {
    [msg, warn] = [`Warning: the pose file has ${p.frames} frames at ${p.fps.toFixed(3)} fps, the video ${frames} at ` +
      `${v.fps.toFixed(3)} fps. The skeleton may drift; re-run Body pose.`, true];
  }
  pose = p;
  say($("pose-msg"), msg, warn);
  drawPose();
}

function drawPose(f = shownFrame) {
  const c = $("pose"), g = c.getContext("2d"), skel = $("skeleton-on").checked;
  g.clearRect(0, 0, c.width, c.height);
  $("pose-legend").hidden = !pose || !skel;
  if (!pose) return;
  // source pixels -> canvas pixels, one factor per axis
  const sx = c.width / pose.width, sy = c.height / pose.height; // keypoints are in the decoder's pixels
  const lw = Math.max(2 * devicePixelRatio, c.height / 180), pts = pose.smooth[f];
  g.lineCap = "round";
  if (skel && pts) {
    for (const outline of [true, false]) { // a dark stroke under each line holds contrast on any court
      for (const [a, b] of pose.skeleton) {
        const p = pts[a], q = pts[b];
        if (!p || !q) continue; // a joint not seen: draw nothing rather than guess
        const sa = sideOf(pose.keypoints[a]), side = sa === sideOf(pose.keypoints[b]) ? sa : "center";
        g.setLineDash(!outline && side === "right" ? [2 * lw, 1.5 * lw] : []); // dashed right: not colour alone
        g.strokeStyle = token(outline ? "--outline" : `--${side}`);
        g.lineWidth = outline ? lw + 2 * devicePixelRatio : lw;
        g.beginPath();
        g.moveTo(p[0] * sx, p[1] * sy);
        g.lineTo(q[0] * sx, q[1] * sy);
        g.stroke();
      }
    }
    // a dot on every tracked joint, in its side's colour: shows exactly which points the model found
    g.setLineDash([]);
    g.lineWidth = devicePixelRatio;
    g.strokeStyle = token("--outline");
    pts.forEach((p, k) => {
      if (!p) return;
      g.fillStyle = token(`--${sideOf(pose.keypoints[k])}`);
      g.beginPath();
      g.arc(p[0] * sx, p[1] * sy, lw * 1.6, 0, 2 * Math.PI);
      g.fill();
      g.stroke();
    });
  }
  if ($("raw-on").checked) {
    g.fillStyle = token("--raw-point");
    g.strokeStyle = token("--outline");
    g.lineWidth = devicePixelRatio;
    g.setLineDash([]);
    for (const p of pose.raw[f] || []) {
      if (!p) continue;
      g.beginPath();
      g.arc(p[0] * sx, p[1] * sy, lw * 0.8, 0, 2 * Math.PI);
      g.fill();
      g.stroke();
    }
  }
}

$("play").onclick = togglePlay;
video.onclick = togglePlay;
$("prev-frame").onclick = () => stepFrame(-1);
$("next-frame").onclick = () => stepFrame(1);
$("back-1s").onclick = () => seek(video.currentTime - 1);
$("fwd-1s").onclick = () => seek(video.currentTime + 1);
$("speed").onchange = (e) => (video.playbackRate = Number(e.target.value));
$("seek").oninput = (e) => seek(Number(e.target.value));

// --- metadata form ---
function fillMeta() {
  $("meta").hidden = false;
  $("details-empty").hidden = true;
  $("details-box").open = !current.player; // out of the way once filled in
  $("m-player").value = current.player || "";
  $("m-hand").value = current.hand || "";
  $("m-date").value = dmy(current.played_on);
  $("m-date").removeAttribute("aria-invalid");
  $("m-tournament").value = current.tournament || "";
  say($("meta-msg"), "");
}

function parseDate(text) { // "dd/mm/yyyy" → ISO "yyyy-mm-dd" (what the API stores); "" → null; not a real day → undefined
  if (!text) return null;
  const m = /^(\d{2})\/(\d{2})\/(\d{4})$/.exec(text);
  if (!m) return undefined;
  const [, d, mo, y] = m, dt = new Date(Date.UTC(y, mo - 1, d)); // 31/02 rolls over to March: rejected below
  return dt.getUTCDate() === Number(d) && dt.getUTCMonth() === mo - 1 ? `${y}-${mo}-${d}` : undefined;
}

$("meta").onsubmit = async (e) => {
  e.preventDefault();
  const played_on = parseDate($("m-date").value.trim());
  $("m-date").removeAttribute("aria-invalid");
  if (played_on === undefined) {
    $("m-date").setAttribute("aria-invalid", "true");
    $("m-date").focus();
    return say($("meta-msg"), "Not saved: the date must be a real day as dd/mm/yyyy, e.g. 17/03/2013.", true);
  }
  const player = $("m-player").value.trim() || null;
  const body = {
    player,
    hand: player ? $("m-hand").value || null : null, // hand belongs to the player
    played_on,
    tournament: $("m-tournament").value.trim() || null,
  };
  try {
    await api("PATCH", `/api/videos/${current.id}`, body);
    await loadVideos(); // refresh the player list
    say($("meta-msg"), "Details saved.");
  } catch (err) {
    say($("meta-msg"), `Not saved: ${err.message}`, true); // the inputs keep what the user typed
  }
};

// --- strokes (TLD-0004) ---
const fmt = (t) => `${t.toFixed(2)} s`;
let strokes = [];
let selectedId = null; // stroke highlighted in the list and looped
let editingId = null; // stroke loaded into the marks, saved with PATCH
const marks = { start: null, contact: null, end: null };

$("types").replaceChildren(...TYPES.map(([type, label], n) => {
  const l = document.createElement("label");
  l.className = "type";
  l.style.setProperty("--c", `var(--stroke-${type})`);
  l.innerHTML = `<input type="radio" name="type"> <kbd>${n + 1}</kbd> <span></span>`;
  l.querySelector("input").value = type;
  l.querySelector("span").textContent = label;
  return l;
}));
const setType = (type) => (document.querySelector(`input[name=type][value="${type}"]`).checked = true);
const getType = () => document.querySelector("input[name=type]:checked").value;

function mark(which) {
  marks[which] = frameOf(video.currentTime) / fps(); // snap to the frame shown
  renderMarks();
}

function renderMarks() {
  for (const b of document.querySelectorAll(".jump")) {
    const t = marks[b.dataset.mark];
    b.disabled = t === null;
    b.textContent = t === null ? "—" : fmt(t);
    b.setAttribute("aria-label", t === null ? `${b.dataset.mark} not marked` : `Jump to ${b.dataset.mark}, ${fmt(t)}`);
  }
  $("stroke-legend").textContent = editingId ? "Edit stroke" : "New stroke";
  $("save").textContent = editingId ? "Update (Enter)" : "Save (Enter)";
}

function resetMarks() {
  Object.assign(marks, { start: null, contact: null, end: null });
  editingId = null;
  setType(localStorage.getItem("lastType") || "forehand"); // default = last used type
  say($("stroke-msg"), "");
  renderMarks();
}

function validate() { // mirrors the CHECK constraints of the strokes table (TLD-0002)
  if (marks.start === null || marks.end === null) return "Mark the start (Q) and the end (E) first.";
  if (!(marks.start < marks.end)) return "The end must be after the start.";
  if (marks.contact !== null && (marks.contact < marks.start || marks.contact > marks.end)) {
    return "The contact must be between the start and the end.";
  }
}

async function saveStroke() {
  const err = validate();
  if (err) return say($("stroke-msg"), err, true);
  const body = { type: getType(), start_s: marks.start, end_s: marks.end, contact_s: marks.contact };
  const wasEditing = editingId;
  try {
    if (editingId) await api("PATCH", `/api/strokes/${editingId}`, body);
    else await api("POST", `/api/videos/${current.id}/strokes`, body);
  } catch (e) {
    return say($("stroke-msg"), `Not saved: ${e.message}`, true); // marks are kept
  }
  localStorage.setItem("lastType", body.type);
  resetMarks();
  say($("stroke-msg"), `${wasEditing ? "Updated" : "Saved"} ${typeInfo(body.type)[1]} ${fmt(body.start_s)}–${fmt(body.end_s)}.`);
  await loadStrokes();
  if (!wasEditing) $("stroke-list").scrollTop = 0; // the new stroke is the top row
}

async function loadStrokes() {
  const v = current;
  try {
    strokes = await api("GET", `/api/videos/${v.id}/strokes`);
  } catch (e) {
    strokes = [];
    say($("stroke-msg"), `Could not load strokes: ${e.message}`, true);
  }
  if (v.id !== current?.id) return; // another video was selected meanwhile (Save details swaps in a new object for the same id)
  renderStrokes();
}

function pick(s) {
  selectedId = s.id;
  seekFrame(frameOf(s.start_s));
  renderStrokes();
}

function renderStrokes() {
  $("strokes-empty").hidden = !!current;
  $("stroke-ui").hidden = !current;
  $("stroke-none").hidden = strokes.length > 0;
  $("step-strokes").textContent = `${strokes.length} labelled (this page)`;
  // newest first (highest id); the API and the timeline keep start_s order
  $("stroke-list").replaceChildren(...[...strokes].sort((a, b) => b.id - a.id).map((s, row) => {
    const [, label] = typeInfo(s.type);
    const li = document.createElement("li");
    li.innerHTML = `<button type="button" class="pick"><span class="chip"></span><span></span></button>
      <button type="button">Edit</button> <button type="button">Delete</button>`;
    const [pickBtn, editBtn, delBtn] = li.querySelectorAll("button");
    pickBtn.querySelector(".chip").textContent = label;
    pickBtn.style.setProperty("--c", `var(--stroke-${s.type})`);
    pickBtn.lastChild.textContent = ` ${s.start_s.toFixed(2)}–${fmt(s.end_s)} (${fmt(s.end_s - s.start_s)})`;
    if (s.id === selectedId) pickBtn.setAttribute("aria-current", "true");
    editBtn.setAttribute("aria-label", `Edit ${label} at ${fmt(s.start_s)}`);
    delBtn.setAttribute("aria-label", `Delete ${label} at ${fmt(s.start_s)}`);
    pickBtn.onclick = () => pick(s);
    editBtn.onclick = () => {
      Object.assign(marks, { start: s.start_s, contact: s.contact_s, end: s.end_s });
      editingId = s.id;
      setType(s.type);
      say($("stroke-msg"), `Editing ${label}. Re-mark with Q, W, E, then press Enter.`);
      pick(s);
      renderMarks();
    };
    delBtn.onclick = async () => {
      if (!confirm(`Delete the ${label} stroke at ${fmt(s.start_s)}?`)) return;
      try {
        await api("DELETE", `/api/strokes/${s.id}`);
      } catch (e) {
        return say($("stroke-msg"), `Not deleted: ${e.message}`, true);
      }
      if (editingId === s.id) resetMarks();
      if (selectedId === s.id) selectedId = null;
      say($("stroke-msg"), "Stroke deleted.");
      await loadStrokes();
      // the focused button is gone: focus the row that took its place, else the one above, else the list
      const picks = $("stroke-list").querySelectorAll(".pick");
      (picks[Math.min(row, picks.length - 1)] || $("stroke-list")).focus();
    };
    return li;
  }));

  renderOverlay();
  const d = duration() || 1, pct = (t) => `${(100 * t) / d}%`;
  $("segments").replaceChildren(...strokes.map((s) => {
    const bar = document.createElement("div");
    bar.className = "seg";
    bar.textContent = typeInfo(s.type)[2];
    bar.title = `${typeInfo(s.type)[1]} ${fmt(s.start_s)}–${fmt(s.end_s)}`;
    bar.style.cssText = `left:${pct(s.start_s)};width:${pct(s.end_s - s.start_s)};--c:var(--stroke-${s.type})`;
    if (s.id === selectedId) bar.classList.add("selected");
    if (s.contact_s !== null) {
      const tick = document.createElement("span");
      tick.className = "tick";
      tick.style.left = `${(100 * (s.contact_s - s.start_s)) / (s.end_s - s.start_s)}%`;
      bar.append(tick);
    }
    bar.onclick = () => pick(s);
    return bar;
  }));
}

$("mark-start").onclick = () => mark("start");
$("mark-contact").onclick = () => mark("contact");
$("mark-end").onclick = () => mark("end");
$("clear-contact").onclick = () => { marks.contact = null; renderMarks(); };
for (const b of document.querySelectorAll(".jump")) b.onclick = () => { video.pause(); seekFrame(frameOf(marks[b.dataset.mark])); };
$("save").onclick = saveStroke;
$("cancel").onclick = resetMarks;

// --- pipeline (TLD-0007): the host worker runs the jobs; the page polls only while one is active ---
const ACTIVE = ["queued", "running", "cancelling"];
let poseJob = null; // the current video's latest pose job, or null
let jobsSeq = 0, pollTimer = null; // every loadJobs() call supersedes the ones before it (and their timers)
const two = (n) => String(n).padStart(2, "0");
const stamp = (iso) => { // UTC from the API → local dd/mm/yyyy HH:MM
  const d = new Date(iso);
  return `${two(d.getDate())}/${two(d.getMonth() + 1)}/${d.getFullYear()} ${two(d.getHours())}:${two(d.getMinutes())}`;
};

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

// --- keyboard ---
const isTyping = (el) => el.matches("textarea, select, input:not([type=range], [type=radio], [type=checkbox])");

const keys = {
  " ": togglePlay,
  ",": () => stepFrame(-1),
  ".": () => stepFrame(1),
  ArrowLeft: () => seek(video.currentTime - 1),
  ArrowRight: () => seek(video.currentTime + 1),
  "[": () => changeSpeed(-1),
  "]": () => changeSpeed(1),
  q: () => mark("start"), // Q W E sit together under the left hand
  w: () => mark("contact"),
  e: () => mark("end"),
  Enter: saveStroke,
  Escape: resetMarks,
};
TYPES.forEach(([type], n) => (keys[n + 1] = () => setType(type)));

document.addEventListener("keydown", (e) => {
  const t = e.target;
  if (e.ctrlKey || e.metaKey || e.altKey || isTyping(t)) return;
  // let buttons, links, radios and checkboxes keep their native activation keys
  if (e.key === " " && t.matches("button, summary, input[type=radio], input[type=checkbox]")) return;
  if (e.key === "Enter" && t.matches("button, a, summary")) return;
  if (e.key.startsWith("Arrow") && t.matches("input[type=radio]")) return; // native radio navigation
  const fn = keys[e.key.length === 1 ? e.key.toLowerCase() : e.key];
  if (!fn || !current?.exists) return;
  e.preventDefault();
  fn();
});

loadVideos();

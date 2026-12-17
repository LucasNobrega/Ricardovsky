"use strict";
const $ = (id) => document.getElementById(id);
const video = $("video");
let videos = [];
let current = null; // the selected video object from GET /api/videos

// --- server status (unchanged from the prototype) ---
async function checkHealth() {
  const status = document.querySelector(".status"), text = $("status-text");
  try {
    const r = await fetch("/api/health", { cache: "no-store" });
    const ok = r.ok && (await r.json()).status === "ok";
    status.dataset.state = ok ? "ok" : "down";
    text.textContent = ok ? "Server online" : "Server error";
  } catch {
    status.dataset.state = "down";
    text.textContent = "Server offline";
  }
}
checkHealth();
setInterval(checkHealth, 10000);
fetch("/api/info").then((r) => r.json())
  .then((i) => ($("version").textContent = `${i.name} v${i.version} (${i.phase})`))
  .catch(() => {});

// --- API ---
async function api(method, path, body) {
  const r = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const d = (await r.json()).detail;
      msg = Array.isArray(d) ? d.map((x) => x.msg).join("; ") : String(d);
    } catch {}
    throw new Error(`${msg} (${r.status})`);
  }
  return r.status === 204 ? null : r.json();
}

function say(el, text, error = false) {
  el.textContent = text;
  el.classList.toggle("error", error);
}

// --- library ---
async function loadVideos() {
  try {
    videos = await api("GET", "/api/videos");
  } catch (e) {
    say($("library-msg"), `Could not load videos: ${e.message}`, true);
    return;
  }
  say($("library-msg"), videos.length ? "" : "No videos yet. Drop a video into data/ and reload.");
  $("players").replaceChildren(...[...new Set(videos.map((v) => v.player).filter(Boolean))]
    .map((name) => Object.assign(document.createElement("option"), { value: name })));
  current = videos.find((v) => v.id === current?.id) || null;
  renderLibrary();
  selectFromHash();
}

function renderLibrary() {
  $("library-list").replaceChildren(...videos.map((v) => {
    const a = document.createElement("a");
    a.href = `#video=${v.id}`;
    if (current && v.id === current.id) a.setAttribute("aria-current", "true");
    const strokes = `${v.stroke_count} stroke${v.stroke_count === 1 ? "" : "s"}`;
    a.innerHTML = `<span class="name"></span><span class="meta"></span>`;
    a.querySelector(".name").textContent = v.filename;
    a.querySelector(".meta").textContent = `${v.player || "No player"} · ${strokes}`;
    if (!v.exists) a.insertAdjacentHTML("beforeend", ' <span class="badge">Missing</span>');
    const li = document.createElement("li");
    li.append(a);
    return li;
  }));
}

function selectFromHash() {
  const id = Number(new URLSearchParams(location.hash.slice(1)).get("video"));
  const v = videos.find((x) => x.id === id);
  if (v && v.id !== current?.id) select(v);
}
window.addEventListener("hashchange", selectFromHash);

function select(v) {
  current = v;
  renderLibrary();
  fillMeta();
  selectedId = null;
  strokes = []; // no stale overlay from the previous video while its strokes load
  shownFrame = 0; // the new video opens on frame 0
  resetMarks();
  $("stroke-form").disabled = !v.exists;
  loadStrokes();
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

// --- overlay over the picture (stroke + contact now; the skeleton canvas goes in the same #overlay later) ---
const CONTACT_SHOW_S = 0.2; // long enough to see at 1×; frame-stepping shows it exactly from the contact frame
let shownFrame = 0;

function fitOverlay() { // #overlay = the picture's box inside <video> (object-fit: contain letterboxes it)
  const W = video.clientWidth, H = video.clientHeight, vw = video.videoWidth || W, vh = video.videoHeight || H;
  const k = Math.min(W / vw, H / vh), w = vw * k, h = vh * k;
  Object.assign($("overlay").style, { left: `${(W - w) / 2}px`, top: `${(H - h) / 2}px`, width: `${w}px`, height: `${h}px` });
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
}
$("overlay-on").checked = localStorage.getItem("overlay") !== "0";
$("overlay-on").onchange = (e) => { localStorage.setItem("overlay", e.target.checked ? "1" : "0"); renderOverlay(); };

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
  $("m-date").value = current.played_on?.split("-").reverse().join("/") || ""; // ISO → dd/mm/yyyy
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
    await loadVideos(); // refresh the player list and the library
    say($("meta-msg"), "Details saved.");
  } catch (err) {
    say($("meta-msg"), `Not saved: ${err.message}`, true); // the inputs keep what the user typed
  }
};

// --- strokes (TLD-0004) ---
const TYPES = [ // [API value, label, short label on the timeline]
  ["serve", "Serve", "S"], ["forehand", "Forehand", "FH"], ["backhand", "Backhand", "BH"],
  ["forehand_volley", "FH volley", "FV"], ["backhand_volley", "BH volley", "BV"],
  ["overhead", "Overhead", "OH"], ["other", "Other", "O"],
];
const typeInfo = (type) => TYPES.find((x) => x[0] === type) || [type, type, "?"];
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
  if (v !== current) return; // another video was selected meanwhile
  v.stroke_count = strokes.length;
  renderLibrary();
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

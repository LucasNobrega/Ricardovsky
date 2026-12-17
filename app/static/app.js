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
const frameOf = (t) => Math.round(t * fps());

function seek(t) {
  video.currentTime = Math.min(Math.max(t, 0), duration());
}
function stepFrame(n) {
  video.pause();
  seek((frameOf(video.currentTime) + n) / fps());
}
function togglePlay() {
  if (video.paused) video.play(); else video.pause();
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
}
for (const ev of ["timeupdate", "seeked", "play", "pause", "loadedmetadata"]) video.addEventListener(ev, render);
if ("requestVideoFrameCallback" in video) {
  const onFrame = () => { render(); video.requestVideoFrameCallback(onFrame); };
  video.requestVideoFrameCallback(onFrame);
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
  $("m-player").value = current.player || "";
  $("m-hand").value = current.hand || "";
  $("m-date").value = current.played_on || "";
  $("m-tournament").value = current.tournament || "";
  say($("meta-msg"), "");
}

$("meta").onsubmit = async (e) => {
  e.preventDefault();
  const player = $("m-player").value.trim() || null;
  const body = {
    player,
    hand: player ? $("m-hand").value || null : null, // hand belongs to the player
    played_on: $("m-date").value || null,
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
};

document.addEventListener("keydown", (e) => {
  const t = e.target;
  if (e.ctrlKey || e.metaKey || e.altKey || isTyping(t)) return;
  // let buttons, links, radios and checkboxes keep their native activation keys
  if (e.key === " " && t.matches("button, summary, input[type=radio], input[type=checkbox]")) return;
  if (e.key === "Enter" && t.matches("button, a, summary")) return;
  if (e.key.startsWith("Arrow") && t.matches("input[type=radio]")) return; // native radio navigation
  const fn = keys[e.key];
  if (!fn || !current?.exists) return;
  e.preventDefault();
  fn();
});

loadVideos();

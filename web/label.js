// Labelling page (TLD-0004, TLD-0005), the entry module: video switcher, player, overlay, details form, keys.
// skeleton.js, strokes.js and pipeline.js read the selected video and the player from here.
import { $, api, CONFIG, dmy, say, TYPES, typeInfo } from "./common.js";
import { drawCourt, loadCourt } from "./court.js";
import { drawObjects, loadObjects } from "./objects.js";
import { openPipeline } from "./pipeline.js";
import { drawPose, loadPose } from "./skeleton.js";
import { clearStrokes, fmt, loadStrokes, mark, renderStrokes, resetMarks, saveStroke, selectedId, setType, strokes } from "./strokes.js";

export const video = $("video");
let videos = [];
export let current = null; // the selected video object from GET /api/videos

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
  clearStrokes(); // no stale overlay from the previous video while its strokes load
  shownFrame = 0; // the new video opens on frame 0
  resetMarks();
  $("stroke-form").disabled = !v.exists;
  loadStrokes();
  loadPose();
  loadCourt();
  loadObjects();
  openPipeline(); // nor the previous video's pipeline state either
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
export const fps = () => current?.fps || 30;
export const duration = () => (Number.isFinite(video.duration) ? video.duration : current?.duration_s || 0);
// Frame i covers [i/fps, (i+1)/fps). Seeking to the exact boundary can show frame i-1, so frame seeks
// land on the midpoint; marks store the frame's start i/fps (epsilon absorbs float error on reload).
export const frameOf = (t) => Math.floor(t * fps() + 1e-6);
export const seekFrame = (i) => seek((i + 0.5) / fps());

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
const CONTACT_SHOW_S = CONFIG.ui.contact_show_s; // 0.2 s default: long enough to see at 1×; frame-stepping shows it exactly from the contact frame
export let shownFrame = 0;

function fitOverlay() { // #overlay = the picture's box inside <video> (object-fit: contain letterboxes it)
  const W = video.clientWidth, H = video.clientHeight, vw = video.videoWidth || W, vh = video.videoHeight || H;
  const k = Math.min(W / vw, H / vh), w = vw * k, h = vh * k;
  Object.assign($("overlay").style, { left: `${(W - w) / 2}px`, top: `${(H - h) / 2}px`, width: `${w}px`, height: `${h}px` });
  for (const c of [$("pose"), $("court"), $("objects")]) { // device pixels, so lines stay sharp on HiDPI screens
    c.width = Math.round(w * devicePixelRatio);
    c.height = Math.round(h * devicePixelRatio);
  }
  drawPose();
  drawCourt();
  drawObjects();
}
new ResizeObserver(fitOverlay).observe(video);
video.addEventListener("loadedmetadata", fitOverlay);

export function renderOverlay(f = shownFrame) {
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
  drawCourt();
  drawObjects();
}
// layer toggles, kept across reloads; [checkbox, localStorage key, first-visit default from [ui] layers]
const LAYERS = CONFIG.ui.layers;
for (const [id, key, on] of [["overlay-on", "overlay", LAYERS.overlay], ["skeleton-on", "skeleton", LAYERS.skeleton], ["raw-on", "rawPoints", LAYERS.raw_points], ["court-on", "court", LAYERS.court], ["ball-on", "ball", LAYERS.ball], ["racket-on", "racket", LAYERS.racket]]) {
  $(id).checked = (localStorage.getItem(key) ?? (on ? "1" : "0")) === "1";
  $(id).onchange = (e) => { localStorage.setItem(key, e.target.checked ? "1" : "0"); renderOverlay(); };
}

$("play").onclick = togglePlay;
video.onclick = togglePlay;
$("prev-frame").onclick = () => stepFrame(-1);
$("next-frame").onclick = () => stepFrame(1);
$("back-1s").onclick = () => seek(video.currentTime - 1);
$("fwd-1s").onclick = () => seek(video.currentTime + 1);
$("speed").replaceChildren(...CONFIG.ui.playback_rates.map((r) => new Option(`${r}×`, r, r === 1, r === 1)));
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

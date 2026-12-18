// Strokes (TLD-0004): the type picker, the marks, save/edit/delete, the list and the timeline bars.
import { $, api, say, TYPES, typeInfo } from "./common.js";
import { current, duration, fps, frameOf, renderOverlay, seekFrame, video } from "./label.js";

export const fmt = (t) => `${t.toFixed(2)} s`;
export let strokes = [];
export let selectedId = null; // stroke highlighted in the list and looped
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
// a type gone from the list (a saved "other" before migration 3) falls back to the first one
export const setType = (type) => ((document.querySelector(`input[name=type][value="${type}"]`) || document.querySelector("input[name=type]")).checked = true);
const getType = () => document.querySelector("input[name=type]:checked").value;

export function mark(which) {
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

export function resetMarks() {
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

export async function saveStroke() {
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

export async function loadStrokes() {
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

export function clearStrokes() {
  selectedId = null;
  strokes = [];
}

function pick(s) {
  selectedId = s.id;
  seekFrame(frameOf(s.start_s));
  renderStrokes();
}

export function renderStrokes() {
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

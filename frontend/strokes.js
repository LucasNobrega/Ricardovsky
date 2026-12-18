// Strokes (TLD-0004): the type picker, the marks, save/edit/delete, the list and the timeline bars.
// Stroke sets (TLD-0012): the set shown and saved into, its management, and a second set to compare with.
import { $, api, say, TYPES, typeInfo } from "./common.js";
import { current, duration, fps, frameOf, renderOverlay, seekFrame, video } from "./label.js";

export const fmt = (t) => `${t.toFixed(2)} s`;
export let strokes = []; // the strokes of the set shown
let sets = []; // the video's stroke sets, newest first
let setId = null; // the set shown, edited and saved into
let compareId = null, other = []; // the "Compare with" set and its strokes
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

// The two panes of the side column (marks, list): open or collapsed, and their height, kept across reloads
for (const [pane, body] of [["pane-edit", "edit-body"], ["pane-list", "stroke-list"]]) {
  const d = $(pane), b = $(body), h = localStorage.getItem(`${pane}.height`);
  d.open = localStorage.getItem(`${pane}.open`) !== "0";
  d.ontoggle = () => localStorage.setItem(`${pane}.open`, d.open ? "1" : "0");
  if (h) b.style.height = h;
  new ResizeObserver(() => b.style.height && localStorage.setItem(`${pane}.height`, b.style.height)).observe(b); // set by the drag
}

export async function saveStroke() {
  const err = validate();
  if (err) return say($("stroke-msg"), err, true);
  const body = { type: getType(), start_s: marks.start, end_s: marks.end, contact_s: marks.contact };
  const wasEditing = editingId;
  try {
    if (!setId) setId = (await api("POST", `/api/videos/${current.id}/stroke-sets`, { name: "Manual" })).id; // a fresh video
    if (editingId) await api("PATCH", `/api/strokes/${editingId}`, body);
    else await api("POST", `/api/stroke-sets/${setId}/strokes`, body);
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
    const got = await api("GET", `/api/videos/${v.id}/stroke-sets`);
    if (v.id !== current?.id) return;
    sets = got;
    if (!sets.some((x) => x.id === setId)) setId = (sets.find((x) => x.is_best) || sets[0])?.id ?? null; // default: the best
    if (compareId === setId || !sets.some((x) => x.id === compareId)) compareId = null;
    [strokes, other] = await Promise.all([setId, compareId].map((id) => (id ? api("GET", `/api/stroke-sets/${id}/strokes`) : [])));
  } catch (e) {
    strokes = other = [];
    say($("stroke-msg"), `Could not load strokes: ${e.message}`, true);
  }
  if (v.id !== current?.id) return; // another video was selected meanwhile (Save details swaps in a new object for the same id)
  renderStrokes();
}

export function clearStrokes() {
  closeName();
  selectedId = setId = compareId = null;
  strokes = other = sets = [];
}

// --- stroke sets ---
const setLabel = (x) => `${x.is_best ? "★ " : ""}${x.name} · ${x.stroke_count}${x.source === "auto" ? " · auto" : ""}`;
const setOption = (x) => Object.assign(new Option(setLabel(x), x.id), { title: x.params ? JSON.stringify(x.params) : "by hand" });
const shown = () => sets.find((x) => x.id === setId);

function renderSets() {
  const cur = shown();
  $("set-select").replaceChildren(...(sets.length ? sets.map(setOption) : [new Option("None yet: saving a stroke makes Manual", "")]));
  $("set-select").value = setId ?? "";
  $("set-select").disabled = !sets.length;
  for (const id of ["set-copy", "set-rename", "set-delete"]) $(id).disabled = !cur;
  $("set-best").disabled = !cur || cur.is_best;
  $("compare-select").replaceChildren(new Option("Nothing", ""), ...sets.filter((x) => x !== cur).map(setOption));
  $("compare-select").value = compareId ?? "";
  $("compare-select").disabled = sets.length < 2;
  const noBest = sets.length && !sets.some((x) => x.is_best);
  say($("compare-msg"), compareId ? compare(strokes, other) : noBest ? "No best set: pick one and press Set as best." : "");
}

// Contacts paired one to one, nearest first, within tol: match() of engines/strokes/evaluate.py, the shown set as truth
const AS_CLASS = { forehand_volley: "unknown", backhand_volley: "unknown", overhead: "unknown" }; // as the evaluation counts them
const cls = (type) => AS_CLASS[type] || type;
function compare(truth, pred, tol = 0.15) {
  const t = truth.filter((x) => x.contact_s !== null), p = pred.filter((x) => x.contact_s !== null);
  const pairs = t.flatMap((a, i) => p.map((b, j) => [Math.abs(a.contact_s - b.contact_s), i, j]))
    .filter(([d]) => d <= tol).sort((x, y) => x[0] - y[0]);
  const ti = new Set(), pj = new Set();
  let err = 0, same = 0;
  for (const [d, i, j] of pairs) {
    if (ti.has(i) || pj.has(j)) continue;
    ti.add(i);
    pj.add(j);
    err += d;
    same += cls(t[i].type) === cls(p[j].type);
  }
  const n = ti.size;
  return `${n} of ${t.length} contacts matched within ±${tol} s, ${p.length - n} extra` +
    (n ? `; ${Math.round((1000 * err) / n)} ms apart on average, ${same} of ${n} the same type.` : ".");
}

function show(id) { // another set (null: the best, or the newest); marks and selection belong to the old one
  setId = id;
  selectedId = null;
  resetMarks();
}

async function setAction(what, fn) {
  say($("stroke-msg"), "");
  try {
    await fn();
  } catch (e) {
    return say($("stroke-msg"), `${what}: ${e.message}`, true);
  }
  await loadStrokes();
}

const onPick = (fn) => (e) => { e.target.blur(); fn(Number(e.target.value) || null); }; // a focused <select> eats the shortcuts
$("set-select").onchange = onPick((id) => { show(id); loadStrokes(); });
$("compare-select").onchange = onPick((id) => { compareId = id; loadStrokes(); });
// New, Copy and Rename ask the name in the inline form under the buttons; naming(name) sends it
let naming = null;
function askName(label, value, action) {
  naming = action;
  $("set-name-label").textContent = label;
  $("set-name").value = value;
  $("set-name-form").hidden = false;
  $("set-name").select();
  $("set-name").focus();
}
function closeName() {
  naming = null;
  $("set-name-form").hidden = true;
}
$("set-name-form").onsubmit = async (e) => {
  e.preventDefault();
  const name = $("set-name").value.trim();
  if (!name) return $("set-name").focus();
  try {
    await naming(name);
  } catch (err) {
    return say($("stroke-msg"), `Not saved: ${err.message}`, true); // the form stays open with the name typed
  }
  closeName();
  say($("stroke-msg"), "");
  await loadStrokes();
};
$("set-name-cancel").onclick = closeName;
$("set-name").onkeydown = (e) => e.key === "Escape" && closeName(); // the page's Esc shortcut skips text fields
const createSet = async (body) => show((await api("POST", `/api/videos/${current.id}/stroke-sets`, body)).id);
$("set-new").onclick = () => askName("Name of the new set", "", (name) => createSet({ name }));
$("set-copy").onclick = () => {
  const from = shown();
  askName(`Copy ${from.name} as`, `${from.name} copy`, (name) => createSet({ name, copy_from: from.id }));
};
$("set-rename").onclick = () => {
  const id = setId;
  askName("New name", shown().name, (name) => api("PATCH", `/api/stroke-sets/${id}`, { name }));
};
$("set-best").onclick = () => setAction("Not set as best", () => api("PATCH", `/api/stroke-sets/${setId}`, { is_best: true }));
$("set-delete").onclick = () => {
  const x = shown();
  if (!confirm(`Delete the stroke set ${x.name} and its ${x.stroke_count} strokes?`)) return;
  setAction("Not deleted", async () => {
    await api("DELETE", `/api/stroke-sets/${x.id}`);
    show(null);
  });
};

function pick(s) {
  selectedId = s.id;
  seekFrame(frameOf(s.start_s));
  renderStrokes();
}

export function renderStrokes() {
  $("strokes-empty").hidden = !!current;
  $("stroke-ui").hidden = !current;
  $("stroke-none").hidden = strokes.length > 0;
  $("stroke-count").textContent = `(${strokes.length})`;
  renderSets();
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
  $("segments").replaceChildren(...strokes.map((s) => segment(s, true)));
  $("segments-compare").hidden = !compareId;
  $("segments-compare").replaceChildren(...other.map((s) => segment(s, false)));
}

function segment(s, pickable) {
  const d = duration() || 1, pct = (t) => `${(100 * t) / d}%`;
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
  if (pickable) bar.onclick = () => pick(s);
  return bar;
}

$("mark-start").onclick = () => mark("start");
$("mark-contact").onclick = () => mark("contact");
$("mark-end").onclick = () => mark("end");
$("clear-contact").onclick = () => { marks.contact = null; renderMarks(); };
for (const b of document.querySelectorAll(".jump")) b.onclick = () => { video.pause(); seekFrame(frameOf(marks[b.dataset.mark])); };
$("save").onclick = saveStroke;
$("cancel").onclick = resetMarks;

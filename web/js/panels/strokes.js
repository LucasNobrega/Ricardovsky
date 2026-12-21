// Strokes (TLD-0004, TLD-0012): StrokeStore holds the video's stroke sets and the strokes of the set shown;
// StrokeEditor (the marks and the type picker, Save), StrokeSets (the set shown and saved into, its management, a
// second set to compare with) and StrokeList (the list and the timeline bars) show and change it.
import { $, say, TYPES, typeInfo } from "../common.js";
import { reviewList, reviewPosition } from "../stroke-review.js";
import { lastAdded } from "../live.js";

export const fmt = (t) => `${t.toFixed(2)} s`;

export class StrokeStore {
  constructor(client) {
    this.api = client;
    this.video = null;
    this.listeners = []; // fn(), after every load
    this.onError = () => {}; // fn(message)
    this.clear();
  }

  clear() {
    this.sets = []; // the video's stroke sets, newest first
    this.strokes = []; // the strokes of the set shown
    this.setId = null; // the set shown, edited and saved into
    this.compareId = null; // the "Compare with" set,
    this.other = []; // and its strokes
    this.selectedId = null; // the stroke highlighted in the list and looped
    this.added = []; // the ids of the strokes added since the video was opened, newest last: Delete last undoes them
  }

  open(v) {
    this.video = v;
    this.clear(); // no stale overlay from the previous video while its strokes load
    return this.load();
  }

  shown() { return this.sets.find((x) => x.id === this.setId); }
  selected() { return this.strokes.find((x) => x.id === this.selectedId); }

  async load() {
    const v = this.video;
    try {
      const sets = await this.api.get(`/api/videos/${v.id}/stroke-sets`);
      if (v.id !== this.video.id) return;
      this.sets = sets;
      if (!sets.some((x) => x.id === this.setId)) this.setId = (sets.find((x) => x.is_best) || sets[0])?.id ?? null; // default: the best
      if (this.compareId === this.setId || !sets.some((x) => x.id === this.compareId)) this.compareId = null;
      [this.strokes, this.other] = await Promise.all([this.setId, this.compareId]
        .map((id) => (id ? this.api.get(`/api/stroke-sets/${id}/strokes`) : [])));
    } catch (e) {
      this.strokes = this.other = [];
      this.onError(`Could not load strokes: ${e.message}`);
    }
    if (v.id !== this.video.id) return; // another video was selected meanwhile
    for (const fn of this.listeners) fn();
  }

  async save(body, editingId) { // a new stroke into the set shown (a fresh video gets one, Manual), or an edit
    if (!this.setId) this.setId = (await this.api.post(`/api/videos/${this.video.id}/stroke-sets`, { name: "Manual" })).id;
    if (editingId) await this.api.patch(`/api/strokes/${editingId}`, body);
    else this.added.push((await this.api.post(`/api/stroke-sets/${this.setId}/strokes`, body)).id);
  }
}

export class StrokeEditor {
  constructor(store, player) {
    this.store = store;
    this.player = player;
    this.marks = { start: null, contact: null, end: null };
    this.editingId = null; // the stroke loaded into the marks, saved with PATCH
    store.onError = (msg) => this.say(msg, true);
    this.typePicker();
    $("mark-start").onclick = () => this.mark("start");
    $("mark-contact").onclick = () => this.mark("contact");
    $("mark-end").onclick = () => this.mark("end");
    $("clear-contact").onclick = () => { this.marks.contact = null; this.render(); };
    for (const b of document.querySelectorAll(".jump")) {
      b.onclick = () => { player.video.pause(); player.seekFrame(player.frameOf(this.marks[b.dataset.mark])); };
    }
    $("save").onclick = () => this.save();
    $("cancel").onclick = () => this.reset();
  }

  typePicker() {
    $("types").replaceChildren(...TYPES.map(([type, label], n) => {
      const l = document.createElement("label");
      l.className = "type";
      l.style.setProperty("--c", `var(--stroke-${type})`);
      l.innerHTML = `<input type="radio" name="type"> <kbd>${n + 1}</kbd> <span></span>`;
      l.querySelector("input").id = "type-" + type;
      l.querySelector("input").value = type;
      l.querySelector("span").textContent = label;
      return l;
    }));
  }

  open(v) {
    $("stroke-form").disabled = !v.exists;
    this.reset();
  }

  say(text, error = false) { say($("stroke-msg"), text, error); }

  // a type gone from the list (a saved "other" before migration 3) falls back to the first one
  setType(type) {
    (document.querySelector(`input[name=type][value="${type}"]`) || document.querySelector("input[name=type]")).checked = true;
  }

  getType() { return document.querySelector("input[name=type]:checked").value; }

  mark(which) {
    this.marks[which] = this.player.frameOf(this.player.video.currentTime) / this.player.fps(); // snap to the frame shown
    this.render();
  }

  render() {
    for (const b of document.querySelectorAll(".jump")) {
      const t = this.marks[b.dataset.mark];
      b.disabled = t === null;
      b.textContent = t === null ? "—" : fmt(t);
      b.setAttribute("aria-label", t === null ? `${b.dataset.mark} not marked` : `Jump to ${b.dataset.mark}, ${fmt(t)}`);
    }
    $("stroke-legend").textContent = this.editingId ? "Edit stroke" : "New stroke";
    $("save-label").textContent = this.editingId ? "Update" : "Save";
  }

  reset() {
    Object.assign(this.marks, { start: null, contact: null, end: null });
    this.editingId = null;
    this.setType(localStorage.getItem("lastType") || "forehand"); // default = last used type
    this.say("");
    this.render();
  }

  edit(s) { // the stroke into the marks, saved with PATCH
    Object.assign(this.marks, { start: s.start_s, contact: s.contact_s, end: s.end_s });
    this.editingId = s.id;
    this.setType(s.type);
    this.say(`Editing ${typeInfo(s.type)[1]}. Adjust the marks, then save.`);
    this.render();
  }

  validate() { // mirrors the CHECK constraints of the strokes table (TLD-0002)
    const { start, contact, end } = this.marks;
    if (start === null || end === null) return "Mark the start (Q) and the end (E) first.";
    if (!(start < end)) return "The end must be after the start.";
    if (contact !== null && (contact < start || contact > end)) return "The contact must be between the start and the end.";
  }

  async save() {
    const err = this.validate();
    if (err) return this.say(err, true);
    const m = this.marks, body = { type: this.getType(), start_s: m.start, end_s: m.end, contact_s: m.contact };
    const wasEditing = this.editingId;
    try {
      await this.store.save(body, this.editingId);
    } catch (e) {
      return this.say(`Not saved: ${e.message}`, true); // marks are kept
    }
    localStorage.setItem("lastType", body.type);
    this.reset();
    this.say(`${wasEditing ? "Updated" : "Saved"} ${typeInfo(body.type)[1]} ${fmt(body.start_s)}–${fmt(body.end_s)}.`);
    await this.store.load();
    if (!wasEditing && !$("stroke-chronological").checked && !$("stroke-filter").value) $("stroke-list").scrollTop = 0;
  }
}

// Contacts paired one to one, nearest first, within tol: match() of engines/strokes/evaluate.py, the shown set as truth
const AS_CLASS = { forehand_volley: "unknown", backhand_volley: "unknown", overhead: "unknown" }; // as the evaluation counts them
const cls = (type) => AS_CLASS[type] || type;
export function compare(truth, pred, tol = 0.15) {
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

const setLabel = (x) => `${x.is_best ? "★ " : ""}${x.name} · ${x.stroke_count}${x.source === "auto" ? " · auto" : ""}`;
const setOption = (x) => Object.assign(new Option(setLabel(x), x.id), { title: x.params ? JSON.stringify(x.params) : "by hand" });

export class StrokeSets {
  constructor(store, editor) {
    this.store = store;
    this.editor = editor;
    this.naming = null; // New, Copy and Rename ask the name in the inline form under the buttons; naming(name) sends it
    store.listeners.push(() => this.render());
    const onPick = (fn) => (e) => { e.target.blur(); fn(Number(e.target.value) || null); }; // a focused <select> eats the shortcuts
    $("set-select").onchange = onPick((id) => { this.show(id); store.load(); });
    $("compare-select").onchange = onPick((id) => { store.compareId = id; store.load(); });
    this.nameForm();
    this.buttons();
  }

  open() { this.closeName(); }

  show(id) { // another set (null: the best, or the newest); marks and selection belong to the old one
    this.store.setId = id;
    this.store.selectedId = null;
    this.editor.reset();
  }

  render() {
    const { sets, setId, compareId } = this.store, cur = this.store.shown();
    $("set-select").replaceChildren(...(sets.length ? sets.map(setOption) : [new Option("None yet: saving a stroke makes Manual", "")]));
    $("set-select").value = setId ?? "";
    $("set-select").disabled = !sets.length;
    for (const id of ["set-copy", "set-rename", "set-delete"]) $(id).disabled = !cur;
    $("feedback-hint").hidden = cur?.source !== "auto";
    $("set-best").disabled = !cur || cur.is_best;
    $("compare-select").replaceChildren(new Option("Nothing", ""), ...sets.filter((x) => x !== cur).map(setOption));
    $("compare-select").value = compareId ?? "";
    $("compare-select").disabled = sets.length < 2;
    const noBest = sets.length && !sets.some((x) => x.is_best);
    say($("compare-msg"), compareId ? compare(this.store.strokes, this.store.other) : noBest ? "No best set: pick one and press Set as best." : "");
  }

  async action(what, fn) {
    this.editor.say("");
    try {
      await fn();
    } catch (e) {
      return this.editor.say(`${what}: ${e.message}`, true);
    }
    await this.store.load();
  }

  askName(label, value, action) {
    this.naming = action;
    $("set-name-label").textContent = label;
    $("set-name").value = value;
    $("set-name-form").hidden = false;
    $("set-name").select();
    $("set-name").focus();
  }

  closeName() {
    this.naming = null;
    $("set-name-form").hidden = true;
  }

  nameForm() {
    $("set-name-form").onsubmit = async (e) => {
      e.preventDefault();
      const name = $("set-name").value.trim();
      if (!name) return $("set-name").focus();
      try {
        await this.naming(name);
      } catch (err) {
        return this.editor.say(`Not saved: ${err.message}`, true); // the form stays open with the name typed
      }
      this.closeName();
      this.editor.say("");
      await this.store.load();
    };
    $("set-name-cancel").onclick = () => this.closeName();
    $("set-name").onkeydown = (e) => e.key === "Escape" && this.closeName(); // the page's Esc shortcut skips text fields
  }

  buttons() {
    const store = this.store, api = store.api;
    const create = async (body) => this.show((await api.post(`/api/videos/${store.video.id}/stroke-sets`, body)).id);
    $("set-new").onclick = () => this.askName("Name of the new set", "", (name) => create({ name }));
    $("set-copy").onclick = () => {
      const from = store.shown();
      this.askName(`Copy ${from.name} as`, `${from.name} copy`, (name) => create({ name, copy_from: from.id }));
    };
    $("set-rename").onclick = () => {
      const id = store.setId;
      this.askName("New name", store.shown().name, (name) => api.patch(`/api/stroke-sets/${id}`, { name }));
    };
    $("set-best").onclick = () => this.action("Not set as best", () => api.patch(`/api/stroke-sets/${store.setId}`, { is_best: true }));
    $("set-delete").onclick = () => {
      const x = store.shown();
      if (!confirm(`Delete the stroke set ${x.name} and its ${x.stroke_count} strokes?`)) return;
      this.action("Not deleted", async () => {
        await api.delete(`/api/stroke-sets/${x.id}`);
        this.show(null);
      });
    };
  }
}

export class StrokeList {
  constructor(store, editor, player, overlay, live) {
    this.store = store;
    this.editor = editor;
    this.player = player;
    this.overlay = overlay;
    this.live = live;
    store.listeners.push(() => this.render());
    player.video.addEventListener("loadedmetadata", () => this.render()); // segment positions use the real duration
    player.tickListeners.push((t) => { // Loop: the selected stroke plays over and over
      const sel = store.selected(), v = player.video;
      if (sel && $("loop").checked && !v.paused && t >= sel.end_s) player.seekFrame(player.frameOf(sel.start_s));
    });
    $("stroke-filter").onchange = () => this.renderList();
    $("stroke-chronological").onchange = () => this.renderList();
    $("stroke-prev").onclick = () => this.move("previous");
    $("stroke-next").onclick = () => this.move("next");
    this.panes();
  }

  panes() { // the two panes of the side column (marks, list): open or collapsed, and their height, kept across reloads
    for (const [pane, body] of [["pane-edit", "edit-body"], ["pane-list", "stroke-list"]]) {
      const d = $(pane), b = $(body), h = localStorage.getItem(`${pane}.height`);
      d.open = localStorage.getItem(`${pane}.open`) !== "0";
      d.ontoggle = () => localStorage.setItem(`${pane}.open`, d.open ? "1" : "0");
      if (h) b.style.height = h;
      new ResizeObserver(() => b.style.height && localStorage.setItem(`${pane}.height`, b.style.height)).observe(b); // set by the drag
    }
  }

  move(direction) {
    if (this.live.held) return; // Seeking would change the duration of a live label.
    const target = this.navigation?.[direction];
    // The displayed list can briefly belong to the previous video or set during a load.
    if (!target || this.listSetId !== this.store.setId || !this.store.strokes.includes(target)) return;
    this.pick(target);
    const list = $("stroke-list");
    const current = list.querySelector('[aria-current="true"]');
    if (!current) return;
    // Keep the video in view by scrolling only the list.
    const row = current.getBoundingClientRect(), box = list.getBoundingClientRect();
    if (row.top < box.top) list.scrollTop += row.top - box.top;
    else if (row.bottom > box.bottom) list.scrollTop += row.bottom - box.bottom;
  }

  pick(s) {
    this.store.selectedId = s.id;
    this.player.seekFrame(this.player.frameOf(s.start_s));
    this.render();
  }

  render() {
    const { strokes, other, compareId, video } = this.store;
    $("strokes-empty").hidden = !!video;
    $("stroke-ui").hidden = !video;
    $("stroke-none").hidden = strokes.length > 0;
    $("stroke-count").textContent = `(${strokes.length})`;
    this.renderList();
    this.overlay.draw();
    $("segments").replaceChildren(...strokes.map((s) => this.segment(s, true)));
    $("segments-compare").hidden = !compareId;
    $("segments-compare").replaceChildren(...other.map((s) => this.segment(s, false)));
  }

  renderList() {
    const { strokes, setId } = this.store;
    const filter = $("stroke-filter");
    const { counts, selected, rows } = reviewList(strokes,
      setId === this.listSetId ? filter.value : "", $("stroke-chronological").checked);
    this.listSetId = setId;
    filter.replaceChildren(new Option(`All types (${strokes.length})`, ""),
      ...TYPES.filter(([type]) => counts.has(type)).map(([type, label]) => new Option(`${label} (${counts.get(type)})`, type)));
    filter.value = selected;
    filter.disabled = !strokes.length;
    this.navigation = reviewPosition(rows, this.store.selectedId);
    const { previous, next, position, total } = this.navigation;
    $("stroke-nav").hidden = !total;
    $("stroke-prev").disabled = !previous;
    $("stroke-next").disabled = !next;
    $("stroke-position").textContent = position ? `${position} of ${total}` : `${total} listed`;
    $("stroke-list").replaceChildren(...rows.map((s, row) => this.row(s, row)));
  }

  row(s, row) {
    const [, label] = typeInfo(s.type);
    const li = document.createElement("li");
    li.innerHTML = `<button type="button" class="pick"><span class="chip"></span><span></span></button>
      <button type="button">Edit</button> <button type="button">Delete</button>`;
    const [pickBtn, editBtn, delBtn] = li.querySelectorAll("button");
    pickBtn.querySelector(".chip").textContent = label;
    pickBtn.style.setProperty("--c", `var(--stroke-${s.type})`);
    pickBtn.lastChild.textContent = ` ${s.start_s.toFixed(2)}–${fmt(s.end_s)} (${fmt(s.end_s - s.start_s)})`;
    if (s.id === this.store.selectedId) pickBtn.setAttribute("aria-current", "true");
    editBtn.setAttribute("aria-label", `Edit ${label} at ${fmt(s.start_s)}`);
    delBtn.setAttribute("aria-label", `Delete ${label} at ${fmt(s.start_s)}`);
    pickBtn.onclick = () => this.pick(s);
    editBtn.onclick = () => { this.editor.edit(s); this.pick(s); };
    delBtn.onclick = () => this.remove(s, label, row);
    return li;
  }

  async remove(s, label, row) {
    if (!confirm(`Delete the ${label} stroke at ${fmt(s.start_s)}?`)) return;
    try {
      await this.store.api.delete(`/api/strokes/${s.id}`);
    } catch (e) {
      return this.editor.say(`Not deleted: ${e.message}`, true);
    }
    if (this.editor.editingId === s.id) this.editor.reset();
    if (this.store.selectedId === s.id) this.store.selectedId = null;
    this.editor.say("Stroke deleted.");
    await this.store.load();
    // the focused button is gone: focus the row that took its place, else the one above, else the list
    const picks = $("stroke-list").querySelectorAll(".pick");
    (picks[Math.min(row, picks.length - 1)] || $("stroke-list")).focus();
  }

  segment(s, pickable) {
    const d = this.player.duration() || 1, pct = (t) => `${(100 * t) / d}%`;
    const bar = document.createElement("div");
    bar.className = "seg";
    bar.textContent = typeInfo(s.type)[2];
    bar.title = `${typeInfo(s.type)[1]} ${fmt(s.start_s)}–${fmt(s.end_s)}`;
    bar.style.cssText = `left:${pct(s.start_s)};width:${pct(s.end_s - s.start_s)};--c:var(--stroke-${s.type})`;
    if (s.id === this.store.selectedId) bar.classList.add("selected");
    if (s.contact_s !== null) {
      const tick = document.createElement("span");
      tick.className = "tick";
      tick.style.left = `${(100 * (s.contact_s - s.start_s)) / (s.end_s - s.start_s)}%`;
      bar.append(tick);
    }
    if (pickable) bar.onclick = () => this.pick(s);
    return bar;
  }
}

// Live labelling (TLD-0030): the Live switch, the band that grows on the timeline while a stroke key is held, and the
// messages. The keys are in keyboard.js, the strokes made in live.js.
export class LiveView {
  constructor(live, editor, player) {
    this.live = live;
    const box = $("live-on"), band = $("live-band");
    box.onchange = () => {
      live.blur(); // a stroke held while the switch flips is dropped
      live.on = box.checked;
      $("hold-keys").hidden = !live.on;
      editor.say(live.on ? "Hold a stroke key while the video plays." : "");
      box.blur(); // a focused checkbox would take Space
    };
    const draw = () => {
      const h = live.held, d = player.duration() || 1;
      band.hidden = !h;
      if (!h) return;
      band.style.cssText = `left:${(100 * h.start_s) / d}%;width:${(100 * Math.max(live.now() - h.start_s, 0)) / d}%;--c:var(--stroke-${h.type})`;
      band.textContent = typeInfo(h.type)[2];
    };
    player.tickListeners.push(draw);
    live.onChange = (msg, err) => { draw(); if (msg) editor.say(msg, err); };
    const undo = $("undo-stroke");
    undo.onclick = () => live.undo();
    live.store.listeners.push(() => {
      const s = lastAdded(live.store);
      undo.disabled = !s;
      undo.title = s ? `${typeInfo(s.type)[1]} ${fmt(s.start_s)}–${fmt(s.end_s)}` : "No stroke added on this video yet";
    });
  }

  open() { this.live.open(); this.live.onChange(""); }
  toggle() { $("live-on").click(); }
}

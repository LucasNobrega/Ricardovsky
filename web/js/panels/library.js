// The Home page's library (TLD-0005): LibraryTable, one row per video with its pose state, and TypeTotals, the
// labelled strokes per type over every video's best set (TLD-0012).
import { $, dmy, say, TYPES } from "../common.js";

const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const cell = (tag, props) => Object.assign(document.createElement(tag), props);

export class LibraryTable {
  constructor(client, onChoose) {
    this.api = client;
    this.onChoose = onChoose;
    this.videos = [];
    this.ids = new Set(); // the videos ticked for Run all (TLD-0043); kept when the table is drawn again
  }

  chosen() { return this.videos.filter((v) => this.ids.has(v.id)); }

  render(videos) {
    this.videos = videos;
    say($("videos-msg"), videos.length ? "" : "No videos yet. Upload one, or drop a video into data/ and reload.");
    $("videos").hidden = !videos.length;
    $("videos").tBodies[0].replaceChildren(...videos.map((v) => this.row(v)));
    const total = videos.reduce((n, v) => n + v.stroke_count, 0);
    $("totals").textContent = `${plural(videos.length, "video")} · ${plural(total, "labelled stroke")}`;
  }

  row(v) {
    const tr = document.createElement("tr");
    const cells = [[v.player], [dmy(v.played_on)], [v.tournament], [mmss(v.duration_s), "num"], [String(v.stroke_count), "num"]];
    const name = cell("th", { scope: "row" }), label = cell("label", { className: "inline" });
    const box = cell("input", { type: "checkbox", checked: this.ids.has(v.id), disabled: !v.exists });
    box.onchange = () => { this.ids[box.checked ? "add" : "delete"](v.id); this.onChoose(); };
    label.append(box, v.filename);
    name.append(label);
    tr.append(name,
      ...cells.map(([text, cls]) => cell("td", { textContent: text || "—", className: cls || "" })));
    const status = document.createElement("td"), action = document.createElement("td");
    if (v.exists) {
      status.textContent = v.stroke_count ? "Labelled" : "Not labelled";
      const a = cell("a", { href: `/label?video=${v.id}`, textContent: "Label", className: "action" });
      a.setAttribute("aria-label", `Label ${v.filename}`);
      action.append(a);
    } else {
      status.innerHTML = '<span class="badge">Missing</span>'; // not linked: there is nothing to play
    }
    tr.append(this.pose(v), status, action);
    return tr;
  }

  pose(v) { // the latest pose job's state
    const td = cell("td", { textContent: "…" });
    // ponytail: one request per video; fold the latest pose job into GET /api/videos if the library grows past a few dozen
    this.api.get(`/api/videos/${v.id}/jobs`).then((r) => {
      const j = r.jobs.pose;
      td.textContent = !j ? (v.has_pose ? "✓" : "—") : j.status === "running" ? `${Math.round(100 * j.progress)} %` : j.status === "cancelling" ? "cancelling…" : j.status;
      if (j?.status === "done" || (!j && v.has_pose)) td.innerHTML = '✓<span class="sr-only"> done</span>';
      td.classList.toggle("error", j?.status === "failed");
    }).catch(() => (td.textContent = "?"));
    return td;
  }
}

export class TypeTotals {
  constructor(client) { this.api = client; }

  async render(videos) {
    let strokes;
    try { // ponytail: one request per labelled video (its best stroke set, TLD-0012); add a totals endpoint if the library grows past a few dozen
      strokes = (await Promise.all(videos.filter((v) => v.stroke_count).map((v) => this.api.get(`/api/stroke-sets/${v.best_set_id}/strokes`)))).flat();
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
}

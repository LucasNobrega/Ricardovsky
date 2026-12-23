// Read one snapshot on demand. Filters and comparisons never issue jobs or API requests.
import { $, api, say, TYPES } from "./common.js";
import { showRuns, table } from "./panels/experiment-results.js";
import { showFailures } from "./panels/stroke-failures.js";

let snapshot, page = 0;
const pageSize = 10;
const cameras = { behind: "High baseline", court: "Court level", side: "Side view", missing: "Unspecified" };
const splitNames = { train: "Training", validation: "Validation", test: "Final test" };
const fmt = n => n.toLocaleString();
const sum = (rows, field) => rows.reduce((total, v) => total + v[field], 0);
const pct = (n, d) => d ? `${+(100 * n / d).toFixed(1)}%` : "—";
function duration(s) {
  const seconds = Math.round(s);
  return [Math.floor(seconds / 3600) + "h", Math.floor(seconds / 60) % 60 + "m", seconds % 60 + "s"]
    .filter(part => !part.startsWith("0")).join(" ") || "0s";
}

function el(tag, text = "", className = "") {
  return Object.assign(document.createElement(tag), { textContent: text, className });
}

function stat(title, value, sub) {
  const item = el("div");
  item.append(el("span", title, "muted"), el("strong", value), el("small", sub));
  return item;
}

function bar(label, n, total, color) {
  const row = el("div", "", "bar"), track = el("div", "", "track"), fill = el("div");
  fill.style.width = total ? `${100 * n / total}%` : "0";
  fill.style.setProperty("--c", color);
  track.append(fill);
  row.append(el("span", label), track, el("b", fmt(n)), el("small", pct(n, total)));
  return row;
}

function key(text, color) {
  const item = el("div", text, "swatch");
  item.style.setProperty("--c", color);
  return item;
}

function breakdown(rows) {
  const total = sum(rows, "total"), timed = sum(rows, "timed");
  const players = new Set(rows.map(v => v.player_id).filter(id => id != null));
  const labelled = rows.filter(v => v.total).length;
  $("totals").replaceChildren(
    stat("Recordings", fmt(rows.length), `${duration(sum(rows, "duration_s"))} of footage`),
    stat("Manual strokes", fmt(total), `${fmt(sum(rows, "racket_frames"))} racket frames done`),
    stat("Videos labelled", pct(labelled, rows.length), `${labelled} of ${rows.length} with strokes`),
    stat("Named players", fmt(players.size), `${rows.filter(v => !v.player_id).length} videos without a player`),
  );
  const groups = TYPES.map(([id, title]) => ({ id, title, n: rows.reduce((n, v) => n + (v.counts[id] ?? 0), 0) }))
    .sort((a, b) => b.n - a.n);
  $("classes").replaceChildren(...groups.map(g => bar(g.title, g.n, total, `var(--stroke-${g.id})`)));
  say($("balance"), total ? `${groups[0].title} accounts for ${pct(groups[0].n, total)} of labels. ${groups.filter(g => !g.n && g.id !== "unknown").length} named classes have no examples.` : "No manual strokes in this selection.");
  $("ring").style.background = total ? `conic-gradient(var(--teal) ${pct(timed, total)}, var(--accent) 0)` : "";
  say($("timed-pct"), pct(timed, total));
  $("mix").replaceChildren(key("Timed", "var(--teal)"), el("strong", fmt(timed)),
    key("Live interval", "var(--accent)"), el("strong", fmt(total - timed)));
  $("views").replaceChildren(...Object.entries(cameras).map(([id, name]) =>
    bar(name, rows.filter(v => (v.camera || "missing") === id).length, rows.length, "var(--accent)")));
  const rates = [...new Set(rows.map(v => +v.fps.toFixed(2)))].sort((a, b) => a - b);
  say($("diversity"), rows.length ? `${rows.filter(v => v.slowdown > 1).length} slow-motion recordings · ${rows.filter(v => !v.slowdown).length} unknown speed. Frame rates · ${rates.join(", ")} FPS. Player hand by recording · ${rows.filter(v => v.hand === "left").length} left, ${rows.filter(v => v.hand === "right").length} right, ${rows.filter(v => !v.hand).length} unspecified.` : "No videos match the filters.");
}

function link(v) {
  const a = el("a", v.filename);
  a.href = `/label?video=${v.id}`;
  return a;
}

function priorities(rows) {
  const items = [];
  const propose = (description, video) => {
    const li = el("li", description);
    if (video) li.append(" ", link(video));
    items.push(li);
  };
  say($("pool-note"), snapshot.partitions ? "Based on training footage only." : "Based on the selected recordings.");
  const pool = rows.filter(v => !v.split || v.split === "train");
  if (!pool.length) {
    propose(rows.length ? "Keep validation labels independent. Switch to Training to plan new annotations." : "Clear the filters to see recordings.");
  } else {
    const missing = pool.find(v => !v.player_id || !v.camera || !v.hand);
    if (missing) propose("Add the missing " + (!missing.player_id ? "player" : !missing.camera ? "camera view" : "playing hand") + " for", missing);
    const unknown = pool.filter(v => v.counts.unknown).sort((a, b) => b.counts.unknown - a.counts.unknown)[0];
    if (unknown) propose(`Check ${unknown.counts.unknown} unknown stroke labels in`, unknown);
    const fresh = pool.find(v => !v.total && v.reviewed == null);
    if (fresh) propose("Label the first rally in", fresh);
    const least = TYPES.slice(0, 5).map(([type, title]) => ({ id: type, title, n: pool.reduce((n, v) => n + (v.counts[type] || 0), 0) }))
      .sort((a, b) => a.n - b.n)[0];
    const name = { forehand_slice: "forehand slice", backhand_slice: "backhand slice" }[least.id] || least.title.toLowerCase();
    const scope = snapshot.partitions ? "training selection" : "selection";
    if (sum(pool, "total")) propose(`Collect more ${name} examples. The ${scope} has ${least.n} ${name} ${least.n === 1 ? "label" : "labels"}, the lowest count among the five named model classes.`);
    if (!items.length) propose("Collect a new training session and mark its reviewed intervals.");
  }
  $("priorities").replaceChildren(...items.slice(0, 3));
}

function checks(v) {
  return [!v.player_id && "Player", !v.camera && "Camera", !v.hand && "Hand",
    v.counts.unknown && "Unknown type", v.reviewed === 0 && "No review range"].filter(Boolean).join(" · ") || "—";
}

function recordings(rows) {
  const include = {
    all: () => true, unlabelled: v => !v.total, unknown: v => v.counts.unknown,
    metadata: v => !v.player_id || !v.hand || !v.camera, intervals: v => v.total && !v.timed,
  };
  const matches = rows.filter(include[$("issue").value]);
  const start = page * pageSize, chunk = matches.slice(start, start + pageSize);
  $("recordings").replaceChildren(...chunk.map(v => {
    const row = el("tr"), name = el("th");
    name.scope = "row";
    name.append(link(v));
    row.append(name);
    const cells = [["Camera", cameras[v.camera || "missing"]], ["FPS", +v.fps.toFixed(2)], ["Labels", fmt(v.total)],
      ["Timed", fmt(v.timed)], ["Reviewed", v.reviewed == null ? "—" : duration(v.reviewed)], ["Check", checks(v)]];
    for (const [label, value] of cells) {
      const cell = el("td", value);
      cell.dataset.field = label;
      row.append(cell);
    }
    return row;
  }));
  say($("page-info"), matches.length ? `${start + 1}–${start + chunk.length} of ${matches.length} recordings` : "No matching recordings");
  $("prev").disabled = !page;
  $("next").disabled = start + chunk.length >= matches.length;
}

function partitions() {
  const parts = snapshot.partitions;
  $("split-control").hidden = !parts;
  $("split-bars").replaceChildren();
  if (!parts) return say($("split-note"), "No frozen split. These library counts are exploratory. Use make split-dataset ARGS=--init to prepare the recording inventory.");
  const total = Object.values(parts).reduce((n, p) => n + p.videos, 0);
  const count = (n, noun) => n + " " + noun + (n === 1 ? "" : "s");
  const segments = el("div", "", "segments"), keys = el("div", "", "keys");
  Object.entries(parts).forEach(([id, p], i) => {
    const color = ["var(--accent)", "var(--teal)", "var(--stroke-serve)"][i];
    const segment = el("div");
    segment.style.width = `${100 * p.videos / total}%`;
    segment.style.background = color;
    segments.append(segment);
    keys.append(key(`${splitNames[id]} · ${count(p.videos, "video")} · ${count(p.players, "participant")} · ${duration(p.reviewed)} reviewed`, color));
  });
  $("split-bars").append(segments, keys);
  say($("split-note"), `Full frozen split · ${total} of ${snapshot.library} recordings. Includes all declared participants. Final test labels are reserved.`);
}

function renderData() {
  const split = $("partition").value, camera = $("camera").value;
  const rows = snapshot.videos.filter(v => (!split || v.split === split) && (!camera || (v.camera || "missing") === camera)
    && ["viewpoint", "recording"].every(k => !$(k).value || $(k).value === (v[k] || "missing")));
  corrections(rows);
  $("no-data").hidden = !!snapshot.library;
  $("metrics").hidden = !snapshot.library;
  say($("scope"), (snapshot.partitions ? "Frozen split · Final test excluded." : "Exploratory · Full library.") +
    " Counts use one manual set per video, including labels outside reviewed intervals.");
  breakdown(rows);
  priorities(rows);
  recordings(rows);
}

function navigate() {
  const runs = location.hash === "#experiments";
  $("filters").hidden = $("data-view").hidden = runs;
  $("run-view").hidden = !runs;
  $("show-runs").removeAttribute("aria-current");
  $("show-data").removeAttribute("aria-current");
  $(runs ? "show-runs" : "show-data").setAttribute("aria-current", "page");
}

async function refresh() {
  $("refresh").disabled = true;
  try {
    snapshot = await api.get("/api/analytics", { cache: "no-store" });
    if (snapshot.state === "draft") throw new Error("The split is still a draft. Review the recording inventory and freeze it before exploring labels.");
    if (snapshot.state === "invalid") throw new Error("The frozen split could not be verified. Check the split file and recording metadata before refreshing.");
    if (!snapshot.partitions) $("partition").value = "";
    page = 0;
    partitions();
    diagnostics();
    failures(snapshot.diagnostics?.failures || {});
    renderData();
    showRuns(snapshot);
    showFailures(snapshot.stroke_failures);
    navigate();
    $("dashboard").hidden = false;
    say($("updated"), `Updated ${new Date().toLocaleTimeString()}`);
    say($("notice"), "");
  } catch (error) {
    $("dashboard").hidden = true;
    say($("notice"), error.message, true);
  } finally {
    $("refresh").disabled = false;
  }
}

for (const id of ["partition", "camera", "viewpoint", "recording", "issue"]) $(id).onchange = () => { page = 0; renderData(); };
$("prev").onclick = () => { page--; renderData(); };
$("next").onclick = () => { page++; renderData(); };
$("refresh").onclick = refresh;
window.addEventListener("hashchange", navigate);
refresh();

function diagnostics() {
  const { groups, coverage, racket } = snapshot.diagnostics || {};
  const alerts = $("split-alerts");
  alerts.replaceChildren();
  const warn = text => alerts.append(el("li", text));
  $("coverage-table").hidden = !coverage;
  if (coverage) {
    const rows = Object.entries(coverage).map(([role, c]) => {
      const p = snapshot.partitions[role];
      if (!p.reviewed) warn(splitNames[role] + " has no reviewed footage.");
      if (role === "validation" && groups[role] < 2) warn("Validation covers only one independent group. Add a different player and session to the next split.");
      if (role === "validation" && c.reviewed_videos === 1) warn("Only one validation recording has reviewed intervals.");
      return [splitNames[role], groups[role], c.reviewed_videos + " / " + p.videos, pct(p.reviewed, c.duration), c.manual];
    });
    table("coverage-table", ["Split", "Independent groups", "Videos reviewed", "Time reviewed", "Manual strokes¹"], rows);
    say($("split-note"), $("split-note").textContent + " ¹ Includes strokes outside reviewed ranges.");
  } else if (!snapshot.partitions) {
    const reviewed = snapshot.videos.filter(v => v.reviewed > 0);
    warn(reviewed.length ? `${reviewed.length} recordings have staged review intervals. Freeze a split before using them for scoring.` :
      "Review coverage is unknown. Mark intervals on the stroke page before freezing the split.");
  }
  $("racket-split").hidden = racket?.state !== "ready";
  if (racket?.state !== "ready") {
    return say($("export-note"), ({ stale: "The export uses a different split. Export again before comparing.",
      invalid: "Could not read the racket manifest." })[racket?.state] || "No local racket export available.");
  }
  const { train, val } = racket.counts;
  table("racket-split", ["Split", "Videos", "Frames", "Rackets", "Development share"],
    [train, val].map((r, i) => [i ? "Validation" : "Training", r.videos, r.frames, r.objects, pct(r.objects, train.objects + val.objects)]));
  if (val.videos < 2) warn(`Racket validation spans ${val.videos} recording${val.videos === 1 ? "" : "s"}. Collect independent views before generalizing.`);
  else if (racket.largest > val.objects / 2) warn(`One video contributes ${pct(racket.largest, val.objects)} of validation rackets. Check results on independent recordings.`);
  if (val.objects < racket.minimum) warn(`Only ${val.objects} of ${racket.minimum} validation rackets. RacketVision decides promotion below this threshold.`);
  say($("export-note"), `${racket.test_videos} test recordings reserved. Shares exclude test annotations. Export counts may lag current labels.`);
}

function corrections(rows) {
  const counts = new Map();
  const label = id => TYPES.find(([type]) => type === id)?.[1] || "—";
  for (const row of rows.flatMap(v => v.feedback || [])) {
    const action = row.action === "add" ? "Added" : row.action === "remove" ? "Removed" :
      row.original === row.revised ? "Timing" : "Retyped";
    const key = [action, label(row.original), label(row.revised)].join("|");
    counts.set(key, (counts.get(key) || 0) + row.n);
  }
  const items = [...counts].sort((a, b) => b[1] - a[1]);
  $("feedback").hidden = !items.length;
  table("feedback", ["Change", "Before", "After", "Edits"], items.map(([key, n]) => [...key.split("|"), n]));
  const scope = snapshot.partitions ? "Training only" : "Exploratory";
  say($("feedback-note"), scope + " · " + (items.length ?
    "All edit actions on selected manual copies, including repeat edits and footage outside review ranges. Training uses final labels." :
    "No corrections recorded here. Copy an automatic stroke set, correct it and mark the manual copy as best."));
}

function failures(results) {
  const select = $("failure-set"), previous = select.value;
  const available = Object.keys(results);
  select.replaceChildren(...available.map(k => new Option(k === "own" ? "Local" : "RacketVision", k)));
  select.parentElement.hidden = !available.length;
  $("failures").hidden = !available.length;
  if (!available.length) return say($("failure-note"), "No matching breakdown saved. Future detector validation runs will record size, visibility and confidence.");
  select.value = available.includes(previous) ? previous : results.own ? "own" : available[0];
  const groups = { small: "Box recall · <64 px", medium: "Box recall · 64–127 px", large: "Box recall · ≥128 px",
    visible: "PCK · visible", hidden: "PCK · hidden", low: "Precision · 0.25–<0.5", mid: "Precision · 0.5–<0.8", high: "Precision · ≥0.8" };
  const score = pair => pair?.[1] ? pct(...pair) : "—";
  select.onchange = () => {
    const { candidate, baseline } = results[select.value];
    table("failures", ["Metric", "Candidate errors", "Total", "Candidate", "Baseline"],
      Object.entries(groups).map(([k, label]) => {
        const pair = candidate?.[k];
        return [label, pair && pair[1] - pair[0], pair?.[1], score(pair), score(baseline?.[k])];
      }));
    say($("failure-note"), "Latest validation comparison across all views. Boxes match once at IoU ≥0.5. Size uses the longer side in exported pixels. PCK@0.1 includes misses. Precision groups predictions by box confidence.");
  };
  select.onchange();
}

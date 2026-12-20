// TLD-0038. Frame classification and event matching have different denominators.
import { $, say, typeInfo } from "../common.js";

const metric = n => n == null ? "—" : n.toFixed(3);
const title = name => name === "none" ? "No stroke" : typeInfo(name)[1];
const option = (label, value) => new Option(label, value);
const runLabel = r => r.id + (r.active ? " · active" : "") + " · " + r.scope;

function table(id, headers, rows) {
  const target = $(id);
  target.replaceChildren();
  const head = target.createTHead().insertRow();
  for (const text of headers) head.append(Object.assign(document.createElement("th"), { textContent: text, scope: "col" }));
  const body = target.createTBody();
  for (const [name, ...values] of rows) {
    const row = body.insertRow();
    row.append(Object.assign(document.createElement("th"), { textContent: name, scope: "row" }));
    for (const value of values) row.insertCell().textContent = value ?? "—";
  }
  return body;
}

function matrix(run, classes) {
  const grid = run.events[$("method").value]?.matrix;
  $("matrix").replaceChildren();
  if (!grid) return say($("matrix-note"), "This run has no saved confusion matrix. New holdout runs save one for each method.");
  const totals = grid.map(row => row.reduce((n, x) => n + x, 0));
  const count = totals.reduce((n, x) => n + x, 0);
  if (!count) return say($("matrix-note"), "No matched timed contacts. Live intervals are excluded from this matrix.");
  say($("matrix-note"), `${count} contacts matched within ±150 ms. Rows are manual labels, columns are predictions. Shading shows each row’s share.`);
  const labels = classes.map(title);
  const body = table("matrix", ["Actual ↓ / Predicted →", ...labels], grid.map((row, i) => [labels[i], ...row]));
  grid.forEach((row, i) => row.forEach((value, j) => {
    const cell = body.rows[i].cells[j + 1];
    const color = i === j ? "44 186 150" : "228 131 73";
    cell.style.backgroundColor = `rgb(${color} / ${value ? 0.12 + 0.34 * value / totals[i] : 0.035})`;
    cell.title = `${labels[i]} → ${labels[j]} · ${value} of ${totals[i]}`;
  }));
}

function delta(a, b) {
  if (a == null || b == null) return "—";
  return (a > b ? "+" : "") + metric(a - b);
}

function compare(run, baseline, classes) {
  const valid = !!baseline && !!run.comparison && run.comparison === baseline.comparison;
  const settings = r => `${r.steps} steps · seed ${r.seed} · speed ×${r.speed} · ${r.cues ? "with" : "without"} cues`;
  say($("settings"), "Selected · " + settings(run) + (baseline ? " / Reference · " + settings(baseline) : ""));
  say($("comparison-note"), baseline && !valid ? "Different or missing holdout inputs, splits or protocols. Differences are hidden." : "");
  const headers = ["Frame metric", "Selected"];
  if (baseline) headers.push("Reference");
  if (valid) headers.push("Difference");
  const row = (label, getter, diff = true) => {
    const a = getter(run), b = baseline && getter(baseline);
    return [label, metric(a), ...(baseline ? [metric(b)] : []), ...(valid ? [diff ? delta(a, b) : "—"] : [])];
  };
  table("frame-scores", headers, [
    row("Training accuracy", r => r.train, false),
    row("Holdout accuracy", r => r.accuracy),
    ...["none", ...classes].map(name => row(title(name) + " F1", r => r.f1[name])),
  ]);
  const rows = [];
  for (const [r, label] of [[run, "Selected"], [baseline, "Reference"]]) {
    if (!r) continue;
    for (const [name, m] of Object.entries(r.events)) {
      if (m.labels == null) continue;
      rows.push([`${label} · ${name}`, m.labels, m.predictions, m.matches, ...[m.precision, m.recall, m.f1, m.joint_f1].map(metric)]);
    }
  }
  $("event-scores").hidden = !rows.length;
  table("event-scores", ["Run · method", "Labels", "Predictions", "Matches", "Precision", "Recall", "F1", "Joint F1"], rows);
  say($("no-events"), rows.length ? "" : "No event scores saved for this selection.");
  const method = $("method").value;
  const names = Object.keys(run.events);
  $("method").replaceChildren(...names.map(name => option(name, name)));
  $("method").disabled = !names.length;
  if (names.includes(method)) $("method").value = method;
  $("method").onchange = () => matrix(run, classes);
  matrix(run, classes);
}

export function showRuns({ runs, classes, limit }) {
  const complete = runs.filter(r => r.status === "completed");
  say($("run-note"), `${complete.length} completed · ${runs.length} matching runs among the latest ${limit} stroke experiments. Exploratory holdouts use legacy video or camera splits.`);
  table("history", ["Run ID", "Status", "Scope", "Seed", "Steps", "Holdout frames", "Accuracy"],
    runs.map(r => [r.id + (r.active ? " · active" : ""), r.status, r.scope, r.seed, r.steps, r.frames, metric(r.accuracy)]));
  $("no-runs").hidden = !!complete.length;
  $("comparison").hidden = !complete.length;
  if (!complete.length) return;
  const run = $("run"), baseline = $("baseline");
  const selected = run.value || complete.find(r => r.active)?.id || complete[0].id;
  run.replaceChildren(...complete.map(r => option(runLabel(r), r.id)));
  if (complete.some(r => r.id === selected)) run.value = selected;
  const render = () => compare(complete.find(r => r.id === run.value), complete.find(r => r.id === baseline.value), classes);
  run.onchange = () => {
    const old = baseline.value;
    const others = complete.filter(r => r.id !== run.value);
    baseline.replaceChildren(option("No reference", ""), ...others.map(r => option(runLabel(r), r.id)));
    if (others.some(r => r.id === old)) baseline.value = old;
    baseline.disabled = !others.length;
    render();
  };
  baseline.onchange = render;
  run.onchange();
}

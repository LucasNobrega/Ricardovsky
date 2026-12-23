// TLD-0047. The held-out check against the labels, grouped by the server: every table adds up to the same totals.
import { $, say, typeInfo } from "../common.js";
import { table } from "./experiment-results.js";

const NAMES = {
  camera: { behind: "High baseline", court: "Court level", side: "Side view" },
  viewpoint: { front: "Facing camera", rear: "Back to camera", side: "Side on", mixed: "Mixed" },
};
const pct = n => n == null ? "—" : `${Math.round(100 * n)}%`;
const type = t => typeInfo(t)[1];
const list = items => items.filter(Boolean).join(" · ") || "—";

function name(by, { name: parts, small }) {
  const kinds = by.split("_"); // camera_type: a camera, then a type
  return parts.map((p, i) => p == null ? "Unspecified" : kinds[i] === "type" ? type(p) : NAMES[kinds[i]]?.[p] ?? p).join(" · ")
    + (small ? " (too few)" : "");
}

export function showFailures(check) {
  $("failed").hidden = $("failed-by").parentElement.hidden = !check?.total;
  if (!check?.total) return say($("failed-note"), "No held-out check yet. make check-strokes reads each labelled video with a model that never saw it.");
  const { total, groups, enough, unchecked } = check;
  const found = total.right + total.type;
  const share = (n, d) => pct(d ? n / d : null);
  say($("failed-note"), `Held-out check of ${check.checked.slice(0, 10)} · ${total.videos} videos, ${total.labels} labelled strokes. ` +
    `Found: ${share(found, total.labels)}, and ${share(found, total.detections)} of the detections are strokes. ` +
    `With the right type: precision ${pct(total.precision)}, recall ${pct(total.recall)}, F1 ${total.f1.toFixed(3)}, as in each row. ` +
    `Lowest F1 first. Too few: under ${enough} labelled strokes or a single video. ` +
    "Missed: merged is one detection over several strokes, no player is a pose file without the player there. False alarms: split is a second " +
    "detection of a stroke already found, and some others are strokes nobody labelled." +
    (unchecked.length ? ` Labelled but not checked: ${unchecked.join(", ")}.` : ""));
  $("failed-by").onchange = () => {
    const by = $("failed-by").value;
    table("failed", ["Group", "Videos", "Strokes", "Right", "Wrong type", "Badly timed", "Missed", "False alarms", "Precision", "Recall", "F1", "Causes", "Labelled → detected"],
      groups[by].map(g => [name(by, g), g.videos, g.labels, g.right, g.type, g.timing, g.missed, g.extra, pct(g.precision), pct(g.recall), g.f1.toFixed(3),
        list([g.merged && `${g.merged} merged`, g.no_player && `${g.no_player} no player`, g.split && `${g.split} split`]),
        list(g.confused.map(([a, b, n]) => `${type(a)} → ${type(b)} ${n}`))]));
  };
  $("failed-by").onchange();
}

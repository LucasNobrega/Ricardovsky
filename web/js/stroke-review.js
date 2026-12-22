// Sort a filtered copy so the timeline keeps its original order.
export function reviewList(strokes, requestedType, chronological = false) {
  const counts = new Map();
  for (const { type } of strokes) counts.set(type, (counts.get(type) || 0) + 1);
  // Deleting or reclassifying the last match restores the full list.
  const selected = counts.has(requestedType) ? requestedType : "";
  const rows = strokes.filter(s => !selected || s.type === selected);
  rows.sort(chronological ? (a, b) => a.start_s - b.start_s || a.id - b.id : (a, b) => b.id - a.id);
  return { counts, selected, rows };
}

// A timeline selection can be outside the filter. Next then starts at the first visible row.
export function reviewPosition(rows, selectedId) {
  const index = rows.findIndex(s => s.id === selectedId);
  return {
    previous: rows[index - 1],
    next: rows[index + 1],
    position: index + 1,
    total: rows.length,
  };
}

// --- The review queue (TLD-0039): cards {kind, video_id, filename, detected, label} ---
export const KINDS = ["extra", "timing", "type", "missed"]; // the likeliest missing labels first

// What Enter saves before any correction: the detector's side of the disagreement, or the label itself.
export function proposal({ kind, detected, label }) {
  const pick = ({ type, start_s, contact_s, end_s }) => ({ type, start_s, contact_s, end_s });
  if (kind === "extra") return pick(detected);
  if (kind === "missed") return pick(label);
  if (kind === "type") return { ...pick(label), type: detected.type };
  return { ...pick(detected), type: label.type };
}

// What X saves: no label for a card about one stroke, the label as it is for a card about two versions of it.
export const rejection = ({ kind, label }) => (kind === "type" || kind === "timing" ? label : null);

export function invalid({ start_s, contact_s, end_s }) { // mirrors the CHECK constraints of the strokes table
  if (!(start_s < end_s)) return "The end must be after the start.";
  if (contact_s !== null && (contact_s < start_s || contact_s > end_s)) return "The contact must be between the start and the end.";
  return "";
}

export function queue(cards, { kind = "", video = "", order = "score" } = {}) {
  const score = (c) => c.detected?.score ?? 0, start = (c) => (c.label ?? c.detected).start_s;
  return cards.filter((c) => (!kind || c.kind === kind) && (!video || String(c.video_id) === video)).sort((a, b) =>
    KINDS.indexOf(a.kind) - KINDS.indexOf(b.kind) || (order === "score" && score(b) - score(a)) ||
    a.filename.localeCompare(b.filename) || start(a) - start(b));
}

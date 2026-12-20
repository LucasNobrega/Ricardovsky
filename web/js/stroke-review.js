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

// Keep the timeline in start order. The replay list shows the newest additions first.
export function reviewList(strokes, requestedType) {
  const counts = new Map();
  for (const { type } of strokes) counts.set(type, (counts.get(type) || 0) + 1);
  // Deleting or reclassifying the last match restores the full list.
  const selected = counts.has(requestedType) ? requestedType : "";
  const rows = strokes.filter(s => !selected || s.type === selected).sort((a, b) => b.id - a.id);
  return { counts, selected, rows };
}

// The people in a pose file (TLD-0041), without the page: who a click is on, and where the player was lost.
// people: a frame's detections, [{box: [centre x, centre y, width, height]}] in source pixels.

// The person under a point, as an index, or -1. The worker's rule (HeightStitcher.under): the nearest box within half
// its width, and the smallest when boxes overlap
export function under(people, x, y) {
  let best = -1, miss = Infinity, area = Infinity;
  people.forEach(({ box: [cx, cy, w, h] }, i) => {
    const d = Math.hypot(Math.max(Math.abs(x - cx) - w / 2, 0), Math.max(Math.abs(y - cy) - h / 2, 0));
    if (d <= w / 2 && (d < miss || (d === miss && w * h < area))) [best, miss, area] = [i, d, w * h];
  });
  return best;
}

// A point the worker reads as person i: the centre, else a part of the box no smaller box covers; null: all covered
export function pointOn(people, i) {
  const [cx, cy, w, h] = people[i].box, at = [0, -0.25, 0.25, -0.45, 0.45];
  for (const dy of at) for (const dx of at) {
    if (under(people, cx + dx * w, cy + dy * h) === i) return [cx + dx * w, cy + dy * h];
  }
  return null;
}

// The stretches of min frames or more without the player: [[first, last], ...]. smooth: the track, a frame's joints or null
export function gaps(smooth, min) {
  const out = [];
  for (let f = 0, from = 0; f <= smooth.length; f++) {
    if (f < smooth.length && !smooth[f]?.some(Boolean)) continue;
    if (f - from >= min) out.push([from, f - 1]);
    from = f + 1;
  }
  return out;
}

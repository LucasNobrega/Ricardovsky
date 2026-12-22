// Source-pixel geometry. The two sides can be asymmetric and tilted by perspective.
const clamp = (v, max) => Math.min(max, Math.max(0, v));
const round = v => Math.round(v * 10) / 10;

export function geometry([tip, base, butt, left, right]) {
  if (!tip || !butt) return null;
  const dx = butt[0] - tip[0], dy = butt[1] - tip[1];
  const length = Math.hypot(dx, dy);
  if (length < 2) return null;
  const angle = Math.atan2(dy, dx);
  const center = [tip[0] + dx / 2, tip[1] + dy / 2];
  const along = p => ((p[0] - tip[0]) * dx + (p[1] - tip[1]) * dy) / length ** 2;
  const across = p => ((p[1] - tip[1]) * dx - (p[0] - tip[0]) * dy) / length ** 2;
  const headRatio = base && clamp(along(base), 1);
  const width = left && right ? Math.hypot(right[0] - left[0], right[1] - left[1]) : null;
  const sides = [left, right].map(p => p && [along(p), across(p)]);
  return { center, angle, length, headRatio, width, sides };
}

// The editor and playback overlay use the same straight shaft and head outline.
// Project only the displayed base, leaving the detector output untouched.
function headEllipse(shape) {
  if (!shape || shape.headRatio == null || shape.width == null) return null;
  const { center, angle, length, headRatio, sides: [left, right] } = shape;
  const onAxis = t => [center[0] + (t - .5) * length * Math.cos(angle),
    center[1] + (t - .5) * length * Math.sin(angle)];
  // Work in the shaft's local coordinates. The two half-chords u=(h,0)
  // and v=(x,y) need not be perpendicular after camera projection.
  const h = headRatio / 2;
  const x = (right[0] - left[0]) / 2, y = (right[1] - left[1]) / 2;
  if (h <= 0 || Math.abs(y) < 1e-6) return null;

  // In the oblique u,v basis the four points are (±1,0), (p,q±1).
  // An ellipse centred at (0,q) passes through all four. When the chords
  // barely intersect, fall back to a centred fit to avoid unbounded radii.
  const q = (left[1] + right[1]) / (2 * y);
  const p = ((left[0] + right[0]) / 2 - h - q*x) / h;
  const stable = Math.max(Math.abs(p), Math.abs(q)) < .9;
  const offset = stable ? q : 0;
  const ratio = stable ? (1 - p*p) / (1 - q*q) : 1;
  const scale = 1 + ratio * offset**2;
  const [cx, cy] = onAxis(h + offset*x);

  // Diagonalize the transformed ellipse for Canvas, keeping stroke width uniform.
  const xx = h*h + x*x/ratio, xy = x*y/ratio, yy = y*y/ratio;
  const major = (xx + yy + Math.hypot(xx - yy, 2*xy)) / 2;
  const minor = (h*y)**2 / (ratio * major);
  const tilt = Math.atan2(2*xy, xx - yy) / 2;
  return {
    x: cx - offset*y*length*Math.sin(angle), y: cy + offset*y*length*Math.cos(angle),
    a: length * Math.sqrt(scale * major), b: length * Math.sqrt(scale * minor),
    angle: angle + tilt, base: onAxis(headRatio),
  };
}

export function traceHead(g, shape) {
  const head = headEllipse(shape);
  if (!head) return null;
  g.ellipse(head.x, head.y, head.a, head.b, head.angle, 0, 2 * Math.PI);
  return head.base;
}

// Move a complete or partial label onto an edited axis. The fixed end stays put.
export function editPoint(points, index, point, frame) {
  const next = points.slice();
  next[index] = point;
  const axis = geometry(next);
  if (!axis) return next[0] && next[2] ? points : next;
  const old = geometry(points);
  const shape = (index === 0 || index === 2) && old ? old : axis;
  const { center, length, angle } = axis;
  const dx = length * Math.cos(angle), dy = length * Math.sin(angle);
  function project(t, offset, visibility) {
    const x = center[0] + (t - .5) * dx - offset * dy;
    const y = center[1] + (t - .5) * dy + offset * dx;
    return [clamp(x, frame.width), clamp(y, frame.height), visibility];
  }
  if (next[1]) next[1] = project(shape.headRatio, 0, next[1][2]);
  if (shape !== axis) {
    shape.sides.forEach((side, i) => {
      if (side) next[i + 3] = project(...side, next[i + 3][2]);
    });
  }
  return next.map(p => p && [round(p[0]), round(p[1]), p[2]]);
}

export function fitBox(points, frame) {
  const visible = points.filter(Boolean);
  const xs = visible.map(p => p[0]), ys = visible.map(p => p[1]);
  const shape = geometry(points), head = headEllipse(shape);
  // At oblique angles the rim extends beyond the four marked points.
  if (head) {
    const {x, y, a, b, angle} = head;
    const c = Math.cos(angle), s = Math.sin(angle);
    const rx = Math.hypot(a*c, b*s), ry = Math.hypot(a*s, b*c);
    xs.push(x - rx, x + rx);
    ys.push(y - ry, y + ry);
  }
  const pad = Math.max(2, (shape?.length ?? 0) * .04);
  return [Math.max(0, Math.min(...xs) - pad), Math.max(0, Math.min(...ys) - pad),
    Math.min(frame.width, Math.max(...xs) + pad), Math.min(frame.height, Math.max(...ys) + pad)].map(round);
}

// Keep manually sized boxes, expanding them only when a point moves outside.
export function updateRacket(original, points, frame) {
  const box = fitBox(points, frame);
  const auto = original.points.some(Boolean) && fitBox(original.points, frame).every((v, i) => Math.abs(v - original.box[i]) < .2);
  if (!auto) {
    for (const p of points) {
      if (p && (p[0] < original.box[0] || p[1] < original.box[1] || p[0] > original.box[2] || p[1] > original.box[3])) {
        return {points, box: original.box.map((v, i) => i < 2 ? Math.min(v, box[i]) : Math.max(v, box[i]))};
      }
    }
    return {points, box: original.box};
  }
  return {points, box};
}

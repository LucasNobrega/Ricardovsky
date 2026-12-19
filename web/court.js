// Court layer (TLD-0014): the court of the camera shot on screen, and the owner's corrections. Edit court makes the
// court canvas take the pointer: drag a point and release, the server re-fits a whole court through it.
import { $, api, say } from "./common.js";
import { current, shownFrame, video } from "./label.js";

let model = null, shots = []; // GET /api/videos/{id}/court: point names, lines, the video's shots in frame order
let editing = false, drag = null, shownShot; // drag: {shot, i, kp} while a point is held
const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const shotAt = (f) => shots.find((s) => s.start_frame <= f && f < s.end_frame) || null;

export async function loadCourt() {
  const v = current;
  model = null;
  shots = [];
  setEditing(false);
  drawCourt();
  if (!v.exists) return;
  try {
    const r = await api("GET", `/api/videos/${v.id}/court`);
    if (v.id !== current?.id) return; // another video was selected meanwhile
    [model, shots] = [r, r.shots];
  } catch (e) {
    say($("court-msg"), `Could not load the court: ${e.message}`, true);
    return;
  }
  drawCourt();
}

function describe(s) {
  if (!model) return "";
  if (!shots.length) return "No court yet: run Court in the Pipeline panel below the video.";
  if (!s) return "";
  const n = shots.indexOf(s) + 1, range = `frames ${s.start_frame}–${s.end_frame - 1}`;
  const what = !s.keypoints ? (s.edited ? "no court (removed by you)" : "no court found")
    : s.edited ? `edited by you, ${s.pinned.length} point${s.pinned.length === 1 ? "" : "s"} placed`
    : `automatic, fit ${Math.round(100 * s.score)} %`;
  return `Court · shot ${n} of ${shots.length} (${range}) · ${what}`;
}

export function drawCourt(f = shownFrame) {
  const c = $("court"), g = c.getContext("2d"), on = $("court-on").checked;
  g.clearRect(0, 0, c.width, c.height);
  const s = drag?.shot || shotAt(f);
  if (s !== shownShot) { // the line and the buttons change with the shot, not every frame
    shownShot = s;
    say($("court-msg"), describe(s));
    $("court-tools").hidden = !s;
    if (s) {
      $("court-place").hidden = !!s.keypoints;
      $("court-remove").hidden = !s.keypoints;
      $("court-reset").hidden = !s.edited || !s.auto;
    }
  }
  if (!on || !s) return;
  const kp = drag?.kp || s.keypoints;
  if (!kp) return;
  const k = c.width / current.width; // source pixels -> canvas pixels (the overlay keeps the aspect ratio)
  const lw = Math.max(1.5 * devicePixelRatio, c.height / 360);
  g.lineCap = "round";
  for (const outline of [true, false]) { // dark under the line: holds contrast on any court colour
    g.strokeStyle = token(outline ? "--outline" : "--court");
    g.lineWidth = outline ? lw + 2 * devicePixelRatio : lw;
    g.beginPath();
    for (const [a, b] of model.lines) {
      g.moveTo(kp[a][0] * k, kp[a][1] * k);
      g.lineTo(kp[b][0] * k, kp[b][1] * k);
    }
    g.stroke();
  }
  if (s.net && !drag) drawNet(g, s.net, k, lw); // while dragging, the net waits for the server's re-fit
  // points: filled where the owner placed them, hollow where the fit put them (not colour alone)
  const r = (editing ? 3 : 1.5) * lw;
  g.lineWidth = devicePixelRatio;
  kp.forEach(([x, y], i) => {
    g.beginPath();
    g.arc(x * k, y * k, r, 0, 2 * Math.PI);
    g.fillStyle = token(s.pinned.includes(i) || drag?.i === i ? "--court" : "--outline");
    g.fill();
    g.strokeStyle = token("--court");
    g.lineWidth = editing ? 2 * devicePixelRatio : devicePixelRatio;
    g.stroke();
  });
}

// the court's division under the net, dashed (ground, the court colour), then the posts and the sagging tape (solid,
// the net colour), each over a dark outline
function drawNet(g, net, k, lw) {
  const line = (pts) => pts.forEach(([x, y], i) => (i ? g.lineTo(x * k, y * k) : g.moveTo(x * k, y * k)));
  for (const outline of [true, false]) {
    g.lineWidth = outline ? lw + 2 * devicePixelRatio : lw;
    g.setLineDash(outline ? [] : [4 * lw, 3 * lw]);
    g.strokeStyle = token(outline ? "--outline" : "--court");
    g.beginPath();
    line(net.ground);
    g.stroke();
    g.setLineDash([]);
    if (!net.tape) continue; // no camera for this court: the ground line only
    g.strokeStyle = token(outline ? "--outline" : "--net");
    g.beginPath();
    line(net.tape);
    for (const post of net.posts) line(post);
    g.stroke();
  }
}

function setEditing(on) {
  editing = on;
  drag = null;
  $("court-edit").setAttribute("aria-pressed", String(on));
  $("court-edit").textContent = on ? "Done editing" : "Edit court";
  $("court").classList.toggle("editing", on);
  if (on) {
    video.pause();
    $("court-on").checked = true; // editing a hidden court makes no sense
  }
  say($("court-hint"), on ? "Drag a point of the court to where that line corner is; the court re-fits on release. " +
    "Points you placed are filled. With 4 or more placed, the court goes exactly through them." : "");
  drawCourt();
}

async function save(s, body, path = `/api/court-shots/${s.id}`, method = "PUT") {
  try {
    const fresh = await api(method, path, body);
    shots[shots.indexOf(s)] = fresh; // a new object: drawCourt rewrites the line and the buttons
  } catch (e) {
    say($("court-msg"), `Not saved: ${e.message}`, true); // stays until the shot changes
  }
  drawCourt();
}

// --- pointer: only while editing (the canvas ignores the pointer otherwise, so clicks reach the video) ---
const toSource = (e) => { // event -> source pixels
  const r = $("court").getBoundingClientRect(), k = current.width / r.width;
  return [(e.clientX - r.left) * k, (e.clientY - r.top) * k];
};
$("court").addEventListener("pointerdown", (e) => {
  const s = shotAt(shownFrame);
  if (!editing || !s?.keypoints) return;
  const [x, y] = toSource(e), reach = 14 * current.width / $("court").getBoundingClientRect().width; // 14 CSS px
  let best = -1, dist = reach;
  s.keypoints.forEach(([px, py], i) => {
    const d = Math.hypot(px - x, py - y);
    if (d < dist) [best, dist] = [i, d];
  });
  if (best < 0) return;
  $("court").setPointerCapture(e.pointerId);
  drag = { shot: s, i: best, kp: s.keypoints.map((p) => [...p]) };
  drawCourt();
});
$("court").addEventListener("pointermove", (e) => {
  if (!drag) return;
  drag.kp[drag.i] = toSource(e);
  drawCourt();
});
$("court").addEventListener("pointerup", () => {
  if (!drag) return;
  const { shot, i, kp } = drag;
  drag = null;
  save(shot, { keypoints: kp, pinned: [...new Set([...shot.pinned, i])] });
});
$("court").addEventListener("lostpointercapture", () => { // e.g. Escape out of the window: drop the drag
  drag = null;
  drawCourt();
});

$("court-edit").onclick = (e) => { e.currentTarget.blur(); setEditing(!editing); };
$("court-place").onclick = (e) => { e.currentTarget.blur(); const s = shotAt(shownFrame); s && save(s, undefined, `/api/court-shots/${s.id}/reset`, "POST").then(() => setEditing(true)); };
$("court-reset").onclick = (e) => { e.currentTarget.blur(); const s = shotAt(shownFrame); s && save(s, undefined, `/api/court-shots/${s.id}/reset`, "POST"); };
$("court-remove").onclick = (e) => { e.currentTarget.blur(); const s = shotAt(shownFrame); s && save(s, { keypoints: null }); };

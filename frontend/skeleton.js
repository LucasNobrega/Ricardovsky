// Skeleton (TLD-0006): data/poses/<file>.json from the pose engine, contract v1, drawn on the overlay canvas.
import { $, CONFIG, say } from "./common.js";
import { current, shownFrame } from "./label.js";

let pose = null; // the current video's pose file, or null
const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const sideOf = (name) => (name.startsWith("l_") ? "left" : name.startsWith("r_") ? "right" : "center");

export async function loadPose() {
  const v = current;
  pose = null; // never draw the previous video's skeleton
  drawPose();
  say($("pose-msg"), "");
  if (!v.exists) return;
  let p = null, msg = "", warn = false;
  try {
    const r = await fetch(`/api/videos/${v.id}/pose`, { cache: "no-cache" }); // a re-run of make pose shows on reload
    if (r.status === 404) msg = "No skeleton for this video yet: run Body pose in the Pipeline panel below the video.";
    else if (!r.ok) [msg, warn] = [`Could not load the skeleton (${r.status}).`, true];
    else p = await r.json();
  } catch (e) {
    [msg, warn] = [`Could not load the skeleton: ${e.message}`, true];
  }
  if (v.id !== current?.id) return; // another video was selected meanwhile (Save details swaps in a new object for the same id)
  if (p && p.version !== 1) [p, msg, warn] = [null, `The pose file is version ${p.version}; this page reads version 1.`, true];
  const frames = Math.round(v.duration_s * v.fps);
  if (p && (Math.abs(p.frames - frames) > 1 || Math.abs(p.fps - v.fps) > 0.01)) {
    [msg, warn] = [`Warning: the pose file has ${p.frames} frames at ${p.fps.toFixed(3)} fps, the video ${frames} at ` +
      `${v.fps.toFixed(3)} fps. The skeleton may drift; re-run Body pose.`, true];
  }
  pose = p;
  say($("pose-msg"), msg, warn);
  drawPose();
}

export function drawPose(f = shownFrame) {
  const c = $("pose"), g = c.getContext("2d"), skel = $("skeleton-on").checked;
  g.clearRect(0, 0, c.width, c.height);
  $("pose-legend").hidden = !pose || !skel;
  if (!pose) return;
  // source pixels -> canvas pixels, one factor per axis
  const sx = c.width / pose.width, sy = c.height / pose.height; // keypoints are in the decoder's pixels
  const lw = Math.max(2 * devicePixelRatio, c.height / 180) * CONFIG.ui.skeleton_scale, pts = pose.smooth[f];
  g.lineCap = "round";
  if (skel && pts) {
    for (const outline of [true, false]) { // a dark stroke under each line holds contrast on any court
      for (const [a, b] of pose.skeleton) {
        const p = pts[a], q = pts[b];
        if (!p || !q) continue; // a joint not seen: draw nothing rather than guess
        const sa = sideOf(pose.keypoints[a]), side = sa === sideOf(pose.keypoints[b]) ? sa : "center";
        g.setLineDash(!outline && side === "right" ? [2 * lw, 1.5 * lw] : []); // dashed right: not colour alone
        g.strokeStyle = token(outline ? "--outline" : `--${side}`);
        g.lineWidth = outline ? lw + 2 * devicePixelRatio : lw;
        g.beginPath();
        g.moveTo(p[0] * sx, p[1] * sy);
        g.lineTo(q[0] * sx, q[1] * sy);
        g.stroke();
      }
    }
    // a dot on every tracked joint, in its side's colour: shows exactly which points the model found
    g.setLineDash([]);
    g.lineWidth = devicePixelRatio;
    g.strokeStyle = token("--outline");
    pts.forEach((p, k) => {
      if (!p) return;
      g.fillStyle = token(`--${sideOf(pose.keypoints[k])}`);
      g.beginPath();
      g.arc(p[0] * sx, p[1] * sy, lw * 1.6, 0, 2 * Math.PI);
      g.fill();
      g.stroke();
    });
  }
  if ($("raw-on").checked) {
    g.fillStyle = token("--raw-point");
    g.strokeStyle = token("--outline");
    g.lineWidth = devicePixelRatio;
    g.setLineDash([]);
    for (const p of pose.raw[f] || []) {
      if (!p) continue;
      g.beginPath();
      g.arc(p[0] * sx, p[1] * sy, lw * 0.8, 0, 2 * Math.PI);
      g.fill();
      g.stroke();
    }
  }
}

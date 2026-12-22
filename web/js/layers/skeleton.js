// SkeletonLayer (TLD-0006): data/poses/<file>.json from the pose engine, contract v1, drawn on the pose canvas: the
// near player, the far one (TLD-0022, the file's "far") or both, as the Players select says (remembered).
import { $, CONFIG, say, token } from "../common.js";
import { Layer } from "../overlay.js";

const sideOf = (name) => (name.startsWith("l_") ? "left" : name.startsWith("r_") ? "right" : "center");

// who a track is at frame f (TLD-0035): "Person 1" or "Person 2", or the player's name and "Opponent" once Details
// says which one the player is; null where the pose file has no people
export function personName(people, f, video) {
  const seg = people?.find(([a, b]) => a <= f && f <= b);
  if (!seg) return null;
  const k = video?.player_person;
  if (k === null || k === undefined) return `Person ${seg[2] + 1}`;
  return seg[2] === k ? (video.player || "Player") : "Opponent";
}

export class SkeletonLayer extends Layer {
  constructor(client, video = () => null) {
    super("pose");
    this.api = client;
    this.video = video; // the selected video, for the names in Details
    this.pose = null; // the current video's pose file; null: none, undefined: loading
    this.id = null;
    this.onLoad = null; // called when the pose file, or its absence, is known
    const sel = $("players-on");
    sel.value = localStorage.getItem("players") ?? "both";
    sel.onchange = () => { localStorage.setItem("players", sel.value); this.note(); this.changed(); };
    this.msg = "";
  }

  // the load message, and a hint when the far player is asked for but the file has none
  note() {
    const noFar = this.pose && !this.pose.far && $("players-on").value !== "near";
    say($("pose-msg"), this.msg || (noFar ? "No far player in this pose file (one needs a court found before Body pose)." : ""), this.warn);
  }

  async load(v) {
    this.id = v.id;
    this.pose = undefined; // loading: never draw the previous video's skeleton
    this.changed();
    say($("pose-msg"), "");
    if (!v.exists) return;
    let p = null, msg = "", warn = false;
    try {
      p = await this.api.file(`/api/videos/${v.id}/pose`);
      if (!p) msg = "No skeleton for this video yet: run Body pose in the Pipeline panel below the video.";
    } catch (e) {
      [msg, warn] = [`Could not load the skeleton: ${e.message}`, true];
    }
    if (v.id !== this.id) return; // another video was selected meanwhile
    if (p && p.version !== 1) [p, msg, warn] = [null, `The pose file is version ${p.version}; this page reads version 1.`, true];
    const frames = Math.round(v.duration_s * v.fps);
    if (p && (Math.abs(p.frames - frames) > 1 || Math.abs(p.fps - v.fps) > 0.01)) {
      [msg, warn] = [`Warning: the pose file has ${p.frames} frames at ${p.fps.toFixed(3)} fps, the video ${frames} at ` +
        `${v.fps.toFixed(3)} fps. The skeleton may drift; re-run Body pose.`, true];
    }
    [this.pose, this.msg, this.warn] = [p, msg, warn];
    this.note();
    this.onLoad?.();
    this.changed();
  }

  draw(f) {
    const pose = this.pose, skel = $("skeleton-on").checked;
    $("pose-legend").hidden = !pose || !skel;
    if (!pose) return;
    // one frame in stride is measured, the others are the line between two of them (TLD-0040): said when paused
    const measured = f - f % (pose.params?.stride ?? 1);
    $("pose-estimate").hidden = f === measured || !$("video").paused;
    const c = this.canvas, g = this.g, show = $("players-on").value;
    // source pixels -> canvas pixels, one factor per axis (keypoints are in the decoder's pixels)
    this.sx = c.width / pose.width;
    this.sy = c.height / pose.height;
    this.lw = Math.max(2 * devicePixelRatio, c.height / 180) * CONFIG.ui.skeleton_scale;
    g.lineCap = "round";
    if ($("raw-on").checked && show === "both" && pose.detections) {
      for (const candidate of pose.detections[measured] ?? []) {
        const pts = candidate.kp.map(p => p && p[2] >= pose.params.conf ? p : null);
        if (skel) this.bones(g, pts);
        this.raw(g, pts);
      }
      return;
    }
    for (const p of [show !== "far" && pose, show !== "near" && pose.far]) {
      if (!p) continue;
      const pts = $("raw-on").checked ? p.raw[measured] : p.smooth[f];
      if (skel && pts) {
        this.bones(g, pts);
        this.joints(g, pts);
        for (const [side, wrist] of [["left", 9], ["right", 10]]) {
          const hand = p.hands?.[side]?.[f], start = pts[wrist];
          if (!start || !hand) continue;
          g.strokeStyle = g.fillStyle = token("--" + side);
          g.lineWidth = this.lw;
          g.beginPath();
          g.moveTo(start[0] * this.sx, start[1] * this.sy);
          g.lineTo(hand[0] * this.sx, hand[1] * this.sy);
          g.stroke();
          g.strokeStyle = token("--outline");
          g.lineWidth = devicePixelRatio;
          this.dot(g, hand, this.lw * 1.6);
        }
        const chosen = pose.params?.picks?.[p === pose ? "near" : "far"]?.length; // tracked from a selection (TLD-0041)
        const who = [personName(p.people, f, this.video()), chosen && "Selected"].filter(Boolean).join(" · ");
        if (who && pts.some(Boolean)) this.tag(g, pts, who);
      }
      if ($("raw-on").checked) this.raw(g, p.raw[measured] || []);
    }
  }

  bones(g, pts) {
    const { keypoints, skeleton } = this.pose, lw = this.lw;
    for (const outline of [true, false]) { // a dark stroke under each line holds contrast on any court
      for (const [a, b] of skeleton) {
        const p = pts[a], q = pts[b];
        if (!p || !q) continue; // a joint not seen: draw nothing rather than guess
        const sa = sideOf(keypoints[a]), side = sa === sideOf(keypoints[b]) ? sa : "center";
        g.setLineDash(!outline && side === "right" ? [2 * lw, 1.5 * lw] : []); // dashed right: not colour alone
        g.strokeStyle = token(outline ? "--outline" : `--${side}`);
        g.lineWidth = outline ? lw + 2 * devicePixelRatio : lw;
        g.beginPath();
        g.moveTo(p[0] * this.sx, p[1] * this.sy);
        g.lineTo(q[0] * this.sx, q[1] * this.sy);
        g.stroke();
      }
    }
  }

  joints(g, pts) { // a dot on every tracked joint, in its side's colour: shows exactly which points the model found
    g.setLineDash([]);
    g.lineWidth = devicePixelRatio;
    g.strokeStyle = token("--outline");
    pts.forEach((p, k) => {
      if (!p) return;
      g.fillStyle = token(`--${sideOf(this.pose.keypoints[k])}`);
      this.dot(g, p, this.lw * 1.6);
    });
  }

  raw(g, pts) { // the detector's points before stitching and smoothing (a debugging layer)
    g.fillStyle = token("--raw-point");
    g.strokeStyle = token("--outline");
    g.lineWidth = devicePixelRatio;
    g.setLineDash([]);
    for (const p of pts) if (p) this.dot(g, p, this.lw * 0.8);
  }

  tag(g, pts, text) { // the person's name above the head
    const seen = pts.filter(Boolean);
    const x = seen.reduce((s, p) => s + p[0], 0) / seen.length * this.sx;
    const y = Math.min(...seen.map((p) => p[1])) * this.sy - 3 * this.lw;
    g.setLineDash([]);
    g.font = `600 ${Math.round(5 * this.lw)}px system-ui, sans-serif`;
    g.textAlign = "center";
    g.lineWidth = 3 * devicePixelRatio;
    g.strokeStyle = token("--outline");
    g.strokeText(text, x, y);
    g.fillStyle = token("--center");
    g.fillText(text, x, y);
  }

  dot(g, p, r) {
    g.beginPath();
    g.arc(p[0] * this.sx, p[1] * this.sy, r, 0, 2 * Math.PI);
    g.fill();
    g.stroke();
  }
}

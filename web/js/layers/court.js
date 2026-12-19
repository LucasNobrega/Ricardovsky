// CourtLayer (TLD-0014): the court of the camera shot on screen, its lines and points, and the net (NetDrawer).
// The CourtEditor (panels/court-editor.js) moves its points and saves them.
import { $, say, token } from "../common.js";
import { Layer } from "../overlay.js";

// the court's division under the net, dashed (ground, the court colour), then the posts and the sagging tape (solid,
// the net colour), each over a dark outline
export class NetDrawer {
  draw(g, net, k, lw) {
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
}

export class CourtLayer extends Layer {
  constructor(client, net = new NetDrawer()) {
    super("court");
    this.api = client;
    this.net = net;
    this.video = null;
    this.model = null; // GET /api/videos/{id}/court: point names, lines,
    this.shots = []; // and the video's shots in frame order
    this.editing = false; // set by the CourtEditor: bigger points
    this.drag = null; // {shot, i, kp} while the editor holds a point
    this.onShot = () => {}; // fn(shot), when the shot on screen changes
    this.onEdit = () => {}; // fn(), when an edit of a shot was saved
    this.shownShot = undefined;
  }

  shotAt(f) { return this.shots.find((s) => s.start_frame <= f && f < s.end_frame) || null; }

  async load(v) {
    this.video = v;
    [this.model, this.shots, this.shownShot] = [null, [], undefined];
    this.changed();
    if (!v.exists) return;
    try {
      const r = await this.api.get(`/api/videos/${v.id}/court`);
      if (v.id !== this.video.id) return; // another video was selected meanwhile
      [this.model, this.shots, this.shownShot] = [r, r.shots, undefined];
    } catch (e) {
      say($("court-msg"), `Could not load the court: ${e.message}`, true);
      return;
    }
    this.changed();
  }

  replace(shot, fresh) { // the server's answer to an edit: a new object, so the editor's line and buttons update
    this.shots[this.shots.indexOf(shot)] = fresh;
    this.changed();
    this.onEdit();
  }

  draw(f) {
    const s = this.drag?.shot || this.shotAt(f);
    if (s !== this.shownShot) { // the line and the buttons change with the shot, not every frame
      this.shownShot = s;
      this.onShot(s);
    }
    const glide = this.editing ? null : this.glideAt(f, s); // the owner edits the shot's own court
    const kp = this.drag?.kp || glide?.keypoints || s?.keypoints;
    if (!$("court-on").checked || !kp) return;
    const g = this.g, k = this.canvas.width / this.video.width; // source pixels -> canvas pixels (same aspect ratio)
    const lw = Math.max(1.5 * devicePixelRatio, this.canvas.height / 360);
    this.lines(g, kp, k, lw);
    const net = glide ? glide.net : s.net;
    if (net && !this.drag) this.net.draw(g, net, k, lw); // while dragging, the net waits for the server's re-fit
    this.points(g, s, kp, k, lw);
  }

  // #23: across a camera move (the server's `glide`: this shot's court and the next are one move) the court glides
  // from one shot's middle frame to the next one's, like the server's follow(). {keypoints, net} or null.
  glideAt(f, s) {
    const i = this.shots.indexOf(s), mid = (x) => (x.start_frame + x.end_frame - 1) / 2;
    if (i < 0) return null;
    const [a, b] = f >= mid(s) ? [s, this.shots[i + 1]] : [this.shots[i - 1], s];
    if (!a?.glide || !b) return null;
    const t = (f - mid(a)) / (mid(b) - mid(a));
    const lerp = (x, y) => (x === null ? null : typeof x !== "object" ? x + t * (y - x)
      : Array.isArray(x) ? x.map((v, j) => lerp(v, y[j])) : Object.fromEntries(Object.keys(x).map((key) => [key, lerp(x[key], y[key])])));
    const net = a.net && b.net && !a.net.tape === !b.net.tape ? lerp(a.net, b.net) : s.net; // same shape: both with a camera or neither
    return { keypoints: lerp(a.keypoints, b.keypoints), net };
  }

  lines(g, kp, k, lw) {
    g.lineCap = "round";
    for (const outline of [true, false]) { // dark under the line: holds contrast on any court colour
      g.strokeStyle = token(outline ? "--outline" : "--court");
      g.lineWidth = outline ? lw + 2 * devicePixelRatio : lw;
      g.beginPath();
      for (const [a, b] of this.model.lines) {
        g.moveTo(kp[a][0] * k, kp[a][1] * k);
        g.lineTo(kp[b][0] * k, kp[b][1] * k);
      }
      g.stroke();
    }
  }

  points(g, s, kp, k, lw) { // filled where the owner placed them, hollow where the fit put them (not colour alone)
    const r = (this.editing ? 3 : 1.5) * lw;
    kp.forEach(([x, y], i) => {
      g.beginPath();
      g.arc(x * k, y * k, r, 0, 2 * Math.PI);
      g.fillStyle = token(s.pinned.includes(i) || this.drag?.i === i ? "--court" : "--outline");
      g.fill();
      g.strokeStyle = token("--court");
      g.lineWidth = this.editing ? 2 * devicePixelRatio : devicePixelRatio;
      g.stroke();
    });
  }
}

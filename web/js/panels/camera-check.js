// CameraCheck (#50): "Check camera" fits the court on a few frames and says what to change about where the camera
// stood. It runs by itself when the page opens from an upload (?check=1), so a badly placed phone shows at once.
import { $, say } from "../common.js";

export class CameraCheck {
  constructor(client) {
    this.api = client;
    this.video = null;
    $("camera-check").onclick = (e) => { e.currentTarget.blur(); this.run(); };
  }

  open(v) {
    this.video = v;
    say($("camera-msg"), "");
    const url = new URL(location.href);
    if (url.searchParams.get("check") === "1" && String(v.id) === url.searchParams.get("video")) {
      url.searchParams.delete("check"); // once: a reload doesn't check again
      history.replaceState(null, "", url);
      this.run();
    }
  }

  async run() {
    const v = this.video;
    if (!v?.exists) return;
    $("camera-check").disabled = true;
    say($("camera-msg"), "Checking the camera on a few frames…");
    try {
      const r = await this.api.get(`/api/videos/${v.id}/framing`);
      if (this.video === v) say($("camera-msg"), r.message, r.verdict !== "ok");
    } catch (e) {
      if (this.video === v) say($("camera-msg"), `Could not check the camera: ${e.message}`, true);
    } finally {
      $("camera-check").disabled = false;
    }
  }
}

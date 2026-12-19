// Uploader (TLD-0007): the Upload button; the file goes as the raw PUT body, so the byte progress is real, and the
// server probes it like a file dropped in data/. Then the Labelling page opens on it.
import { $, CONFIG, say } from "../common.js";

export class Uploader {
  constructor(client) {
    this.api = client;
    const { max_mb, extensions } = CONFIG.upload; // the server's limits, [upload] in ricardovsky.toml
    this.maxMb = max_mb;
    $("upload").accept = extensions.join(",");
    $("upload-hint").textContent = `${extensions.map((e) => e.slice(1).toUpperCase()).join(", ")}, up to ${max_mb} MB.`;
    $("upload-btn").onclick = () => $("upload").click();
    $("upload").onchange = (e) => {
      const file = e.target.files[0];
      e.target.value = ""; // picking the same file again still fires change
      if (file) this.send(file);
    };
  }

  busy(on) {
    $("upload-progress").hidden = $("upload-pct").hidden = !on;
    $("upload-btn").disabled = on;
  }

  progress(fraction) {
    $("upload-progress").value = fraction;
    $("upload-pct").textContent = `${Math.floor(100 * fraction)} %`;
  }

  async send(file) {
    if (file.size > this.maxMb * 1024 ** 2) {
      return say($("upload-msg"), `Not uploaded: ${file.name} is ${Math.ceil(file.size / 1024 ** 2)} MB; the limit is ${this.maxMb} MB.`, true);
    }
    this.progress(0);
    this.busy(true);
    say($("upload-msg"), `Uploading ${file.name}…`);
    try {
      const body = await this.api.upload(file, (f) => this.progress(f));
      location.assign(`/label?video=${body.id}&check=1`); // the camera check runs there at once (#50)
    } catch (e) {
      this.busy(false);
      say($("upload-msg"), `Not uploaded: ${e.message}`, true);
    }
  }
}

import { $, api, say } from "../common.js";

const notes = {
  staged: "Saved ranges will be copied into the next split draft. Scoring uses them after freeze.",
  draft: "Editing the split draft. Scoring uses these ranges after freeze.",
  frozen: "Frozen for evaluation · read only.",
  unavailable: "This recording is outside the editable split.",
};

export class Coverage {
  constructor(player) {
    this.player = player;
    $("coverage").ontoggle = () => { if ($("coverage").open && !this.data) this.load(); };
    for (const [button, field] of [["in", "start"], ["out", "end"]]) {
      $("review-" + button).onclick = () => {
        $("review-" + field).value = Math.min(this.video.duration_s, +player.video.currentTime.toFixed(3));
      };
    }
    $("review-add").onclick = () => {
      const a = $("review-start").valueAsNumber, b = $("review-end").valueAsNumber;
      if (!(0 <= a && a < b && b <= this.video.duration_s)) {
        return say($("coverage-status"), "Choose a start and a later end within the video.", true);
      }
      this.save([...this.data.reviewed, [a, b]].sort((x, y) => x[0] - y[0]));
    };
  }

  open(video) {
    this.video = video;
    this.request = null;
    this.data = null;
    $("coverage-editor").hidden = true;
    $("review-list").replaceChildren();
    $("review-start").value = $("review-end").value = "";
    say($("coverage-total"), "");
    say($("coverage-status"), "");
    if ($("coverage").open) this.load();
  }

  async load(reviewed) {
    if (!this.video || this.request) return;
    const token = this.request = {};
    const url = "/api/videos/" + this.video.id + "/reviewed";
    say($("coverage-status"), reviewed ? "Saving…" : "Loading…");
    try {
      const data = reviewed ? await api.put(url, { reviewed, version: this.data.version }) :
        await api.get(url, { cache: "no-store" });
      if (this.request !== token) return;
      this.data = data;
      this.render();
    } catch (error) {
      if (this.request !== token) return;
      if (error.status === 409) {
        this.data = null;
        $("coverage-editor").hidden = true;
        $("review-list").replaceChildren();
        say($("coverage-total"), "");
      }
      say($("coverage-status"), error.message, true);
    } finally {
      if (this.request === token) this.request = null;
    }
  }

  save(reviewed) { return this.load(reviewed); }

  render() {
    const { state, reviewed } = this.data;
    const editable = state === "staged" || state === "draft";
    $("coverage-editor").hidden = !editable;
    say($("coverage-status"), notes[state]);
    const seconds = reviewed.reduce((n, [a, b]) => n + b - a, 0);
    say($("coverage-total"), state === "unavailable" ? "" : "· " + +seconds.toFixed(3) + "s");
    $("review-list").replaceChildren(...reviewed.map(([a, b], i) => {
      const row = document.createElement("div");
      row.className = "row";
      const button = (text, action) => row.append(Object.assign(document.createElement("button"),
        { type: "button", textContent: text, onclick: action }));
      button(a + " – " + b + " s", () => this.player.seek(a));
      if (editable) button("Remove", () => this.save(reviewed.filter((_, j) => i !== j)));
      return row;
    }));
  }
}

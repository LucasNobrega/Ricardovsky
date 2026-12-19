// VideoSwitcher (TLD-0005): the Video menu, the selection kept in ?video=<id>; MetadataForm: the video's details.
import { $, dmy, say } from "../common.js";

export class VideoSwitcher {
  constructor(client, player) {
    this.api = client;
    this.player = player;
    this.videos = [];
    this.video = null; // the selected video object from GET /api/videos
    this.onSelect = () => {}; // fn(video)
    window.addEventListener("popstate", () => this.fromUrl());
    $("video-select").onchange = (e) => {
      e.target.blur(); // a focused <select> eats the shortcuts and turns ←/→ into video switches
      // the first pick on a bare /label replaces it, so Back never lands on "/label" with a video still shown
      history[location.search.includes("video=") ? "pushState" : "replaceState"](null, "", `?video=${e.target.value}`);
      this.fromUrl();
    };
  }

  async load() {
    try {
      this.videos = await this.api.get("/api/videos");
    } catch (e) {
      return this.player.show(false, `Could not load videos: ${e.message}`);
    }
    const videos = this.videos;
    if (!videos.length) this.player.show(false, "No videos yet. Drop a video into data/ and reload.");
    $("players").replaceChildren(...[...new Set(videos.map((v) => v.player).filter(Boolean))]
      .map((name) => Object.assign(document.createElement("option"), { value: name })));
    this.video = videos.find((v) => v.id === this.video?.id) || null;
    const pickOne = new Option("Pick a video…", "");
    pickOne.disabled = true;
    $("video-select").replaceChildren(pickOne, ...videos.map((v) => new Option(v.exists ? v.filename : `${v.filename} (missing)`, v.id)));
    $("video-select").value = this.video?.id ?? "";
    this.fromUrl();
  }

  fromUrl() {
    const id = new URLSearchParams(location.search).get("video");
    const v = this.videos.find((x) => x.id === Number(id));
    if (v && v.id !== this.video?.id) this.select(v);
    if (!v && id && this.videos.length) this.player.show(false, `There is no video ${id}. Pick one from the Video menu.`);
  }

  select(v) {
    this.video = v;
    $("video-select").value = v.id;
    this.onSelect(v);
  }
}

function parseDate(text) { // "dd/mm/yyyy" → ISO "yyyy-mm-dd" (what the API stores); "" → null; not a real day → undefined
  if (!text) return null;
  const m = /^(\d{2})\/(\d{2})\/(\d{4})$/.exec(text);
  if (!m) return undefined;
  const [, d, mo, y] = m, dt = new Date(Date.UTC(y, mo - 1, d)); // 31/02 rolls over to March: rejected below
  return dt.getUTCDate() === Number(d) && dt.getUTCMonth() === mo - 1 ? `${y}-${mo}-${d}` : undefined;
}

export class MetadataForm {
  constructor(client, switcher) {
    this.api = client;
    this.switcher = switcher;
    $("meta").onsubmit = (e) => { e.preventDefault(); this.save(); };
  }

  open(v) {
    this.video = v;
    $("meta").hidden = false;
    $("details-empty").hidden = true;
    $("details-box").open = !v.player; // out of the way once filled in
    $("m-player").value = v.player || "";
    $("m-hand").value = v.hand || "";
    $("m-date").value = dmy(v.played_on);
    $("m-date").removeAttribute("aria-invalid");
    $("m-tournament").value = v.tournament || "";
    say($("meta-msg"), "");
  }

  async save() {
    const played_on = parseDate($("m-date").value.trim());
    $("m-date").removeAttribute("aria-invalid");
    if (played_on === undefined) {
      $("m-date").setAttribute("aria-invalid", "true");
      $("m-date").focus();
      return say($("meta-msg"), "Not saved: the date must be a real day as dd/mm/yyyy, e.g. 17/03/2013.", true);
    }
    const player = $("m-player").value.trim() || null;
    const body = {
      player,
      hand: player ? $("m-hand").value || null : null, // hand belongs to the player
      played_on,
      tournament: $("m-tournament").value.trim() || null,
    };
    try {
      await this.api.patch(`/api/videos/${this.video.id}`, body);
      await this.switcher.load(); // refresh the player list
      say($("meta-msg"), "Details saved.");
    } catch (err) {
      say($("meta-msg"), `Not saved: ${err.message}`, true); // the inputs keep what the user typed
    }
  }
}

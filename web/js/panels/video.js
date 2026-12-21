// VideoSwitcher (TLD-0005): the video search bar under the nav (a combobox: type, ↑/↓, Enter), the selection kept in
// ?video=<id>; MetadataForm: the video's details.
import { $, dmy, say } from "../common.js";
import { marks, search } from "../search.js";

export class VideoSwitcher {
  constructor(client, player) {
    this.api = client;
    this.player = player;
    this.videos = [];
    this.video = null; // the selected video object from GET /api/videos
    this.onSelect = () => {}; // fn(video)
    this.hits = []; // the suggestions shown
    this.active = -1; // the one ↑/↓ is on
    window.addEventListener("popstate", () => this.fromUrl());
    const box = $("video-search");
    box.onfocus = () => { box.select(); this.suggest(); };
    box.oninput = () => { this.active = 0; this.suggest(); };
    box.onblur = () => this.close();
    box.onkeydown = (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        if (!this.hits.length) return this.suggest();
        this.active = (this.active + (e.key === "ArrowDown" ? 1 : -1) + this.hits.length) % this.hits.length;
        this.draw();
      } else if (e.key === "Enter") {
        e.preventDefault();
        const v = this.hits[Math.max(this.active, 0)];
        if (v) this.pick(v);
      } else if (e.key === "Escape") {
        e.preventDefault();
        box.blur();
      }
    };
    // mousedown, not click: the box's blur would close the list before the click lands
    $("video-results").onmousedown = (e) => {
      const li = e.target.closest("li[data-i]");
      e.preventDefault();
      if (li) this.pick(this.hits[Number(li.dataset.i)]);
    };
  }

  suggest() {
    this.hits = search(this.videos, $("video-search").value); // all of them: the list scrolls
    this.active = Math.min(this.active, this.hits.length - 1);
    this.draw();
  }

  draw() {
    const box = $("video-search"), list = $("video-results"), q = box.value;
    list.replaceChildren(...this.hits.map((v, i) => {
      const li = document.createElement("li"), name = document.createElement("span"), more = document.createElement("span");
      Object.assign(li, { id: `video-opt-${i}`, role: "option" });
      li.dataset.i = i;
      li.setAttribute("aria-selected", i === this.active);
      if (v.id === this.video?.id) li.setAttribute("aria-current", "true");
      name.className = "name";
      name.append(...marks(v.filename, q).map(([t, m]) => (m ? Object.assign(document.createElement("mark"), { textContent: t }) : t)));
      more.className = "hint";
      more.textContent = [v.player, v.tournament, dmy(v.played_on), `${v.stroke_count} stroke${v.stroke_count === 1 ? "" : "s"}`,
        v.exists ? "" : "missing"].filter(Boolean).join(" · ");
      li.append(name, more);
      return li;
    }));
    if (!this.hits.length) list.append(Object.assign(document.createElement("li"), { className: "hint", textContent: "No video matches." }));
    list.hidden = document.activeElement !== box;
    box.setAttribute("aria-expanded", !list.hidden);
    if (this.active >= 0 && this.hits.length) {
      box.setAttribute("aria-activedescendant", `video-opt-${this.active}`);
      $(`video-opt-${this.active}`).scrollIntoView({ block: "nearest" });
    } else box.removeAttribute("aria-activedescendant");
  }

  close() {
    $("video-results").hidden = true;
    $("video-search").setAttribute("aria-expanded", "false");
    $("video-search").value = this.video?.filename ?? ""; // a search left half typed shows the video open again
    this.active = -1;
  }

  pick(v) {
    $("video-search").blur(); // the shortcuts work again at once
    // the first pick on a bare /label replaces it, so Back never lands on "/label" with a video still shown
    history[location.search.includes("video=") ? "pushState" : "replaceState"](null, "", `?video=${v.id}`);
    this.fromUrl();
  }

  focus() { $("video-search").focus(); }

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
    this.close();
    this.fromUrl();
  }

  fromUrl() {
    const id = new URLSearchParams(location.search).get("video");
    const v = this.videos.find((x) => x.id === Number(id));
    if (v && v.id !== this.video?.id) this.select(v);
    if (!v && id && this.videos.length) this.player.show(false, `There is no video ${id}. Search for one above.`);
  }

  select(v) {
    this.video = v;
    if (document.activeElement !== $("video-search")) $("video-search").value = v.filename;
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
    $("m-camera").value = v.camera || "";
    for (const field of ["viewpoint", "recording", "slowdown"]) $("m-" + field).value = v[field] ?? "";
    $("m-person").value = v.player_person ?? "";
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
    if (!$("m-slowdown").reportValidity()) return;
    const player = $("m-player").value.trim() || null;
    const body = {
      player,
      hand: player ? $("m-hand").value || null : null, // hand belongs to the player
      played_on,
      tournament: $("m-tournament").value.trim() || null,
      camera: $("m-camera").value || null,
      viewpoint: $("m-viewpoint").value || null, recording: $("m-recording").value || null,
      slowdown: $("m-slowdown").valueAsNumber || null,
      player_person: $("m-person").value === "" ? null : Number($("m-person").value),
    };
    try {
      await this.api.patch(`/api/videos/${this.video.id}`, body);
      await this.switcher.load(); // refresh the player list
      this.onSave?.(); // the skeletons' names follow
      say($("meta-msg"), "Details saved.");
    } catch (err) {
      say($("meta-msg"), `Not saved: ${err.message}`, true); // the inputs keep what the user typed
    }
  }
}

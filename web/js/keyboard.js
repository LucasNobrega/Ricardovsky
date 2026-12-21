// Stroke shortcuts (TLD-0004, TLD-0030). The picker, hints and dispatch share one action list.
import { $, TYPES, say, typeInfo } from "./common.js";
import { LIVE_KEYS } from "./live.js";

const storageKey = "stroke-shortcuts-v1";
const choices = [..."abcdefghijklmnopqrstuvwxyz0123456789,./[]-=;'",
  " ", "Enter", "Escape", "Backspace", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"];
const name = key => key === " " ? "Space" : key.length === 1 ? key.toUpperCase() : key;
const normalize = key => key.length === 1 ? key.toLowerCase() : key;
const hint = key => ({ Backspace: "⌫", Escape: "Esc", ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓" }[key] || name(key));

export class Shortcuts {
  constructor(p, editor, liveView, strokeList, switcher) {
    this.live = liveView.live;
    this.switcher = switcher;
    this.actions = [];
    const add = (id, label, key, run, group = "Playback and review") =>
      this.actions.push({ id, label, key, run, group });
    add("video-search", "Search videos", "/", () => switcher.focus());
    add("play", "Play / pause", " ", () => p.toggle());
    add("prev-frame", "Previous frame", ",", () => p.step(-1));
    add("next-frame", "Next frame", ".", () => p.step(1));
    add("stroke-prev", "Previous stroke", "p", () => strokeList.move("previous"));
    add("stroke-next", "Next stroke", "n", () => strokeList.move("next"));
    add("back-1s", "Back one second", "ArrowLeft", () => p.seek(p.video.currentTime - 1));
    add("fwd-1s", "Forward one second", "ArrowRight", () => p.seek(p.video.currentTime + 1));
    add("slower", "Slower", "[", () => p.changeSpeed(-1));
    add("faster", "Faster", "]", () => p.changeSpeed(1));
    add("live-on", "Toggle live mode", "l", () => liveView.toggle(), "Editing");
    add("save", "Save stroke", "Enter", () => editor.save(), "Editing");
    add("cancel", "Cancel edit", "Escape", () => editor.reset(), "Editing");
    add("undo-stroke", "Delete last addition", "Backspace", () => this.live.undo(), "Editing");
    for (const [mark, key] of [["start", "q"], ["contact", "w"], ["end", "e"]]) {
      add("mark-" + mark, "Mark " + mark, key, () => editor.mark(mark), "Marks");
    }
    TYPES.forEach(([type, label], n) =>
      add("type-" + type, label, String(n + 1), () => editor.setType(type), "Stroke type"));
    for (const [key, type] of Object.entries(LIVE_KEYS)) {
      add("hold-" + type, typeInfo(type)[1], key, pressed => this.live.down(pressed, type), "Live holds");
    }
    this.setup();
    document.addEventListener("keydown", e => this.press(e));
    document.addEventListener("keyup", e => this.live.up(normalize(e.key)));
    window.addEventListener("blur", () => this.live.blur());
  }

  // In live mode a hold can take over a mark key (Q/W/E by default).
  conflict(keys) {
    for (const live of [false, true]) {
      const used = new Map();
      for (const { id, label, group } of this.actions) {
        const key = keys[id];
        if (!choices.includes(key)) return "Select a valid key for " + label;
        if (id.startsWith("hold-") && !live) continue;
        if (id.startsWith("mark-") && live) continue;
        if (used.has(key)) return `${name(key)} is assigned to both ${used.get(key)} and ${group} · ${label}.`;
        used.set(key, group + " · " + label);
      }
    }
  }

  setup() {
    const defaults = {}, inputs = {};
    let section;
    for (const { id, label, key, group } of this.actions) {
      if (section?.firstChild.textContent !== group) {
        section = document.createElement("fieldset");
        section.append(Object.assign(document.createElement("legend"), { textContent: group }));
        $("key-groups").append(section);
      }
      const row = document.createElement("label"), select = document.createElement("select");
      select.id = "binding-" + id;
      for (const value of choices) select.add(new Option(name(value), value));
      row.append(label, select);
      section.append(row);
      defaults[id] = key;
      inputs[id] = select;
    }
    const fill = keys => {
      for (const [id, input] of Object.entries(inputs)) input.value = keys[id];
    };
    let keys = defaults;
    try {
      const saved = { ...defaults, ...JSON.parse(localStorage.getItem(storageKey)) };
      if (!this.conflict(saved)) keys = saved;
    } catch { /* Invalid preferences leave the default bindings intact. */ }
    fill(keys);
    this.apply(keys);
    $("key-reset").onclick = () => {
      fill(defaults);
      say($("key-status"), "Defaults selected. Save to apply.");
    };
    $("key-save").onclick = () => {
      const draft = Object.fromEntries(Object.entries(inputs).map(([id, el]) => [id, el.value]));
      const error = this.conflict(draft);
      if (error) return say($("key-status"), error, true);
      try {
        localStorage.setItem(storageKey, JSON.stringify(draft));
      } catch {
        return say($("key-status"), "Could not save shortcuts in this browser.", true);
      }
      this.apply(draft);
      say($("key-status"), "Shortcuts saved in this browser.");
      $("key-save").blur();
    };
    $("key-groups").onchange = () => say($("key-status"), "Unsaved changes.");
  }

  apply(keys) {
    this.bindings = new Map();
    this.holds = new Map();
    for (const action of this.actions) {
      const { id } = action, key = keys[id];
      (id.startsWith("hold-") ? this.holds : this.bindings).set(key, action);
      const el = $(id);
      if (el) el.setAttribute("aria-keyshortcuts", name(key));
      if (el?.querySelector(".key-hint")) el.querySelector(".key-hint").textContent = hint(key);
      if (id.startsWith("type-")) el.parentElement.querySelector("kbd").textContent = hint(key);
    }
    $("speed").setAttribute("aria-keyshortcuts", name(keys.slower) + " " + name(keys.faster));
    $("video-search").placeholder = `Search videos: player, tournament, year… ( ${hint(keys["video-search"])} )`;
    $("live-key").textContent = hint(keys["live-on"]);
    $("hold-keys").textContent = [...this.holds].map(([key, action]) => hint(key) + " " + action.label).join(" · ");
  }

  press(e) {
    const t = e.target, key = normalize(e.key);
    if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing ||
        t.matches("textarea, select, input:not([type=range], [type=radio], [type=checkbox])")) return;
    if (key === " " && t.matches("button, summary, input[type=radio], input[type=checkbox]")) return;
    if (key === "Enter" && t.matches("button, a, summary")) return;
    if (key.startsWith("Arrow") && t.matches("input[type=radio], input[type=range]")) return;
    const action = (this.live.on && this.holds.get(key)) || this.bindings.get(key);
    if (!action || (action.id !== "video-search" && !this.switcher.video?.exists)) return;
    e.preventDefault();
    if (e.repeat && !["prev-frame", "next-frame", "back-1s", "fwd-1s"].includes(action.id)) return;
    action.run(key);
  }
}

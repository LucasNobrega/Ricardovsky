// Shortcuts (TLD-0004): the labelling page's keys, listed in its help dialog. Off while typing, and while no
// playable video is selected. In Live mode (L, TLD-0030) Q W E A S D are held through a stroke. Backspace deletes
// the last stroke added, in either mode.
import { TYPES } from "./common.js";
import { LIVE_KEYS } from "./live.js";

const isTyping = (el) => el.matches("textarea, select, input:not([type=range], [type=radio], [type=checkbox])");

export class Shortcuts {
  constructor(player, editor, liveView, strokeList, enabled) {
    const p = player, e = editor;
    this.live = liveView.live;
    this.enabled = enabled; // fn() -> bool
    this.keys = {
      " ": () => p.toggle(),
      ",": () => p.step(-1),
      ".": () => p.step(1),
      p: () => strokeList.move("previous"),
      n: () => strokeList.move("next"),
      ArrowLeft: () => p.seek(p.video.currentTime - 1),
      ArrowRight: () => p.seek(p.video.currentTime + 1),
      "[": () => p.changeSpeed(-1),
      "]": () => p.changeSpeed(1),
      q: () => e.mark("start"), // Q W E sit together under the left hand
      w: () => e.mark("contact"),
      e: () => e.mark("end"),
      Enter: () => e.save(),
      Escape: () => e.reset(),
      l: () => liveView.toggle(),
      Backspace: () => this.live.undo(), // the last stroke added, live or by hand
    };
    TYPES.forEach(([type], n) => (this.keys[n + 1] = () => e.setType(type)));
    document.addEventListener("keydown", (ev) => this.press(ev));
    document.addEventListener("keyup", (ev) => this.live.up(ev.key.toLowerCase()));
    window.addEventListener("blur", () => this.live.blur());
  }

  press(e) {
    const t = e.target;
    if (e.ctrlKey || e.metaKey || e.altKey || isTyping(t)) return;
    // let buttons, links, radios and checkboxes keep their native activation keys
    if (e.key === " " && t.matches("button, summary, input[type=radio], input[type=checkbox]")) return;
    if (e.key === "Enter" && t.matches("button, a, summary")) return;
    if (e.key.startsWith("Arrow") && t.matches("input[type=radio]")) return; // native radio navigation
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key, live = this.live;
    if (live.on && (LIVE_KEYS[key] || key === "Backspace") && this.enabled()) {
      e.preventDefault();
      if (!e.repeat) key === "Backspace" ? live.undo() : live.down(key); // a key held down repeats: one stroke, one undo
      return;
    }
    if ((key === "p" || key === "n") && e.repeat) return;
    const fn = this.keys[key];
    if (!fn || !this.enabled()) return;
    e.preventDefault();
    fn();
  }
}

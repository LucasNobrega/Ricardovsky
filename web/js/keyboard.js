// Shortcuts (TLD-0004): the labelling page's keys, listed in its help dialog. Off while typing, and while no
// playable video is selected.
import { TYPES } from "./common.js";

const isTyping = (el) => el.matches("textarea, select, input:not([type=range], [type=radio], [type=checkbox])");

export class Shortcuts {
  constructor(player, editor, enabled) {
    const p = player, e = editor;
    this.enabled = enabled; // fn() -> bool
    this.keys = {
      " ": () => p.toggle(),
      ",": () => p.step(-1),
      ".": () => p.step(1),
      ArrowLeft: () => p.seek(p.video.currentTime - 1),
      ArrowRight: () => p.seek(p.video.currentTime + 1),
      "[": () => p.changeSpeed(-1),
      "]": () => p.changeSpeed(1),
      q: () => e.mark("start"), // Q W E sit together under the left hand
      w: () => e.mark("contact"),
      e: () => e.mark("end"),
      Enter: () => e.save(),
      Escape: () => e.reset(),
    };
    TYPES.forEach(([type], n) => (this.keys[n + 1] = () => e.setType(type)));
    document.addEventListener("keydown", (ev) => this.press(ev));
  }

  press(e) {
    const t = e.target;
    if (e.ctrlKey || e.metaKey || e.altKey || isTyping(t)) return;
    // let buttons, links, radios and checkboxes keep their native activation keys
    if (e.key === " " && t.matches("button, summary, input[type=radio], input[type=checkbox]")) return;
    if (e.key === "Enter" && t.matches("button, a, summary")) return;
    if (e.key.startsWith("Arrow") && t.matches("input[type=radio]")) return; // native radio navigation
    const fn = this.keys[e.key.length === 1 ? e.key.toLowerCase() : e.key];
    if (!fn || !this.enabled()) return;
    e.preventDefault();
    fn();
  }
}

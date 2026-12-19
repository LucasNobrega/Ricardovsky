// StrokeBadges (TLD-0004): over the picture, the stroke whose window holds the frame, and a contact badge for a moment.
import { $, CONFIG, typeInfo } from "../common.js";
import { Layer } from "../overlay.js";
import { fmt } from "../panels/strokes.js";

export class StrokeBadges extends Layer {
  constructor(store, player) {
    super();
    this.store = store;
    this.player = player;
  }

  draw(f) {
    const p = this.player, strokes = this.store.strokes;
    $("ov-info").hidden = !$("overlay-on").checked;
    // strokes come in start_s order, so the last window containing f is the one that started latest
    const s = strokes.filter((x) => p.frameOf(x.start_s) <= f && f <= p.frameOf(x.end_s)).at(-1);
    const el = $("ov-stroke");
    el.hidden = !s;
    if (s) {
      el.textContent = `${typeInfo(s.type)[1].toUpperCase()} ${s.start_s.toFixed(2)}–${fmt(s.end_s)}`;
      el.style.setProperty("--c", `var(--stroke-${s.type})`);
    }
    // 0.2 s by default: long enough to see at 1×; frame-stepping shows it exactly from the contact frame
    const n = Math.max(1, Math.round(CONFIG.ui.contact_show_s * p.fps()));
    $("ov-contact").hidden = !strokes.some((x) => x.contact_s !== null && f >= p.frameOf(x.contact_s) && f < p.frameOf(x.contact_s) + n);
  }
}

// Live labelling (TLD-0030): a stroke key held while the video plays is one stroke, from keydown to keyup, both shifted
// back by the reaction lag (lag_s × the playback rate, in video time). Saved into the set shown if it's by hand, else
// into a new one, "Live dd/mm". No imports, so the node test can load it.
export const LIVE_KEYS = { q: "backhand", w: "serve", e: "forehand", a: "backhand_slice", d: "forehand_slice", s: "unknown" };

// the newest stroke of store.added still in the set shown: one deleted from the list, or in another set, is skipped
export function lastAdded(store) {
  for (const id of store.added.toReversed()) {
    const s = store.strokes.find((x) => x.id === id);
    if (s) return s;
  }
}

export class Live {
  constructor(player, store, lagS) {
    this.player = player;
    this.store = store;
    this.lag = lagS;
    this.on = false;
    this.onChange = () => {}; // fn(message, error), after every change: the band and the message follow it
    this.queue = Promise.resolve(); // saves and undos one at a time, in key order (the first save may create the set)
    this.open();
  }

  open() { // a video was selected
    this.held = null; // {key, type, start_s}: the stroke being held
  }

  now() {
    const v = this.player.video;
    return Math.max(0, v.currentTime - this.lag * v.playbackRate);
  }

  down(key) { // only one stroke key counts at a time: a second one held with it is ignored
    if (this.held || !LIVE_KEYS[key]) return;
    this.held = { key, type: LIVE_KEYS[key], start_s: this.now() };
    this.onChange("");
  }

  up(key) {
    const h = this.held;
    if (!h || h.key !== key) return this.queue;
    this.held = null;
    const body = { type: h.type, start_s: h.start_s, end_s: this.now(), contact_s: null };
    if (!(body.end_s > body.start_s)) {
      this.onChange("Not saved: hold the key while the video plays.", true);
      return this.queue;
    }
    return this.run(async () => {
      this.store.added.push((await this.store.api.post(`/api/stroke-sets/${await this.target()}/strokes`, body)).id);
      return `Saved ${body.type.replace("_", " ")} ${body.start_s.toFixed(2)}–${body.end_s.toFixed(2)} s.`;
    }, "Not saved");
  }

  blur() { // the keyup of a key held while the window loses focus never comes: that stroke is dropped
    if (!this.held) return;
    this.held = null;
    this.onChange("Dropped: the window lost focus during the stroke.", true);
  }

  undo() { // Backspace or Delete last: the newest stroke added since the video was opened (live or by hand)
    return this.run(async () => {
      const st = this.store, s = lastAdded(st);
      if (!s) return "No stroke added here to delete.";
      await st.api.delete(`/api/strokes/${s.id}`);
      st.added.splice(st.added.lastIndexOf(s.id), 1);
      if (st.selectedId === s.id) st.selectedId = null;
      return `Deleted the last stroke: ${s.type.replace("_", " ")} ${s.start_s.toFixed(2)}–${s.end_s.toFixed(2)} s.`;
    }, "Not deleted");
  }

  async target() { // the set the strokes go to
    const st = this.store;
    if (st.shown()?.source === "manual") return st.setId;
    const name = `Live ${new Date().toLocaleDateString("en-GB", { day: "2-digit", month: "2-digit" })}`;
    st.setId = (await st.api.post(`/api/videos/${st.video.id}/stroke-sets`, { name })).id;
    st.sets = [{ id: st.setId, source: "manual" }, ...st.sets]; // until the load below: the next stroke goes here too
    return st.setId;
  }

  run(fn, what) {
    this.queue = this.queue.then(async () => {
      let msg, err = false;
      try {
        msg = await fn();
      } catch (e) {
        [msg, err] = [`${what}: ${e.message}`, true];
      }
      await this.store.load();
      this.onChange(msg, err);
    });
    return this.queue;
  }
}

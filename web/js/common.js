// Shared by both pages (TLD-0005, TLD-0015): DOM helpers, stroke types, dates, the server status line, and the
// [ui] and [upload] settings of ricardovsky.toml (TLD-0008), fetched once: every module that imports this one waits for them.
import { ApiClient } from "./api.js";

export const $ = (id) => document.getElementById(id);
export const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim(); // a CSS colour token
export const api = new ApiClient();

export function say(el, text, error = false) {
  el.textContent = text;
  el.classList.toggle("error", error);
}

export const TYPES = [ // [API value, label, short label on the timeline]
  ["serve", "Serve", "S"], ["forehand", "Forehand", "FH"], ["backhand", "Backhand", "BH"],
  ["forehand_slice", "FH slice", "FS"], ["backhand_slice", "BH slice", "BS"],
  ["forehand_volley", "FH volley", "FV"], ["backhand_volley", "BH volley", "BV"],
  ["overhead", "Overhead", "OH"], ["unknown", "Unknown", "?"],
];
export const typeInfo = (type) => TYPES.find((x) => x[0] === type) || [type, type, "?"];
export const dmy = (iso) => iso?.split("-").reverse().join("/") || ""; // ISO date (what the API stores) → dd/mm/yyyy

// The header's status line: the server checked every 10 s, and the app's version
class ServerStatus {
  constructor(client) {
    this.api = client;
    this.check();
    setInterval(() => this.check(), 10000);
    client.get("/api/info").then((i) => ($("version").textContent = `${i.name} v${i.version} (${i.phase})`)).catch(() => {});
  }

  async check() {
    let text;
    try {
      text = (await this.api.get("/api/health", { cache: "no-store" })).status === "ok" ? "Server online" : "Server error";
    } catch (e) {
      text = e.status ? "Server error" : "Server offline";
    }
    document.querySelector(".status").dataset.state = text === "Server online" ? "ok" : "down";
    $("status-text").textContent = text;
  }
}
new ServerStatus(api);

export const CONFIG = await api.get("/api/config");

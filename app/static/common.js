"use strict";
// Shared by both pages (TLD-0005): server status, API helper, stroke types, dates.
const $ = (id) => document.getElementById(id);

async function checkHealth() {
  const status = document.querySelector(".status"), text = $("status-text");
  try {
    const r = await fetch("/api/health", { cache: "no-store" });
    const ok = r.ok && (await r.json()).status === "ok";
    status.dataset.state = ok ? "ok" : "down";
    text.textContent = ok ? "Server online" : "Server error";
  } catch {
    status.dataset.state = "down";
    text.textContent = "Server offline";
  }
}
checkHealth();
setInterval(checkHealth, 10000);
fetch("/api/info").then((r) => r.json())
  .then((i) => ($("version").textContent = `${i.name} v${i.version} (${i.phase})`))
  .catch(() => {});

async function api(method, path, body) {
  const r = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const d = (await r.json()).detail;
      msg = Array.isArray(d) ? d.map((x) => x.msg).join("; ") : String(d);
    } catch {}
    throw new Error(`${msg} (${r.status})`);
  }
  return r.status === 204 ? null : r.json();
}

function say(el, text, error = false) {
  el.textContent = text;
  el.classList.toggle("error", error);
}

const TYPES = [ // [API value, label, short label on the timeline]
  ["serve", "Serve", "S"], ["forehand", "Forehand", "FH"], ["backhand", "Backhand", "BH"],
  ["forehand_volley", "FH volley", "FV"], ["backhand_volley", "BH volley", "BV"],
  ["overhead", "Overhead", "OH"], ["other", "Other", "O"],
];
const typeInfo = (type) => TYPES.find((x) => x[0] === type) || [type, type, "?"];
const dmy = (iso) => iso?.split("-").reverse().join("/") || ""; // ISO date (what the API stores) → dd/mm/yyyy

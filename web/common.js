// Shared by both pages (TLD-0005), an ES module: server status, API helper, stroke types, dates.
export const $ = (id) => document.getElementById(id);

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

// [ui] and [upload] of ricardovsky.toml (TLD-0008), fetched once; every module that imports this one waits for it
export const CONFIG = await fetch("/api/config").then((r) => r.json());

// FastAPI error body → text: a string detail, or a validation error's list of {msg}
export const detail = (body) => (Array.isArray(body.detail) ? body.detail.map((x) => x.msg).join("; ") : String(body.detail));

export async function api(method, path, body) {
  const r = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    let msg = r.statusText;
    try {
      msg = detail(await r.json());
    } catch {}
    throw Object.assign(new Error(`${msg} (${r.status})`), { status: r.status });
  }
  return r.status === 204 ? null : r.json();
}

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

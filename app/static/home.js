"use strict";
// Home page (TLD-0005): totals and the video library; common.js loads first.
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function row(v) {
  const tr = document.createElement("tr");
  const file = Object.assign(document.createElement("th"), { scope: "row", textContent: v.filename });
  const cells = [[v.player], [dmy(v.played_on)], [v.tournament], [mmss(v.duration_s), "num"], [String(v.stroke_count), "num"]];
  tr.append(file, ...cells.map(([text, cls]) => Object.assign(document.createElement("td"), { textContent: text || "—", className: cls || "" })));
  const status = document.createElement("td"), action = document.createElement("td");
  if (v.exists) {
    status.textContent = v.stroke_count ? "Labelled" : "Not labelled";
    const a = Object.assign(document.createElement("a"), { href: `/label?video=${v.id}`, textContent: "Label", className: "action" });
    a.setAttribute("aria-label", `Label ${v.filename}`);
    action.append(a);
  } else {
    status.innerHTML = '<span class="badge">Missing</span>'; // not linked: there is nothing to play
  }
  tr.append(status, action);
  return tr;
}

async function loadHome() {
  let videos;
  try {
    videos = await api("GET", "/api/videos");
  } catch (e) {
    say($("totals"), "");
    return say($("videos-msg"), `Could not load videos: ${e.message}`, true);
  }
  say($("videos-msg"), videos.length ? "" : "No videos yet. Drop a video into data/ and reload.");
  $("videos").hidden = !videos.length;
  $("videos").tBodies[0].replaceChildren(...videos.map(row));
  const total = videos.reduce((n, v) => n + v.stroke_count, 0);
  $("totals").textContent = `${plural(videos.length, "video")} · ${plural(total, "labelled stroke")}`;
  let strokes;
  try { // ponytail: one request per labelled video; add a totals endpoint if the library grows past a few dozen
    strokes = (await Promise.all(videos.filter((v) => v.stroke_count).map((v) => api("GET", `/api/videos/${v.id}/strokes`)))).flat();
  } catch (e) {
    return say($("totals"), `${$("totals").textContent} (per type: ${e.message})`, true);
  }
  $("type-totals").replaceChildren(...TYPES.map(([type, label]) => {
    const li = document.createElement("li");
    li.innerHTML = '<span class="chip"></span> <span></span>';
    li.firstChild.textContent = label;
    li.firstChild.style.setProperty("--c", `var(--stroke-${type})`);
    li.lastChild.textContent = strokes.filter((s) => s.type === type).length;
    return li;
  }));
}

const old = new URLSearchParams(location.hash.slice(1)).get("video"); // #video=<id> links from before TLD-0005
if (old) location.replace(`/label?video=${encodeURIComponent(old)}`);
else loadHome();

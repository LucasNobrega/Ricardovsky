// Video search: words in any order, each the start of a word ("djok 2013", "indian w"), accents and case ignored,
// one typo forgiven in a word of 4+ letters ("djokovich"). No imports, so the node test can load it.

export const norm = (s) => (s || "").normalize("NFD").replace(/\p{Diacritic}/gu, "")
  .replace(/(\p{Ll})(\p{Lu})/gu, "$1 $2").toLowerCase() // "UsOpen" is two words,
  .replace(/(\p{L})(\p{N})|(\p{N})(\p{L})/gu, "$1$3 $2$4") // and "wells2013"
  .replace(/[^\p{L}\p{N}]+/gu, " ").trim();

const words = (s) => norm(s).split(" ").filter(Boolean);

function typos(a, b, max) { // edit distance of a and b, or max + 1 once it is past max
  if (Math.abs(a.length - b.length) > max) return max + 1;
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const row = [i];
    for (let j = 1; j <= b.length; j++) row[j] = Math.min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (a[i - 1] !== b[j - 1]));
    if (Math.min(...row) > max) return max + 1;
    prev = row;
  }
  return prev[b.length];
}

function wordScore(t, w) { // how well the query word t matches the video's word w: 0 is no match
  if (w === t) return 4;
  if (w.startsWith(t)) return 3;
  if (t.length >= 3 && w.includes(t)) return 1;
  const max = t.length >= 8 ? 2 : t.length >= 4 ? 1 : 0; // the typed word, or the start of w as long as it
  return max && Math.min(typos(t, w, max), typos(t, w.slice(0, t.length), max)) <= max ? 2 : 0;
}

export const haystack = (v) => words([v.filename.replace(/\.\w+$/, ""), v.player, v.tournament, v.played_on].join(" "));

// the videos matching query, best first (every query word must match a word of the video); an empty query: all
export function search(videos, query) {
  const q = words(query);
  if (!q.length) return videos;
  return videos.map((v, i) => {
    const hay = haystack(v);
    let score = 0;
    for (const t of q) {
      const best = Math.max(0, ...hay.map((w) => wordScore(t, w)));
      if (!best) return null;
      score += best;
    }
    return { v, score, i };
  }).filter(Boolean).sort((a, b) => b.score - a.score || a.i - b.i).map((x) => x.v);
}

// text cut into [chunk, marked] pieces: the start of each word a query word begins, marked
export function marks(text, query) {
  const q = words(query), out = [];
  let last = 0;
  for (const m of text.matchAll(/[\p{L}\p{N}]+/gu)) {
    const t = q.filter((x) => norm(m[0]).startsWith(x)).sort((a, b) => b.length - a.length)[0];
    if (!t) continue;
    const end = m.index + Math.min(t.length, m[0].length);
    if (m.index > last) out.push([text.slice(last, m.index), false]);
    out.push([text.slice(m.index, end), true]);
    last = end;
  }
  if (last < text.length) out.push([text.slice(last), false]);
  return out;
}

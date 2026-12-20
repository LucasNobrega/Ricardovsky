// The Strokes page's video search, web/js/search.js: node tests/test_search.mjs
import assert from "node:assert/strict";
import { marks, norm, search } from "../web/js/search.js";

const videos = [
  { filename: "Novak-Djokovic_Indian-Wells_2013.mp4", player: "Novak Djokovic", tournament: "Indian Wells", played_on: "2013-03-17" },
  { filename: "David-Ferrer-2014-US-Open.mp4", player: "David Ferrer", tournament: null, played_on: null },
  { filename: "Novak-Djokovic_Serve_UsOpen_2022.mp4", player: null, tournament: null, played_on: null },
  { filename: "joão_fonseca_treino.mov", player: null, tournament: null, played_on: null },
];
const names = (q) => search(videos, q).map((v) => v.filename.split(/[-_]/)[1]);

assert.equal(norm("João-Fonseca_UsOpenWells2013"), "joao fonseca us open wells 2013");
assert.equal(search(videos, "  ").length, 4); // nothing typed: every video, in the library's order
assert.deepEqual(names("djok"), ["Djokovic", "Djokovic"]); // the start of a word
assert.deepEqual(names("2013 djokovic"), ["Djokovic"]); // any order; every word must match
assert.deepEqual(names("djokovich"), ["Djokovic", "Djokovic"]); // one typo
assert.deepEqual(names("joao"), ["fonseca"]); // accents ignored
assert.deepEqual(names("FONSECA"), ["fonseca"]);
assert.deepEqual(names("open 2022"), ["Djokovic"]); // "UsOpen" is "us open"
assert.deepEqual(names("us open"), ["Ferrer", "Djokovic"]); // a tie: the library's order
assert.deepEqual(names("indian"), ["Djokovic"]);
assert.deepEqual(names("xyz"), []);
assert.deepEqual(names("serve"), ["Djokovic"]);
assert.equal(search(videos, "fer")[0].player, "David Ferrer"); // a word's start beats a word that only contains it
// the start of each matched word is marked in the name shown
assert.deepEqual(marks("Novak-Djokovic_Indian-Wells_2013.mp4", "djok wel"),
  [["Novak-", false], ["Djok", true], ["ovic_Indian-", false], ["Wel", true], ["ls_2013.mp4", false]]);
assert.deepEqual(marks("abc", ""), [["abc", false]]);
console.log("test_search: ok");

// Selecting the player (TLD-0041): the page must find the same person under a click as the worker
import assert from "node:assert/strict";
import { gaps, pointOn, under } from "../web/js/people.js";

const coach = { box: [400, 500, 200, 600] }, player = { box: [450, 400, 80, 200] }, far = { box: [1000, 300, 40, 100] };
const people = [coach, player, far];
assert.equal(under(people, 450, 400), 1); // both boxes hold it: the smaller one, not the largest person
assert.equal(under(people, 320, 700), 0);
assert.equal(under(people, 1035, 300), 2); // beside the box, within half its width: a racket or an arm
assert.equal(under(people, 1045, 300), -1);
assert.equal(under([], 1, 1), -1);

assert.deepEqual(pointOn(people, 1), [450, 400]);
const behind = [coach, { box: [400, 500, 100, 300] }]; // somebody in front covers the coach's centre
assert.equal(under(behind, ...pointOn(behind, 0)), 0);
assert.equal(pointOn([coach, coach], 1), null); // covered whole: not selectable

const seen = [[1, 2]], none = [null, null];
assert.deepEqual(gaps([null, none, seen, null, seen, null, null], 2), [[0, 1], [5, 6]]);
assert.deepEqual(gaps([seen, seen], 1), []);

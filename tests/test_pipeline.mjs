import assert from "node:assert/strict";
import { timing } from "../web/js/pipeline-timing.js";

const job = {
  created_at: "2026-01-01T00:00:00.000Z",
  started_at: "2026-01-01T00:01:00.000Z",
  finished_at: "2026-01-01T00:01:05.000Z",
};
assert.equal(timing(job, 10), "5.0 s · 2.00× real time");
assert.equal(timing(job, null), "5.0 s");
assert.equal(timing({ ...job, finished_at: "2026-01-01T00:01:00.250Z" }, 0), "250 ms");
for (const started_at of [null, "invalid", job.finished_at, "2026-01-01T00:02:00.000Z"]) {
  assert.equal(timing({ ...job, started_at }, 10), "");
}

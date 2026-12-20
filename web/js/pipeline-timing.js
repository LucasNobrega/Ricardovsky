// Worker wall time excludes the queue. Throughput uses clip length, even for steps that sample frames.
export function timing(job, durationSeconds) {
  const ms = Date.parse(job.finished_at) - Date.parse(job.started_at);
  if (!(ms > 0)) return "";

  const elapsed = ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
  if (!Number.isFinite(durationSeconds) || durationSeconds <= 0) return elapsed;
  const speed = durationSeconds * 1000 / ms;
  return `${elapsed} · ${speed < 0.01 ? "<0.01" : speed.toFixed(2)}× real time`;
}

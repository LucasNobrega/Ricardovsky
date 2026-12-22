// Worker wall time excludes the queue. Throughput uses clip length, even for steps that sample frames.
export function timing(job, durationSeconds) {
  const ms = Date.parse(job.finished_at) - Date.parse(job.started_at);
  if (!(ms > 0)) return "";

  const elapsed = ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
  if (!Number.isFinite(durationSeconds) || durationSeconds <= 0) return elapsed;
  const speed = durationSeconds * 1000 / ms;
  return `${elapsed} · ${speed < 0.01 ? "<0.01" : speed.toFixed(2)}× real time`;
}

// Seconds of work in [{step, duration_s, progress}]. pace: {step: seconds of work per second of video}, from past runs;
// null when a step has never run. Rough: neither the picture's size nor the frame rate counts (TLD-0043).
export function estimate(work, pace) {
  if (work.some((w) => pace[w.step] == null)) return null;
  return work.reduce((sum, w) => sum + pace[w.step] * w.duration_s * (1 - (w.progress || 0)), 0);
}

export function rough(seconds) {
  if (seconds == null) return "time unknown until each step has run once";
  if (seconds < 60) return "under a minute";
  return seconds < 5400 ? `about ${Math.round(seconds / 60)} min` : `about ${Math.round(seconds / 360) / 10} h`;
}

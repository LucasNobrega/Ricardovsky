// Home page (TLD-0005, TLD-0015), the entry module: totals, the video library, Upload.
import { $, api, say } from "./common.js";
import { LibraryTable, TypeTotals } from "./panels/library.js";
import { RunAll } from "./panels/run-all.js";
import { Uploader } from "./panels/upload.js";

const table = new LibraryTable(api, () => all.render()), totals = new TypeTotals(api);
const all = new RunAll(api, () => table.chosen(), load); // a job queued or ended: the Pose column, and what a run replaces
new Uploader(api);

async function load() {
  let videos;
  try {
    videos = await api.get("/api/videos");
  } catch (e) {
    say($("totals"), "");
    return say($("videos-msg"), `Could not load videos: ${e.message}`, true);
  }
  table.render(videos);
  $("run-box").hidden = !videos.length;
  all.render();
  totals.render(videos);
}

const old = new URLSearchParams(location.hash.slice(1)).get("video"); // #video=<id> links from before TLD-0005
if (old) location.replace(`/label?video=${encodeURIComponent(old)}`);
else load().then(() => all.refresh());

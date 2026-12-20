// Labelling page (TLD-0004, TLD-0005, TLD-0015), the entry module: builds the page's objects and wires them together.
import { $, api, CONFIG } from "./common.js";
import { Shortcuts } from "./keyboard.js";
import { Live } from "./live.js";
import { StrokeBadges } from "./layers/badges.js";
import { CourtLayer } from "./layers/court.js";
import { BallLayer, ObjectsFile, PlaySkipper, RacketLayer } from "./layers/objects.js";
import { SkeletonLayer } from "./layers/skeleton.js";
import { Overlay } from "./overlay.js";
import { CameraCheck } from "./panels/camera-check.js";
import { CourtEditor } from "./panels/court-editor.js";
import { CourtMap } from "./panels/court-map.js";
import { MotionPanel } from "./panels/motion.js";
import { PlayerPicker } from "./panels/picks.js";
import { PipelinePanel } from "./panels/pipeline.js";
import { LiveView, StrokeEditor, StrokeList, StrokeSets, StrokeStore } from "./panels/strokes.js";
import { MetadataForm, VideoSwitcher } from "./panels/video.js";
import { Player } from "./player.js";

const player = new Player($("video"));
const store = new StrokeStore(api);
const skeleton = new SkeletonLayer(api, () => switcher.video), court = new CourtLayer(api), objects = new ObjectsFile(api);
const ball = new BallLayer(objects, player);
new PlaySkipper(objects, player);
// layers draw in this order; the racket under the ball on their shared canvas
const overlay = new Overlay(player).add(new StrokeBadges(store, player), skeleton, court, new RacketLayer(objects), ball);
const editor = new StrokeEditor(store, player);
const sets = new StrokeSets(store, editor);
const live = new LiveView(new Live(player, store, CONFIG.ui.live_lag_s), editor, player);
const strokeList = new StrokeList(store, editor, player, overlay, live.live);
const courtEditor = new CourtEditor(api, court, player);
const picker = new PlayerPicker(api, player, ball.canvas); // the top canvas (ball and racket)
const cameraCheck = new CameraCheck(api);
const map = new CourtMap(api, player, store);
const motion = new MotionPanel(api, player, store);
court.onEdit = () => map.open(switcher.video); // the track follows the corrected court
const switcher = new VideoSwitcher(api, player);
const meta = new MetadataForm(api, switcher);
meta.onSave = () => skeleton.changed();
const pipeline = new PipelinePanel(api, { // a finished job's result, without a reload
  pose: () => { skeleton.load(switcher.video); map.open(switcher.video); },
  court: () => { court.load(switcher.video); map.open(switcher.video); },
  objects: () => ball.load(switcher.video),
  strokes: () => store.load(),
});
new Shortcuts(player, editor, live, strokeList, () => switcher.video?.exists);

switcher.onSelect = (v) => {
  player.open(v); // opens on frame 0: the layers below load into it
  for (const part of [meta, editor, sets, live, store, overlay, courtEditor, picker, cameraCheck, pipeline, map, motion]) part.open(v);
};
document.addEventListener("keydown", (e) => { // "/" jumps to the video search, as on most sites with one
  if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && !e.target.matches("input, textarea, select")) {
    e.preventDefault();
    switcher.focus();
  }
});
switcher.load().then(() => { if (!switcher.video) switcher.focus(); }); // no video asked for: the search, open

"""Read-only inputs for local reconstruction experiments. Only the scorer receives labels."""
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from ricardovsky.domain.splits import racket_split
from ricardovsky.storage.experiments import fingerprint
from ricardovsky.worker import splits


@dataclass
class Recording:
    observations: dict
    labels: dict
    manifest: dict
    folder: Path
    reused: bool

    @property
    def key(self):
        return self.folder.name


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def revision():
    result = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=Path(__file__).parent,
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() or "unknown"


def settings(strategy):
    return {"name": strategy.name, **asdict(strategy.params)}


def prepare(app, name, *, hand=None, detector=None):
    partition, split_hash = splits.racket_partition(app)
    role = partition.get(name) if partition is not None else racket_split(name, app.settings.labelling.racket_test)
    if role not in ("train", "val"):
        raise ValueError(f"{name} is {role or 'unassigned'}. Only training and validation recordings are eligible.")
    with app.db.session(read_only=True) as session:
        vid, profile_hand = session.videos.by_filename(name)
        hand = hand or profile_hand
        video = session.videos.get(vid)
        cuts = [a for a, _, _ in session.court.shots_of(name)]
        labels = {f: session.labels.get("racket", vid, f)["objects"]
                  for f, status in session.labels.frames("racket", vid).items() if status == "done"}
    data = app.data
    pose = json.loads(data.pose_path(name).read_text())
    if any(f < 0 or f >= pose["frames"] for f in labels):
        raise ValueError(f"{name} has a label outside the pose frame range")
    racket = app.engines("racket")
    detector = detector or racket["detector"]
    weights = detector.weights(data.models)
    hashes = {"video": file_hash(data.video_path(name)), "checkpoint": file_hash(weights),
              "pose": fingerprint(pose), "labels": fingerprint(labels)}
    manifest = {"schema": 2, "video": name, "split": role, "split_hash": split_hash, "revision": revision(),
                "hashes": hashes, "hand": hand, "picks": video["picks"], "camera": video["camera"],
                "viewpoint": video["viewpoint"], "slowdown": video["slowdown"], "cuts": cuts,
                "fps": pose["fps"], "stride": pose["params"]["stride"], "pose": pose["params"],
                "detector": settings(detector), "selector": settings(racket["selector"])}
    folder = data.root / "eval" / "reconstruction" / fingerprint(manifest)
    cache = folder / "observations.json"
    if cache.is_file():
        return Recording(json.loads(cache.read_text()), labels, manifest, folder, True)
    dets = detector.detect(data.video_path(name), weights, pose=pose["smooth"], hand=hand, selector=racket["selector"])
    frames = list(range(pose["frames"]))
    if not len(frames) == len(pose["raw"]) == len(pose["smooth"]) == len(dets):
        raise ValueError(f"{name} frame count mismatch between pose and detection")
    clip = {"frames": frames, "seconds": [f / pose["fps"] for f in frames], "fps": pose["fps"],
            "raw": pose["raw"], "smooth": pose["smooth"], "id_switches": pose["id_switches"],
            "people": pose.get("people"), "cuts": cuts, "hand": hand, "dets": dets}
    folder.mkdir(parents=True, exist_ok=True)
    data.write_atomic(folder / "manifest.json", json.dumps(manifest, indent=2, allow_nan=False))
    encoded = json.dumps(clip, allow_nan=False)
    data.write_atomic(cache, encoded)
    return Recording(json.loads(encoded), labels, manifest, folder, False)


def reviewed(app, name, identity_file, frames):
    with app.db.session(read_only=True) as session:
        recording, = session.strokes.labelled({name})
        contacts = [r for r in recording["labels"] if r["contact_s"] is not None]
    identities = {}
    if identity_file:
        raw = json.loads(Path(identity_file).read_text())
        if not isinstance(raw, dict) or any(not 0 <= int(k) < frames or v not in (0, 1) for k, v in raw.items()):
            raise ValueError("Expected reviewed frame numbers mapped to person 0 or 1")
        identities = {int(k): v for k, v in raw.items()}
    return contacts, identities


def benchmark(app, name, *, hand=None, detector=None, trial_id=None, compare=False, identity_file=None):
    """Save a paired, offline baseline without changing production pose or objects."""
    from ricardovsky.engines.racket.benchmark import arm_trace, run

    sample = prepare(app, name, hand=hand, detector=detector)
    racket = app.engines("racket")
    trackers = [app.engines("racket", tracker=method)["tracker"] for method in ("none", "interp", "held")]
    contacts, ids = reviewed(app, name, identity_file, len(sample.observations["frames"])) if compare else ([], {})
    report = run(sample.observations, sample.labels, selector=racket["selector"], trackers=trackers, trial_id=trial_id,
                 compare=compare, contacts=contacts, identities=ids)
    report.update(cache_key=sample.key, hand=sample.manifest["hand"], trackers=[settings(t) for t in trackers])
    stem = f"trial-{trial_id}" if trial_id else "report"
    folder = sample.folder
    if compare:
        from ricardovsky.worker.replay import viewer
        report.update(labelled_contacts=len(contacts), scoring_hash=fingerprint([contacts, ids]))
        folder = folder / "comparison"
        folder.mkdir(exist_ok=True)
        html = viewer(sample.observations, report["replay"], trial_id)
        app.data.write_atomic(folder / f"{stem}.html", html)
    elif trial_id is None:
        trace = arm_trace(sample.observations, racket["selector"])
        app.data.write_atomic(folder / "arm.json", json.dumps(trace, allow_nan=False))
    app.data.write_atomic(folder / f"{stem}.json", json.dumps(report, indent=2, allow_nan=False))
    app.data.write_atomic(folder / f"{stem}.md", markdown(sample, report))
    return folder


def markdown(sample, report):
    def fmt(x):
        return "—" if x is None else f"{x:.3f}"

    lines = [f"# Racket replay · {sample.manifest['video']}", "",
             f"Cache `{sample.key}` · {sample.manifest['split']} · {report['hand']} hand · {len(report['trials'])} masks",
             "", ("Unmasked and natural rows count frames. Natural misses have a target and no raw selection. "
             "Gap rows count frame occurrences across overlapping trials. Each mask runs separately."),
             "", ("PCK@0.1 includes visible points only and counts misses as failures. "
             "Handle scoring uses the physical butt. Errors are medians where both label and prediction exist. "
             "FP counts predictions on explicitly empty frames. Time includes selection and tracking, excluding detection."),
             "", "| Gap | Method | Found / targets | Coverage | PCK@0.1 | Tip px | Centre px | Shaft ° | FP / empty | Total ms |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for group, methods in report["summary"].items():
        for name, row in methods.items():
            metrics = " | ".join(fmt(row[k]) for k in ("coverage", "pck", "tip_px", "centre_px", "shaft_deg"))
            lines.append(f"| {group} | {name} | {row['found']} / {row['targets']} | {metrics} | "
                         f"{row['false_positives']} / {row['empty']} | {row['runtime_ms']:.1f} |")
    if "paired" in report:
        lines.extend(["", "## Paired errors", "",
                      ("All four methods must support a measurement. Errors and recovery are medians. "
                      "Clean counts refer to accurate raw tips. Lost counts include missing tips."),
                      "", f"Process peak RSS including preparation was {report['peak_rss_mb']:.1f} MiB.", "",
                      ("| Gap | Method | Pairs | Tip px | Tip p90 | Centre px | Shaft ° | Lost / clean | "
                      "Clean change px | Recovery frames | Recovered / attempts |"),
                      "|---|---|---|---|---|---|---|---|---|---|---|"])
        for group, methods in report["paired"].items():
            for name, r in methods.items():
                lines.append(f"| {group} | {name} | {r['tip_px']['n']} | {fmt(r['tip_px']['median'])} | "
                             f"{fmt(r['tip_px']['p90'])} | {fmt(r['centre_px']['median'])} | "
                             f"{fmt(r['shaft_deg']['median'])} | {r['lost']} / {r['clean']} | "
                             f"{fmt(r['change_px']['median'])} | {fmt(r['recovery_frames'])} | "
                             f"{r['recovered']} / {r['attempts']} |")
        wrong = report["wrong_player_frames"]
        lines.extend(["", "Wrong-player frames " + (f"{wrong} / {report['reviewed_player_frames']}"
                      if wrong is not None else "unavailable without matched identity reviews."),
                      "", "Median absolute offset from manual contact to peak tip speed (video ms)",
                      *[f"- {name} {fmt(r['contact_ms'])} ({r['contacts']} supported)"
                        for name, r in report["paired"]["unmasked"].items()]])
    return "\n".join(lines) + "\n"


def body_report(app, name, *, hand=None, limit=900):
    """The full-body fit against a straight line through hidden joints, from the pose file alone: no labels, no GPU."""
    from ricardovsky.engines.racket.body_gaps import body_gaps, table

    partition, _ = splits.racket_partition(app)
    role = partition.get(name) if partition is not None else racket_split(name, app.settings.labelling.racket_test)
    if role not in ("train", "val"):
        raise ValueError(f"{name} is {role or 'unassigned'}. Only training and validation recordings are eligible.")
    with app.db.session(read_only=True) as session:
        _, profile_hand = session.videos.by_filename(name)
        cuts = [a for a, _, _ in session.court.shots_of(name)]
    pose = json.loads(app.data.pose_path(name).read_text())
    k = pose["params"].get("stride", 1)  # only frames the model posed: the ones between are the smoother's
    ids = list(range(0, pose["frames"], k))[:limit]
    clip = {"frames": ids, "seconds": [f / pose["fps"] for f in ids], "raw": [pose["raw"][f] for f in ids],
            "smooth": [pose["smooth"][f] for f in ids], "hand": hand or profile_hand or "right",
            "cuts": [-(-f // k) for f in cuts], "id_switches": [-(-f // k) for f in pose["id_switches"]]}
    return table(body_gaps(clip))


def phase_library(app, name, training):
    from ricardovsky.engines.racket.cues import learn

    if not training:
        return [], {}
    roles, _ = splits.racket_partition(app)
    if roles is None or roles.get(name) != "val" or any(roles.get(n) != "train" for n in training):
        raise ValueError("Phase comparisons require frozen train groups and a separate validation video")
    examples, sources = [], {}
    for video, strokes in training.items():
        sample = prepare(app, video)
        if sample.manifest["hand"] not in ("left", "right"):
            raise ValueError(f"Missing dominant hand for {video}")
        sources[video] = sample.key
        examples.extend((video, stroke, sample.observations, sample.labels) for stroke in strokes)
    return learn(examples, roles), sources


def ball_evidence(app, name, clip):
    path = app.data.objects_path(name)
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    if doc["video"] != name or len(doc["ball"]) != len(clip["frames"]) or abs(doc["fps"] - clip["fps"]) > .001:
        raise ValueError("Ball and pose recordings are misaligned")
    clip.update(ball=doc["ball"], bounces=[e["frame"] for e in doc["events"] if e["kind"] == "bounce"],
                cuts=sorted(set(clip["cuts"] + doc.get("cuts", []))))
    return fingerprint([clip["ball"], clip["bounces"], clip["cuts"]])


def cue_report(app, name, options, *, hand=None, detector=None, trial_id=None):
    """One stroke, with an optional hidden interval. Reviewed contacts only enter scoring."""
    from ricardovsky.engines.racket.cues import experiment

    config = options.copy()
    training = config.pop("training", {})
    truth = config.pop("review", {})
    model, sources = phase_library(app, name, training)
    sample = prepare(app, name, hand=hand, detector=detector)
    clip = sample.observations
    if clip["hand"] not in ("left", "right"):
        raise ValueError("Specify the dominant hand")
    ball_hash = ball_evidence(app, name, clip) if config.get("contact") else None
    window = tuple(map(int, trial_id.split("-"))) if trial_id else None
    if window and len(window) != 2:
        raise ValueError("Expected start-end")
    result = experiment(clip, sample.labels, config, window, model)
    event = result["contact"]
    contact = truth.get("contact_s")
    error = abs(event["time_s"] - contact)*1000 if event and contact is not None else None
    result.update(cache=sample.key, training=sources, model=model, window=window, options=options, ball_hash=ball_hash,
                  contact_error_ms=error, missed_contact=not event if contact is not None else None,
                  false_contact=bool(event) if "contact_s" in truth and contact is None else None)
    key = fingerprint([options, window, sources, ball_hash])
    folder = sample.folder / "cues"
    folder.mkdir(exist_ok=True)
    path = folder / f"{key}.json"
    app.data.write_atomic(path, json.dumps(result, allow_nan=False, indent=2))
    return path

"""Frozen recording partitions (TLD-0037). All IDs are local pseudonyms."""
import hashlib
import math

PARTITIONS = ("train", "validation", "test")
LINKS = ("player", "footage")  # what two partitions never share: people and footage, or footage alone (TLD-0046)


def ranges(intervals, duration):
    """Ordered, non-overlapping, half-open seconds. Merge adjacent intervals."""
    if not isinstance(intervals, list) or not math.isfinite(duration):
        raise ValueError("reviewed must be a list of [start, end] intervals")
    out = []
    for pair in intervals:
        if not isinstance(pair, list) or len(pair) != 2 or not all(type(t) in (float, int) and math.isfinite(t) for t in pair):
            raise ValueError("expected [start, end] in seconds")
        a, b = pair
        if not 0 <= a < b <= duration or (out and a < out[-1][1]):
            raise ValueError(f"invalid, overlapping or unsorted interval {pair} for duration {duration}")
        if out and a == out[-1][1]:
            out[-1][1] = b
        else:
            out.append([a, b])
    return out


def checked(name, row):
    if not isinstance(row, dict) or not isinstance(row.get("players"), list) or not row["players"]:
        raise ValueError(f"{name}: supply player IDs")
    for value in [*row["players"], row.get("session"), row.get("source")]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}: missing player, session or source ID")
    if type(row.get("duration_s")) not in (float, int) or not 0 < row["duration_s"] < math.inf:
        raise ValueError(f"{name}: invalid duration")
    if row.get("split") is not None and row["split"] not in PARTITIONS:
        raise ValueError(f"{name}: invalid split")
    return {**row, "reviewed": ranges(row.get("reviewed"), row["duration_s"])}


def components(rows, by="player"):
    """Transitive closure. A shared recording session OR source match joins two clips, and by player a shared player too."""
    index = {}
    for name, row in rows.items():
        keys = [(k, row[k]) for k in ("source", "session")]
        if by == "player":
            keys += [("player", p) for p in row["players"]]
            if row.get("player_id") is not None:
                keys.append(("database_player", str(row["player_id"])))
        for kind, value in keys:
            index.setdefault((kind, value.strip().casefold()), []).append(name)
    linked = {n: set() for n in rows}
    for names in index.values():
        for n in names:
            linked[n].add(names[0])
            linked[names[0]].add(n)
    while linked:
        group = set()
        todo = {min(linked)}
        while todo:
            name = todo.pop()
            group.add(name)
            todo.update(linked.pop(name) - group)
        yield sorted(group)


def groups(plan):
    return list(components(plan["recordings"], plan.get("by", "player")))


def reviewed(plan):
    """Whether the plan says which stretches were checked for every stroke. Without them a stroke label counts as today:
    everything outside it, in the whole video, is background."""
    return bool(plan) and any(r["reviewed"] for r in plan["recordings"].values())


def partition(recordings, seed=0, by="player"):
    """Pin requested groups first. Allocate remaining independent groups deterministically, approximately 70/15/15."""
    if not isinstance(recordings, dict) or type(seed) is not int or by not in LINKS:
        raise ValueError("expected a recordings object, an integer seed and a known link")
    rows = {n: checked(n, row) for n, row in recordings.items()}
    linked = list(components(rows, by))
    if len(linked) < 3:
        raise ValueError("need at least three independent groups for train, validation and final test")
    ordered = sorted(linked, key=lambda g: hashlib.sha256(f"{seed}:{g[0]}".encode()).digest())
    counts = dict.fromkeys(PARTITIONS, 0)
    free = []
    for group in ordered:
        pins = {rows[n]["split"] for n in group if rows[n].get("split")}
        if len(pins) > 1:
            raise ValueError(f"conflicting splits for linked recordings: {group}")
        if not pins:
            free.append(group)
            continue
        assign(rows, group, pins.pop(), counts)
    targets = dict(zip(PARTITIONS, (0.7, 0.15, 0.15)))
    for group in free:
        split = min(counts, key=lambda k: counts[k] / targets[k])
        assign(rows, group, split, counts)
    if min(counts.values()) == 0:
        raise ValueError("empty partition: review pinned groups")
    return rows


def assign(rows, group, split, counts):
    counts[split] += 1
    for n in group:
        rows[n]["split"] = split


def reviewed_labels(labels, intervals):
    """A boundary through a labelled stroke makes the annotation ambiguous. Require the reviewer to correct it."""
    selected = []
    for label in labels:
        a, b = label["start_s"], label["end_s"]
        for start, end in intervals:
            if start <= a and b <= end and label["contact_s"] != end:
                selected.append(label)
                break
            if a < end and b > start:
                raise ValueError(f"review boundary cuts through stroke {a}–{b}")
    return selected


def racket_split(filename, test):
    """Fallback shared by local export and active sampling when no partition has been frozen."""
    h = int(hashlib.sha1(filename.encode()).hexdigest()[:8], 16) % 100
    if filename in test or (not test and h < 20):
        return "test"
    return "val" if h % 10 == 5 else "train"

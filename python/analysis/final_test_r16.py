"""Prospective r16 final-test membership, blind metadata, sealing and access gates."""

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from precision_confirmation import PTQ_MATRIX, QAT_MATRIX

SLOTS = ("s01", "s02")
RUNS = (
    [dict(run="pre-control", step=0, duration_ms=0)]
    + [
        dict(
            run=f"step-{s}-repeat-{r}",
            step=s,
            duration_ms={1: 6000, 2: 3000, 3: 2000}[s],
            baseline_samples=2200,
        )
        for r in (1, 2, 3)
        for s in (1, 2, 3)
    ]
    + [dict(run="post-control", step=0, duration_ms=0)]
)
DEVICE_MODELS = ("Float32", "PTQ-W8A8", "QAT-W8A8", "PTQ-W4A4", "QAT-W4A4")
TOKEN = re.compile(r"[0-9a-f]{32}\Z")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def check_freeze(path):
    f = load(path)
    if (
        f.get("purpose") != "r16-final-test"
        or f.get("final_test") is not True
        or f.get("slots") != list(SLOTS)
    ):
        raise ValueError("Prospective two-session final freeze required")
    for name, sha in f["files"].items():
        if digest(Path(name)) != sha:
            raise ValueError("Frozen final-test input changed: " + name)
    expected = {
        "Float32" if (w, a) == (32, 32) else f"PTQ-W{w}A{a}" for w, a in PTQ_MATRIX
    } | {f"QAT-W{w}A{a}" for w, a in QAT_MATRIX}
    if (
        len(f["models"]) != 23
        or {m["id"] for m in f["models"]} != expected
        or f.get("runs") != RUNS
    ):
        raise ValueError("Complete fixed model/run matrix required")
    root = Path(f["root"])
    for m in f["models"]:
        if str(root / m["checkpoint"]) not in f["files"]:
            raise ValueError("Every final checkpoint must be hashed")
    return f


def session_name(slot, attempt):
    if slot not in SLOTS or not 1 <= attempt <= 99:
        raise ValueError("Reserved slot and attempt 1..99 required")
    return f"r16-final-test-{slot}-attempt-{attempt:02}"


def validate_session(f, session):
    m = load(session / "session.json")
    plan = load(session / "plan.json")
    if (
        session.name != session_name(m["slot"], m["attempt"])
        or m.get("purpose") != "r16-final-test"
        or plan.get("purpose") != "r16-final-test"
    ):
        raise ValueError("Old or reassigned session is not a final test")
    if not m.get("no_model_values_accessed") or plan.get("runs") != RUNS:
        raise ValueError("Unopened values and unchanged matrix required")
    if datetime.fromisoformat(m["started_utc"]) <= datetime.fromisoformat(
        f["created_utc"]
    ):
        raise ValueError("Final acquisition must follow its freeze")
    return m


def window_starts(capture):
    """Complete causal output edges from raw ticks alone; never compute model features."""
    m = load(capture / "capture.json")
    if (
        m["issues"]
        or m["near_full_scale_rows"]
        or digest(capture / "acceleration.csv") != m["checksums"]["acceleration.csv"]
    ):
        raise ValueError("Strict complete raw capture required")
    with (capture / "acceleration.csv").open() as stream:
        ticks = [int(r["timestamp_raw_ticks"]) for r in csv.DictReader(stream)]
    if (
        len(ticks) != m["rows"]
        or len(ticks) < 2
        or any((b - a) % 2**32 != 384 for a, b in zip(ticks, ticks[1:]))
    ):
        raise ValueError("Contiguous complete raw ticks required")
    denominator = int(m["timestamp_tick_denominator"])
    first = ticks[0]
    last = first + 384 * (len(ticks) - 1)
    width = 500000 * denominator
    cal_end = first * 50000 + 7000000 * denominator
    start = ((cal_end + width - 1) // width) * 500000 + 1500000
    starts = []
    while (start + 500000) * denominator <= last * 50000:
        starts.append(start)
        start += 500000
    if not starts:
        raise ValueError("Complete causal windows required")
    return starts


def opaque_prediction(text, token):
    """Validate framing/identity/edges; deliberately do not parse any speed value."""
    f = text.split(",")
    if (
        len(f) != 12
        or f[:2] != ["PRED", "v1"]
        or f[2] != token
        or not TOKEN.fullmatch(token)
        or f[6] != "provisional=1"
    ):
        raise ValueError("Prediction metadata identity malformed")
    if any(not v.isascii() or not v.isdecimal() for v in f[3:6]):
        raise ValueError("Unsigned prediction edges required")
    seq, start, end = map(int, f[3:6])
    if (
        seq != int(token[-8:], 16)
        or not 1 <= seq <= 0xFFFFFFFF
        or start % 500000
        or end - start != 500000
    ):
        raise ValueError("Prediction edges/sequence malformed")
    names = [v.split("=", 1)[0] for v in f[7:]]
    if (
        len(names) != len(set(names))
        or set(names) != set(DEVICE_MODELS)
        or any("=" not in v for v in f[7:])
    ):
        raise ValueError("Complete device reference fields required")
    return dict(token=token, start_us=start, end_us=end, sequence=seq)


def pair_paths(base, slot):
    if slot not in SLOTS:
        raise ValueError("Unknown reserved final slot")
    prefix = "r16-final-" + slot
    return {
        k: base / (prefix + "-" + k + "-r01")
        for k in ("seal", "protocol", "video", "qualification", "assessment")
    }


def seal(base, session, freeze, video_path):
    f = check_freeze(freeze)
    meta = validate_session(f, session)
    if load(session / "plan.json").get("freeze_sha256") != digest(freeze):
        raise ValueError("Session collection freeze mismatch")
    if (
        not meta.get("acquisition_complete")
        or [r["run"] for r in meta["runs"]] != [r["run"] for r in RUNS]
        or not all(r["passed"] for r in meta["runs"])
    ):
        raise ValueError("All 11 complete acquisition runs required")
    if digest(video_path) != meta.get("video_sha256"):
        raise ValueError("Reported video checksum mismatch")
    out = pair_paths(base, meta["slot"])["seal"]
    tokens = []
    for entry in RUNS:
        result = load(session / entry["run"] / "capture/result.json")
        tokens.append(result["token"])
        raw = load(session / entry["run"] / "capture/nano/capture.json")
        if raw["session_id"] != "r16-final-test" or datetime.fromisoformat(
            raw["started_at"].replace("Z", "+00:00")
        ) <= datetime.fromisoformat(f["created_utc"]):
            raise ValueError("Old raw capture cannot become a final test")
        if (
            result.get("freeze_sha256") != digest(freeze)
            or raw.get("boot_id") != result["token"]
            or raw.get("issues")
            or raw.get("near_full_scale_rows")
        ):
            raise ValueError("Final raw result identity/quality mismatch")
        for name, sha in raw["checksums"].items():
            file = (session / entry["run"] / "capture/nano" / name).resolve()
            file.relative_to((session / entry["run"] / "capture/nano").resolve())
            if digest(file) != sha:
                raise ValueError("Raw file changed before final seal")
        if not result.get("no_model_values_accessed") or not result.get("passed"):
            raise ValueError("Every capture must preserve unopened values")
    if len(set(tokens)) != 11:
        raise ValueError("Unique raw identities required")
    out.mkdir(exist_ok=False)
    record = dict(
        sealed_utc=stamp(),
        session=session.name,
        slot=meta["slot"],
        session_path=str(session.resolve()),
        freeze_sha256=digest(freeze),
        video_path=str(video_path.resolve()),
        video_sha256=digest(video_path),
        tokens=tokens,
        no_model_values_accessed=True,
        final_test=True,
        session_files_sha256={
            str(p.relative_to(session)): digest(p)
            for p in sorted(session.rglob("*"))
            if p.is_file()
        },
    )
    save(out / "identity-before-reference.json", record)
    return record


def verify_seal(base, slot, freeze):
    f = check_freeze(freeze)
    record = load(pair_paths(base, slot)["seal"] / "identity-before-reference.json")
    session = Path(record["session_path"])
    if (
        record["slot"] != slot
        or record["freeze_sha256"] != digest(freeze)
        or not record["final_test"]
        or not record["no_model_values_accessed"]
    ):
        raise ValueError("Final seal identity mismatch")
    validate_session(f, session)
    if {str(p.relative_to(session)) for p in session.rglob("*") if p.is_file()} != set(
        record["session_files_sha256"]
    ):
        raise ValueError("Sealed final file membership changed")
    for n, h in record["session_files_sha256"].items():
        path = (session / n).resolve()
        path.relative_to(session.resolve())
        if digest(path) != h:
            raise ValueError("Sealed final source changed: " + n)
    if digest(Path(record["video_path"])) != record["video_sha256"]:
        raise ValueError("Sealed final video changed")
    return record


def require_pair(base, freeze):
    records = [verify_seal(base, s, freeze) for s in SLOTS]
    if records[0]["video_sha256"] == records[1]["video_sha256"] or set(
        records[0]["tokens"]
    ) & set(records[1]["tokens"]):
        raise ValueError("Independent final sessions/videos required")
    return records


def stable_video_digest(path):
    """Require unchanged size/mtime and two matching hashes before video binding."""
    before = path.stat()
    first = digest(path)
    middle = path.stat()
    second = digest(path)
    after = path.stat()
    if (
        first != second
        or (before.st_size, before.st_mtime_ns) != (middle.st_size, middle.st_mtime_ns)
        or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
    ):
        raise ValueError(
            "Video is changing; finish copying it before binding. Raw captures are preserved."
        )
    return second

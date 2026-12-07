"""Explicit output-blind session membership recovery. Original attempts stay unchanged."""

from datetime import datetime
from pathlib import Path

from final_test_r16 import RUNS
from final_test_r16 import check_freeze as core_freeze
from final_test_r16 import digest, load, save, stable_video_digest, stamp
from final_test_r16 import verify_seal as core_seal
from final_test_r16 import window_starts

ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / "tests/artifacts/quantization-distance/2026-11-13-session-automation"
REPLACEMENTS = ("step-1-repeat-2", "post-control")
RETAINED = tuple(e["run"] for e in RUNS if e["run"] not in REPLACEMENTS)
DEFAULT_CONTEXT = BASE / "r16-membership-amendment-freeze-r01.json"
SUPPLEMENT = BASE / "r16-s01-supplement-r01"


def file_map(folder):
    return {
        str(p.relative_to(folder)): digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def check_map(folder, expected):
    if file_map(folder) != expected:
        raise ValueError("Source file membership/hash changed: " + str(folder))


def check_context(path=DEFAULT_CONTEXT):
    c = load(path)
    if (
        c.get("purpose") != "output-blind-session1-membership-amendment"
        or c.get("replacement_slots") != list(REPLACEMENTS)
        or c.get("retained_slots") != list(RETAINED)
    ):
        raise ValueError("Exact two-slot output-blind amendment required")
    f = core_freeze(Path(c["core_freeze"]))
    if digest(Path(c["core_freeze"])) != c["core_freeze_sha256"]:
        raise ValueError("Original experiment freeze changed")
    for name, h in c["files"].items():
        if digest(Path(name)) != h:
            raise ValueError("Amendment source changed: " + name)
    identity = load(Path(c["original_identity"]))
    original = Path(c["original_session"])
    check_map(original, identity["session_files_sha256"])
    if digest(Path(identity["reported_video"])) != identity["video_sha256"]:
        raise ValueError("Original video changed")
    q = load(Path(c["completed_ten_quality"]))
    if set(q["qualified"]) != set(RETAINED) - {"pre-control"} or not q["controls"].get(
        "pre-control", {}
    ).get("supported"):
        raise ValueError("Retained source qualification mismatch")
    return c, f


def group_paths(base, slot):
    if slot not in ("s01", "s02"):
        raise ValueError("Unknown group")
    return {
        k: base / f"r16-amended-final-{slot}-{k}-r01"
        for k in ("seal", "view", "video", "qualification", "audit")
    }


def validate_source(folder, entry, context, core):
    parent = load(folder / "result.json")
    r = load(folder / "capture/result.json")
    m = load(folder / "capture/nano/capture.json")
    if (
        not parent.get("passed")
        or not r.get("passed")
        or not r.get("no_model_values_accessed")
        or parent["run"] != entry["run"]
        or parent["step"] != entry["step"]
        or parent["duration_ms"] != entry["duration_ms"]
    ):
        raise ValueError("Complete exact-slot capture required")
    if (
        m["session_id"] != "r16-final-test"
        or m["requested_seconds"] != 60
        or m["issues"]
        or m["near_full_scale_rows"]
        or m["device_status"]["ok"] != 1
        or m["device_status"]["reason"] != "duration"
        or m["boot_id"] != r["token"]
        or r["freeze_sha256"] != context["core_freeze_sha256"]
    ):
        raise ValueError("Strict source terminal/identity invalid")
    for name, h in m["checksums"].items():
        path = (folder / "capture/nano" / name).resolve()
        path.relative_to((folder / "capture/nano").resolve())
        if digest(path) != h:
            raise ValueError("Raw checksum changed")
    starts = window_starts(folder / "capture/nano")
    state = r["end_state"]
    if (
        starts != r["start_us"]
        or r["windows"] != len(starts)
        or r["samples"] != m["rows"]
        or state["phase"] != 4
        or state["fault"]
        or state["token"] != r["token"]
        or state["windows"] != r["windows"]
        or state["samples"] != r["samples"]
        or r.get("host_model_evaluation_performed") is not False
    ):
        raise ValueError("Complete raw/device output metadata required")
    if entry["step"] and parent["motor_completion"]["stop_cause"] != "duration":
        raise ValueError("Expected timed-stop metadata required")
    return dict(
        run=entry["run"],
        folder=str(folder.resolve()),
        token=r["token"],
        started_utc=m["started_at"],
        source_files_sha256=file_map(folder),
        samples=r["samples"],
        windows=r["windows"],
    )


def seal_supplement(session, video, context=DEFAULT_CONTEXT, base=BASE):
    c, f = check_context(context)
    meta = load(session / "session.json")
    if (
        session.resolve() != Path(c["supplement_session"]).resolve()
        or meta.get("purpose") != "session1-two-slot-supplement"
        or not meta.get("acquisition_complete")
        or [x["run"] for x in meta["runs"]] != list(REPLACEMENTS)
        or not all(x["passed"] for x in meta["runs"])
    ):
        raise ValueError("Both complete designated retakes required")
    out = group_paths(base, "s01")["seal"]
    if out.exists():
        raise ValueError("Amended group already sealed; no replacement")
    if not meta["no_model_values_accessed"] or meta["amendment_sha256"] != digest(
        context
    ):
        raise ValueError("Output-blind amendment identity required")
    new_hash = stable_video_digest(video)
    identity = load(Path(c["original_identity"]))
    videos = {
        "original": dict(
            path=identity["reported_video"], sha256=identity["video_sha256"]
        ),
        "supplement": dict(path=str(video.resolve()), sha256=new_hash),
    }
    if videos["original"]["sha256"] == new_hash:
        raise ValueError("A new supplemental source video is required")
    sources = []
    for e in RUNS:
        replacement = e["run"] in REPLACEMENTS
        folder = (
            session / e["run"]
            if replacement
            else Path(c["original_session"]) / e["run"]
        )
        r = validate_source(folder, e, c, f)
        r["video_key"] = "supplement" if replacement else "original"
        if replacement and datetime.fromisoformat(
            r["started_utc"].replace("Z", "+00:00")
        ) <= datetime.fromisoformat(c["created_utc"]):
            raise ValueError("New retakes must follow amendment freeze")
        sources.append(r)
    if len({r["token"] for r in sources}) != 11:
        raise ValueError("Eleven distinct raw capture tokens required")
    meta["reported_video"] = str(video.resolve())
    meta["video_sha256"] = new_hash
    save(session / "session.json", meta)
    record = dict(
        sealed_utc=stamp(),
        purpose="output-blind-amended-final-group",
        slot="s01",
        amendment_sha256=digest(context),
        core_freeze_sha256=c["core_freeze_sha256"],
        videos=videos,
        sources=sources,
        original_whole_session_rule_met=False,
        collection_is_single_continuous_session=False,
        all_eleven_raw_captures_complete=True,
        no_model_values_accessed=True,
        supplement_metadata_sha256=digest(session / "session.json"),
        actual_collection_order=sorted(
            [
                dict(run=r["run"], started_utc=r["started_utc"], folder=r["folder"])
                for r in sources
            ],
            key=lambda x: x["started_utc"],
        ),
    )
    out.mkdir(exist_ok=False)
    save(out / "identity-before-reference.json", record)
    return record


def verify_group_seal(base, slot, context=DEFAULT_CONTEXT):
    c, f = check_context(context)
    if slot == "s02":
        original = core_seal(base, "s02", Path(c["core_freeze"]))
        session = Path(original["session_path"])
        sources = []
        for e in RUNS:
            r = validate_source(session / e["run"], e, c, f)
            r["video_key"] = "original"
            sources.append(r)
        if load(session / "plan.json").get("membership_amendment_sha256") != digest(
            context
        ):
            raise ValueError("Session 2 amendment identity missing")
        return dict(
            slot="s02",
            session=original["session"],
            session_path=str(session),
            videos={
                "original": dict(
                    path=original["video_path"], sha256=original["video_sha256"]
                )
            },
            sources=sources,
            no_model_values_accessed=True,
        )
    record = load(group_paths(base, slot)["seal"] / "identity-before-reference.json")
    if (
        record["purpose"] != "output-blind-amended-final-group"
        or record["slot"] != "s01"
        or record["core_freeze_sha256"] != c["core_freeze_sha256"]
        or record["amendment_sha256"] != digest(context)
        or not record["no_model_values_accessed"]
        or record["original_whole_session_rule_met"] is not False
        or record["collection_is_single_continuous_session"] is not False
        or [r["run"] for r in record["sources"]] != [e["run"] for e in RUNS]
    ):
        raise ValueError("Amended source seal mismatch")
    for entry, r in zip(RUNS, record["sources"]):
        replacement = entry["run"] in REPLACEMENTS
        expected = (
            Path(c["supplement_session"])
            if replacement
            else Path(c["original_session"])
        ) / entry["run"]
        if Path(r["folder"]).resolve() != expected.resolve() or r["video_key"] != (
            "supplement" if replacement else "original"
        ):
            raise ValueError("Sealed source is not its preassigned member")
        check_map(Path(r["folder"]), r["source_files_sha256"])
        fresh = validate_source(expected, entry, c, f)
        if any(fresh[k] != r[k] for k in fresh):
            raise ValueError("Sealed source identity changed")
    if len({r["token"] for r in record["sources"]}) != 11:
        raise ValueError("Unique capture identities required")
    identity = load(Path(c["original_identity"]))
    if record["videos"]["original"] != dict(
        path=identity["reported_video"], sha256=identity["video_sha256"]
    ) or set(record["videos"]) != {"original", "supplement"}:
        raise ValueError("Sealed source video assignment changed")
    if (
        digest(Path(c["supplement_session"]) / "session.json")
        != record["supplement_metadata_sha256"]
    ):
        raise ValueError("Supplement metadata changed")
    for v in record["videos"].values():
        if digest(Path(v["path"])) != v["sha256"]:
            raise ValueError("Sealed video changed")
    return record


def require_pair(base, context=DEFAULT_CONTEXT):
    records = [verify_group_seal(base, s, context) for s in ("s01", "s02")]
    tokens = [r["token"] for g in records for r in g["sources"]]
    videos = [v["sha256"] for g in records for v in g["videos"].values()]
    if len(set(tokens)) != 22 or len(set(videos)) != 3:
        raise ValueError("Distinct capture identities and source videos required")
    return records

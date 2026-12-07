"""Output-blind continuation after the supplement's parked capture reconnected."""

import re
from datetime import datetime
from pathlib import Path

import amended_final_membership as previous
from final_test_r16 import RUNS, digest, load, save, stable_video_digest, stamp
from final_test_r16 import verify_seal as strict_seal

BASE = previous.BASE
DEFAULT_CONTEXT = BASE / "r16-membership-amendment-freeze-r03.json"
ATTEMPT_PREFIX = "r16-s01-parked-attempt-"
SEAL = BASE / "r16-amended-final-s01-seal-r03"


def check_context(path=DEFAULT_CONTEXT):
    c = load(path)
    if (
        c["purpose"] != "output-blind-preflight-restart-continuation"
        or c["replacement_slots"] != list(previous.REPLACEMENTS)
        or c["retained_slots"] != list(previous.RETAINED)
    ):
        raise ValueError("Exact previously approved two-slot membership required")
    if digest(previous.DEFAULT_CONTEXT) != c["previous_context_sha256"]:
        raise ValueError("Previous amendment changed")
    predecessor = BASE / "r16-membership-amendment-freeze-r02.json"
    if digest(predecessor) != c["predecessor_context_sha256"]:
        raise ValueError("Prior continuation changed")
    old, f = previous.check_context()
    if (
        c["core_freeze"] != old["core_freeze"]
        or c["core_freeze_sha256"] != old["core_freeze_sha256"]
    ):
        raise ValueError("Original firmware/model/metric freeze required")
    for name, h in c["files"].items():
        if digest(Path(name)) != h:
            raise ValueError("Continuation source changed: " + name)
    for folder, expected in c["prior_preflight_files_sha256"].items():
        previous.check_map(Path(folder), expected)
    identity = load(Path(c["supplement_identity"]))
    previous.check_map(
        previous.SUPPLEMENT, identity["original_supplement_files_sha256"]
    )
    if (
        digest(Path(identity["video"]["reported_video"]))
        != identity["video"]["video_sha256"]
    ):
        raise ValueError("Supplement video changed")
    quality = load(Path(c["moving_reference_quality"]))
    if (
        not quality["complete_scoped_moving_reference"]
        or set(quality["qualified"]) != {"step-1-repeat-2"}
        or quality["complete_eleven_slot_group_accepted"] is not False
    ):
        raise ValueError("Qualified moving retake and unchanged scope required")
    return c, f


def validate_attempt_path(control):
    control = control.resolve()
    if (
        control.parent != BASE.resolve()
        or not re.fullmatch(ATTEMPT_PREFIX + r"[0-9]{2}", control.name)
        or int(control.name[-2:]) < 1
    ):
        raise ValueError("Reserved numbered parked-attempt directory required")
    return control


def preflight_only_failure(folder):
    """Permit manual restart only when the frozen coordinator never armed capture."""
    if (
        not (folder / "session.json").is_file()
        or not (folder / "post-control/capture/result.json").is_file()
    ):
        return False
    meta = load(folder / "session.json")
    result = load(folder / "post-control/capture/result.json")
    return (
        meta.get("acquisition_complete") is False
        and bool(meta.get("error"))
        and result.get("passed") is False
        and bool(result.get("error"))
        and "token" not in result
        and "nano_preparation" not in result
        and not (folder / "post-control/capture/nano").exists()
    )


def next_attempt():
    if SEAL.exists() or any(
        (BASE / name).exists()
        for name in ("r16-amended-final-s01-seal-r01", "r16-amended-final-s01-seal-r02")
    ):
        raise ValueError("The source group is already sealed; no new capture allowed")
    existing = sorted(BASE.glob(ATTEMPT_PREFIX + "[0-9][0-9]"))
    for folder in existing:
        validate_attempt_path(folder)
        if not preflight_only_failure(folder):
            raise ValueError(
                "Existing attempt reached acquisition or needs review: "
                + str(folder)
                + ". Preserve it; do not repeat a completed/started control."
            )
    number = max([int(p.name[-2:]) for p in existing] or [0]) + 1
    if number > 99:
        raise ValueError("Attempt limit reached")
    return BASE / f"{ATTEMPT_PREFIX}{number:02}"


def selected_sources(c, control):
    return [
        (
            e,
            (
                control / e["run"]
                if e["run"] == "post-control"
                else (
                    previous.SUPPLEMENT / e["run"]
                    if e["run"] == "step-1-repeat-2"
                    else Path(c["original_session"]) / e["run"]
                )
            ),
            (
                "parked-retry"
                if e["run"] == "post-control"
                else (
                    "moving-supplement" if e["run"] == "step-1-repeat-2" else "original"
                )
            ),
        )
        for e in RUNS
    ]


def seal_control(video, control, context=DEFAULT_CONTEXT):
    c, f = check_context(context)
    control = validate_attempt_path(control)
    meta = load(control / "session.json")
    if SEAL.exists():
        raise ValueError("Amended group already sealed; no replacement")
    for folder in BASE.glob(ATTEMPT_PREFIX + "[0-9][0-9]"):
        if folder != control and not preflight_only_failure(folder):
            raise ValueError(
                "Other started/completed acquisition requires review; no source selection"
            )
    if (
        meta.get("purpose") != "session1-parked-only-continuation"
        or not meta.get("acquisition_complete")
        or not meta.get("no_model_values_accessed")
        or meta["amendment_sha256"] != digest(context)
    ):
        raise ValueError("Complete designated parked retake required")
    if meta["runs"] != [dict(run="post-control", passed=True)]:
        raise ValueError("Exactly one successful post-control required")
    identity = load(Path(c["original_identity"]))
    supp = load(Path(c["supplement_identity"]))
    videos = {
        "original": dict(
            path=identity["reported_video"], sha256=identity["video_sha256"]
        ),
        "moving-supplement": dict(
            path=supp["video"]["reported_video"], sha256=supp["video"]["video_sha256"]
        ),
        "parked-retry": dict(
            path=str(video.resolve()), sha256=stable_video_digest(video)
        ),
    }
    if len({v["sha256"] for v in videos.values()}) != 3:
        raise ValueError("Three distinct original source videos required")
    sources = []
    for entry, folder, key in selected_sources(c, control):
        r = previous.validate_source(folder, entry, c, f)
        r["video_key"] = key
        if key == "parked-retry" and datetime.fromisoformat(
            r["started_utc"]
        ) <= datetime.fromisoformat(c["created_utc"]):
            raise ValueError("Parked capture must follow continuation freeze")
        sources.append(r)
    if len({r["token"] for r in sources}) != 11:
        raise ValueError("Eleven distinct source tokens required")
    meta.update(
        reported_video=str(video.resolve()),
        video_sha256=videos["parked-retry"]["sha256"],
    )
    save(control / "session.json", meta)
    record = dict(
        purpose="output-blind-amended-final-group-r03",
        sealed_utc=stamp(),
        slot="s01",
        session="r16-amended-final-s01-r03",
        amendment_sha256=digest(context),
        core_freeze_sha256=c["core_freeze_sha256"],
        videos=videos,
        sources=sources,
        no_model_values_accessed=True,
        original_whole_session_rule_met=False,
        collection_is_single_continuous_session=False,
        all_eleven_raw_captures_complete=True,
        control_session=str(control.resolve()),
        control_metadata_sha256=digest(control / "session.json"),
        preflight_failure_files_sha256={
            str(p): previous.file_map(p)
            for p in sorted(BASE.glob(ATTEMPT_PREFIX + "[0-9][0-9]"))
            if p != control and preflight_only_failure(p)
        },
        actual_collection_order=sorted(
            [
                dict(run=r["run"], started_utc=r["started_utc"], folder=r["folder"])
                for r in sources
            ],
            key=lambda r: r["started_utc"],
        ),
    )
    SEAL.mkdir(exist_ok=False)
    save(SEAL / "identity-before-reference.json", record)
    return record


def verify_group_seal(base, slot, context=DEFAULT_CONTEXT):
    c, f = check_context(context)
    if base.resolve() != BASE.resolve():
        raise ValueError("Reserved artifact base required")
    if slot == "s02":
        r = strict_seal(base, slot, Path(c["core_freeze"]))
        session = Path(r["session_path"])
        if load(session / "plan.json").get("membership_amendment_sha256") != digest(
            context
        ):
            raise ValueError("Session 2 continuation identity required")
        sources = []
        for e in RUNS:
            row = previous.validate_source(session / e["run"], e, c, f)
            row["video_key"] = "original"
            sources.append(row)
        return dict(
            slot=slot,
            session=r["session"],
            session_path=str(session),
            videos={"original": dict(path=r["video_path"], sha256=r["video_sha256"])},
            sources=sources,
            no_model_values_accessed=True,
        )
    if slot != "s01":
        raise ValueError("Unknown group")
    r = load(SEAL / "identity-before-reference.json")
    control = validate_attempt_path(Path(r["control_session"]))
    if (
        r["purpose"] != "output-blind-amended-final-group-r03"
        or r["slot"] != "s01"
        or r["amendment_sha256"] != digest(context)
        or r["core_freeze_sha256"] != c["core_freeze_sha256"]
        or not r["no_model_values_accessed"]
        or r["original_whole_session_rule_met"] is not False
        or r["collection_is_single_continuous_session"] is not False
    ):
        raise ValueError("Amended group identity/scope changed")
    if len(r["sources"]) != 11:
        raise ValueError("Complete eleven-slot group required")
    for (entry, folder, key), stored in zip(selected_sources(c, control), r["sources"]):
        if (
            stored["run"] != entry["run"]
            or Path(stored["folder"]).resolve() != folder.resolve()
            or stored["video_key"] != key
        ):
            raise ValueError("Preassigned source changed")
        previous.check_map(folder, stored["source_files_sha256"])
        fresh = previous.validate_source(folder, entry, c, f)
        if any(stored[k] != fresh[k] for k in fresh):
            raise ValueError("Capture metadata changed")
    if (
        len({row["token"] for row in r["sources"]}) != 11
        or digest(control / "session.json") != r["control_metadata_sha256"]
    ):
        raise ValueError("Capture identity/control metadata changed")
    for folder, expected in r["preflight_failure_files_sha256"].items():
        previous.check_map(validate_attempt_path(Path(folder)), expected)
    original = load(Path(c["original_identity"]))
    supp = load(Path(c["supplement_identity"]))
    expected = {
        "original": dict(
            path=original["reported_video"], sha256=original["video_sha256"]
        ),
        "moving-supplement": dict(
            path=supp["video"]["reported_video"], sha256=supp["video"]["video_sha256"]
        ),
    }
    if set(r["videos"]) != {"original", "moving-supplement", "parked-retry"} or any(
        r["videos"][k] != v for k, v in expected.items()
    ):
        raise ValueError("Source video assignment changed")
    control = load(control / "session.json")
    if r["videos"]["parked-retry"] != dict(
        path=control["reported_video"], sha256=control["video_sha256"]
    ):
        raise ValueError("Parked video identity changed")
    for video in r["videos"].values():
        if digest(Path(video["path"])) != video["sha256"]:
            raise ValueError("Source video changed")
    return r


def require_pair(base, context=DEFAULT_CONTEXT):
    groups = [verify_group_seal(base, slot, context) for slot in ("s01", "s02")]
    if (
        len({s["token"] for g in groups for s in g["sources"]}) != 22
        or len({v["sha256"] for g in groups for v in g["videos"].values()}) != 4
    ):
        raise ValueError("Twenty-two distinct captures and four source videos required")
    return groups

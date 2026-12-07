"""Approved output-blind continuation: keep six s02 captures, collect five fixed slots."""

from datetime import datetime
from pathlib import Path

import amended_final_membership as original_membership
import restartable_parked_membership as first_group
from amended_assessment_gate_r03 import BINDING as PRIOR_BINDING
from amended_assessment_gate_r03 import check_freeze as prior_assessment_freeze
from final_test_r16 import RUNS, digest, load, save, stable_video_digest, stamp

BASE = first_group.BASE
DEFAULT_CONTEXT = BASE / "r16-s02-completion-freeze-r02.json"
CONTINUATION = BASE / "r16-s02-completion-r02"
ORIGINAL = BASE / "r16-final-test-s02-attempt-06"
SEAL = BASE / "r16-amended-final-s02-seal-r05"
RETAINED = RUNS[:6]
REMAINING = RUNS[6:]


def check_context(path=DEFAULT_CONTEXT):
    c = load(path)
    if (
        c["purpose"] != "approved-output-blind-s02-six-plus-five"
        or c["retained_runs"] != RETAINED
        or c["remaining_runs"] != REMAINING
    ):
        raise ValueError("Approved exact six-plus-five membership required")
    if (
        digest(first_group.DEFAULT_CONTEXT) != c["prior_membership_sha256"]
        or digest(PRIOR_BINDING) != c["prior_assessment_binding_sha256"]
    ):
        raise ValueError("Prior study freeze changed")
    f = prior_assessment_freeze(Path(c["core_freeze"]))
    if digest(Path(c["core_freeze"])) != c["core_freeze_sha256"]:
        raise ValueError("Original experiment freeze changed")
    for name, h in c["files"].items():
        if digest(Path(name)) != h:
            raise ValueError("Completion context source changed: " + name)
    identity = load(Path(c["original_identity"]))
    original_membership.check_map(ORIGINAL, identity["original_session_files_sha256"])
    if digest(Path(identity["reported_video"])) != identity["video_sha256"]:
        raise ValueError("Original s02 video changed")
    quality = load(Path(c["retained_reference_quality"]))
    if (
        not quality["complete_scoped_six_reference"]
        or set(quality["qualified"]) != {e["run"] for e in RETAINED if e["step"]}
        or set(quality["controls"]) != {"pre-control"}
        or not quality["original_whole_session_not_accepted"]
    ):
        raise ValueError("Qualified fixed retained-six scope required")
    first_group.verify_group_seal(BASE, "s01")
    return c, f


def selected_sources():
    return [
        (
            e,
            (ORIGINAL if e in RETAINED else CONTINUATION) / e["run"],
            "original" if e in RETAINED else "completion",
        )
        for e in RUNS
    ]


def seal_completion(video, context=DEFAULT_CONTEXT):
    c, f = check_context(context)
    meta = load(CONTINUATION / "session.json")
    if SEAL.exists():
        raise ValueError("Session2 group already sealed; no replacement")
    if (
        meta.get("purpose") != "s02-five-capture-completion"
        or not meta.get("acquisition_complete")
        or not meta.get("no_model_values_accessed")
        or meta["amendment_sha256"] != digest(context)
        or meta["runs"] != [dict(run=e["run"], passed=True) for e in REMAINING]
    ):
        raise ValueError("All five designated captures must complete")
    identity = load(Path(c["original_identity"]))
    videos = {
        "original": dict(
            path=identity["reported_video"], sha256=identity["video_sha256"]
        ),
        "completion": dict(
            path=str(video.resolve()), sha256=stable_video_digest(video)
        ),
    }
    if len({v["sha256"] for v in videos.values()}) != 2:
        raise ValueError("Two distinct s02 source videos required")
    sources = []
    for entry, folder, key in selected_sources():
        r = original_membership.validate_source(folder, entry, c, f)
        r["video_key"] = key
        if key == "completion" and datetime.fromisoformat(
            r["started_utc"]
        ) <= datetime.fromisoformat(c["created_utc"]):
            raise ValueError("New five captures must follow the amendment freeze")
        sources.append(r)
    if len({r["token"] for r in sources}) != 11:
        raise ValueError("Eleven distinct s02 capture tokens required")
    meta.update(
        reported_video=str(video.resolve()), video_sha256=videos["completion"]["sha256"]
    )
    save(CONTINUATION / "session.json", meta)
    record = dict(
        purpose="amended-s02-six-plus-five-group",
        slot="s02",
        session="r16-amended-final-s02-r04",
        sealed_utc=stamp(),
        amendment_sha256=digest(context),
        core_freeze_sha256=c["core_freeze_sha256"],
        videos=videos,
        sources=sources,
        continuation_metadata_sha256=digest(CONTINUATION / "session.json"),
        original_whole_session_rule_met=False,
        collection_is_single_continuous_session=False,
        all_eleven_raw_captures_complete=True,
        no_model_values_accessed=True,
        actual_collection_order=sorted(
            [
                dict(run=r["run"], folder=r["folder"], started_utc=r["started_utc"])
                for r in sources
            ],
            key=lambda r: r["started_utc"],
        ),
    )
    SEAL.mkdir(exist_ok=False)
    save(SEAL / "identity-before-reference.json", record)
    return record


def verify_group_seal(base, slot, context=DEFAULT_CONTEXT):
    if base.resolve() != BASE.resolve():
        raise ValueError("Reserved study artifact base required")
    c, f = check_context(context)
    if slot == "s01":
        return first_group.verify_group_seal(base, slot)
    if slot != "s02":
        raise ValueError("Unknown group")
    r = load(SEAL / "identity-before-reference.json")
    if (
        r["purpose"] != "amended-s02-six-plus-five-group"
        or r["slot"] != "s02"
        or r["amendment_sha256"] != digest(context)
        or r["core_freeze_sha256"] != c["core_freeze_sha256"]
        or not r["no_model_values_accessed"]
        or r["original_whole_session_rule_met"] is not False
        or r["collection_is_single_continuous_session"] is not False
        or len(r["sources"]) != 11
    ):
        raise ValueError("Exact amended s02 group identity/scope required")
    for (entry, folder, key), stored in zip(selected_sources(), r["sources"]):
        if (
            stored["run"] != entry["run"]
            or Path(stored["folder"]).resolve() != folder.resolve()
            or stored["video_key"] != key
        ):
            raise ValueError("Fixed source slot assignment changed")
        original_membership.check_map(folder, stored["source_files_sha256"])
        fresh = original_membership.validate_source(folder, entry, c, f)
        if any(stored[k] != fresh[k] for k in fresh):
            raise ValueError("Source identity changed")
    if (
        len({s["token"] for s in r["sources"]}) != 11
        or digest(CONTINUATION / "session.json") != r["continuation_metadata_sha256"]
    ):
        raise ValueError("Capture identities/continuation metadata changed")
    identity = load(Path(c["original_identity"]))
    meta = load(CONTINUATION / "session.json")
    expected = {
        "original": dict(
            path=identity["reported_video"], sha256=identity["video_sha256"]
        ),
        "completion": dict(path=meta["reported_video"], sha256=meta["video_sha256"]),
    }
    if r["videos"] != expected:
        raise ValueError("Source video assignments changed")
    for v in r["videos"].values():
        if digest(Path(v["path"])) != v["sha256"]:
            raise ValueError("Source video changed")
    return r


def require_pair(base, context=DEFAULT_CONTEXT):
    groups = [verify_group_seal(base, s, context) for s in ("s01", "s02")]
    if (
        len({r["token"] for g in groups for r in g["sources"]}) != 22
        or len({v["sha256"] for g in groups for v in g["videos"].values()}) != 5
    ):
        raise ValueError("Twenty-two distinct sources and five source videos required")
    return groups

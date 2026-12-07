"""Bind predeclared source slots to a disjoint review axis; never open model values."""

import copy
import csv
import math
import subprocess
import sys
from pathlib import Path

from final_test_r16 import RUNS, digest, load, save, stamp
from precision_confirmation import reference_quality
from restartable_parked_membership import BASE, verify_group_seal


def paths(base=BASE):
    return {
        k: base / f"r16-amended-s01-reference-{k}-r01"
        for k in ("video", "native", "audit", "protocol", "view")
    }


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def shifted_tracked(row, key, offset):
    out = dict(
        row,
        source_video_key=key,
        source_pts=row["pts"],
        source_frame_index=row["frame_index"],
        source_video_pts_s=row["video_pts_s"],
    )
    out.update(
        pts=int(row["pts"]) + offset * 60,
        frame_index=int(row["frame_index"]) + offset * 60,
        video_pts_s=float(row["video_pts_s"]) + offset,
    )
    assert (
        int(out["pts"]) - offset * 60 == int(row["pts"])
        and abs(out["video_pts_s"] - offset - float(row["video_pts_s"])) < 1e-9
    )
    return out


def shifted_optical(row, key, offset):
    out = copy.deepcopy(row)
    out.update(
        source_video_key=key,
        index_offset_s=offset,
        source_domain=copy.deepcopy(row["domain"]),
        source_results=copy.deepcopy(row["results"]),
    )
    for name in ("start_s", "end_s", "host_index_start_s", "host_index_end_s"):
        out["domain"][name] += offset
    for result in out["results"].values():
        if "offset_s" not in result:
            raise ValueError("Every fixed optical fit is required")
        result["offset_s"] += offset
    return out


def bind():
    seal = verify_group_seal(BASE, "s01")
    out = paths()
    if any(p.exists() for p in out.values()):
        raise ValueError("Existing reference binding will not be overwritten")
    for p in out.values():
        p.mkdir()
    sources = {
        "original": (
            BASE / "r16-s01-attempt02-completed-ten-video-r01",
            BASE / "r16-s01-attempt02-completed-ten-native-r01",
        ),
        "moving-supplement": (
            BASE / "r16-s01-supplement-moving-video-r01",
            BASE / "r16-s01-supplement-moving-native-r01",
        ),
        "parked-retry": (BASE / "r16-s01-parked-video-r01", None),
    }
    info = {key: load(v / "source-info.json") for key, (v, n) in sources.items()}
    offsets = {"original": 0}
    for before, after in (
        ("original", "moving-supplement"),
        ("moving-supplement", "parked-retry"),
    ):
        offsets[after] = offsets[before] + math.ceil(info[before]["duration_s"]) + 10
    save(
        out["audit"] / "plan-before-binding.json",
        dict(
            created_utc=stamp(),
            seal_sha256=digest(
                BASE / "r16-amended-final-s01-seal-r03/identity-before-reference.json"
            ),
            source_video_offsets_s=offsets,
            axis="Disjoint integer-second indexing axis only; no physical continuity or synchronization claim",
            pixels_resampled=False,
            raw_ticks_changed=False,
            clock_scales_changed=False,
            quality_thresholds_changed=False,
            no_model_values_accessed=True,
        ),
    )
    tracked = []
    optical = []
    native = []
    markers = []
    native_results = []
    counts = {}
    source_hashes = {}
    opt_by_source = {}
    for key, (video, reference) in sources.items():
        source_info = info[key]
        if source_info["sha256"] != seal["videos"][key]["sha256"] or (
            source_info["width"],
            source_info["height"],
            source_info["rate"],
            source_info["time_base"],
        ) != (1920, 1080, "60", "1/60"):
            raise ValueError("Source video profile/identity changed")
        selected = [r for r in seal["sources"] if r["video_key"] == key]
        names = {r["run"] for r in selected}
        review = load(video / "optical-review.json")
        opt_by_source[key] = review
        if (
            not review["all_primary_associate"]
            or not review["all_sensitivities_associate"]
            or any(review["decode"]["decode"].values())
        ):
            raise ValueError("Source optical/decode gate failed")
        for kind, value in review["decode"]["decode"].items():
            counts[kind] = counts.get(kind, 0) + value
        input_tracked = video / "clip-01/tracked-feature-and-led.csv"
        rows = read(input_tracked)
        source_hashes[str(input_tracked)] = digest(input_tracked)
        if any(abs(float(r["video_pts_s"]) - int(r["pts"]) / 60) > 1e-8 for r in rows):
            raise ValueError("Native 60 fps PTS convention changed")
        tracked.extend(shifted_tracked(r, key, offsets[key]) for r in rows)
        for member in selected:
            matches = [r for r in review["runs"] if r["run"] == member["run"]]
            if (
                len(matches) != 1
                or not matches[0]["full_visibility"]
                or Path(matches[0]["domain"]["capture_path"]).resolve()
                != (Path(member["folder"]) / "capture/nano").resolve()
            ):
                raise ValueError("Exact source-slot visibility/binding required")
            optical.append(shifted_optical(matches[0], key, offsets[key]))
        source_hashes[str(video / "optical-review.json")] = digest(
            video / "optical-review.json"
        )
        if reference:
            replay = load(reference / "independent-native-replay.json")
            if (
                not replay["all_logged_marker_warps_and_mapped_positions_reproduced"]
                or not replay["per_run_source_pts_consecutive"]
            ):
                raise ValueError("Source native independent replay required")
            for r in read(reference / "native-reference.csv"):
                if r["run"] in names:
                    native.append(
                        dict(
                            r,
                            pts=int(r["pts"]) + offsets[key] * 60,
                            source_video_key=key,
                            source_pts=r["pts"],
                        )
                    )
            for line in (reference / "native-markers.jsonl").read_text().splitlines():
                import json

                r = json.loads(line)
                if r["run"] in names:
                    markers.append(
                        dict(
                            r,
                            pts=int(r["pts"]) + offsets[key] * 60,
                            source_video_key=key,
                            source_pts=r["pts"],
                        )
                    )
            native_results.extend(
                dict(r, source_video_key=key, amended_evaluation_member=True)
                for r in load(reference / "native-reference-review.json")["runs"]
                if r["run"] in names
            )
            for name in (
                "native-reference.csv",
                "native-markers.jsonl",
                "native-reference-review.json",
                "independent-native-replay.json",
            ):
                source_hashes[str(reference / name)] = digest(reference / name)
    if (
        len(optical) != 11
        or {r["run"] for r in optical} != {e["run"] for e in RUNS}
        or len(native_results) != 9
    ):
        raise ValueError("Exact complete amended reference matrix required")
    if any(
        b["pts"] <= a["pts"] or b["video_pts_s"] <= a["video_pts_s"]
        for a, b in zip(tracked, tracked[1:])
    ):
        raise ValueError("Source index intervals overlap or are unordered")
    if len(native) != len(markers):
        raise ValueError("Native marker membership mismatch")
    clip = out["video"] / "clip-01"
    clip.mkdir()
    write_csv(clip / "tracked-feature-and-led.csv", tracked)
    write_csv(out["native"] / "native-reference.csv", native)
    import json

    with (out["native"] / "native-markers.jsonl").open("x") as stream:
        for r in markers:
            stream.write(json.dumps(r) + "\n")
    save(
        out["video"] / "optical-review.json",
        dict(
            source=dict(
                original_sources=info, index_offsets_s=offsets, virtual_axis_only=True
            ),
            decode=dict(decode=counts, frames=len(tracked)),
            runs=optical,
            all_primary_associate=True,
            all_sensitivities_associate=True,
        ),
    )
    save(
        out["native"] / "native-reference-review.json",
        dict(
            runs=native_results,
            frames=len(native),
            membership_amended=True,
            no_model_metrics=True,
        ),
    )
    for row in seal["sources"]:
        (out["view"] / row["run"]).symlink_to(
            Path(row["folder"]), target_is_directory=True
        )
    # Exact frozen independent replay, with path substitutions only; it ignores provenance columns.
    source = BASE / "r08-precision-protocol-r02/independent-native-replay.py"
    text = source.read_text()
    changes = [
        ("r08-precision-qualification-r02", out["native"].name),
        ("r08-precision-video-r02", out["video"].name),
    ]
    for old, new in changes:
        text = text.replace(old, new)
    back = text
    for old, new in reversed(changes):
        back = back.replace(new, old)
    assert back == source.read_text()
    target = out["protocol"] / "independent-native-replay.py"
    target.write_text(text)
    save(
        out["protocol"] / "transformation-ledger.json",
        dict(
            source=str(source),
            source_sha256=digest(source),
            target_sha256=digest(target),
            reversible_substitutions=changes,
            algorithm_or_threshold_changed=False,
        ),
    )
    with (out["audit"] / "independent-native-replay.log").open("x") as log:
        subprocess.run(
            [sys.executable, str(target)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    q = reference_quality(out["native"], out["video"])
    q.update(
        membership_amended=True,
        original_whole_session_rule_met=False,
        no_model_values_accessed=True,
    )
    save(out["audit"] / "reference-decisions-before-predictions.json", q)
    if not q["complete_reference_matrix"]:
        raise ValueError(
            "Complete unchanged reference gate failed; no model values opened"
        )
    for name, h in source_hashes.items():
        if digest(Path(name)) != h:
            raise ValueError("Input reference changed during binding")
    verify_group_seal(BASE, "s01")
    save(
        out["audit"] / "binding-identities.json",
        dict(
            source_files_sha256=source_hashes,
            derived_files_sha256={
                str(p): digest(p)
                for k in ("video", "native", "protocol")
                for p in sorted(out[k].rglob("*"))
                if p.is_file()
            },
            no_model_values_accessed=True,
        ),
    )
    save(
        out["audit"] / "result.json",
        dict(
            reference_complete=True,
            native_frames=len(native),
            moving=len(q["qualified"]),
            controls=len(q["controls"]),
            amended_group=True,
            original_whole_session_rule_met=False,
            no_model_values_accessed=True,
        ),
    )
    return q


if __name__ == "__main__":
    print(bind()["complete_reference_matrix"])

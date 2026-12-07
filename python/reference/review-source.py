import ast
import copy
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import av
import numpy as np

root = Path("/mnt/brickscout")
base = root / "tests/artifacts/quantization-distance/2026-11-13-session-automation"
out = base / "r16-s02-completion-video-r02"
folder = out / "clip-01"
project = (
    root
    / "classes/ECE-508-DL1 Fall 2026 - Internet of Things /Project/quanitization-effects-on-distance-estimation"
)
analysis = project / "analysis"
sys.path.insert(0, str(analysis))
from align_optical_sync import fit_alignment

load = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


info = load(folder / "source-info.json")
domains = load(folder / "domains-before-fit.json")
frozenplan = load(base / "r08-precision-protocol-r01/video-review-plan.json")
helper = root / frozenplan["F01_detector"]["source"]
assert sha(helper) == frozenplan["F01_detector"]["sha256"]
ns = {}
exec(helper.read_text(), ns)
frozen = base / "selected-optical-followup-01/selected-hysteresis-source.py"
assert sha(frozen) == frozenplan["selected_source_sha256"]
tree = ast.parse(frozen.read_text())
loop = next(
    n
    for n in ast.walk(tree)
    if isinstance(n, ast.For)
    and isinstance(n.target, ast.Tuple)
    and [x.id for x in n.target.elts] == ["i", "value"]
)
frozencode = compile(ast.Module(body=[loop], type_ignores=[]), str(frozen), "exec")
selection = {
    "date_utc": datetime.now(timezone.utc).isoformat(),
    "prospective_plan_sha256": sha(
        base / "r08-precision-protocol-r01/video-review-plan.json"
    ),
    "domain_plan": [{"clip": 1, "domains": domains, "source": info}],
    "initial_feature_seed_x_px": {"stationary": 995, "motion": 265},
    "seed_basis": "Appearance-only baseline contact review: stationary x995, motion x265; reset seed per host-indexed domain before optical fit",
    "primary_LED_method": "hysteresis_normalized_v0.1",
    "primary_rise_fall": [0.75, 0.35],
    "sensitivity_rise_fall": frozenplan["sensitivity_rise_fall"],
    "photometry": frozenplan["photometry"],
    "all_source_frames_retained": True,
    "map_refitted": False,
    "distance_labels_accepted": False,
}
write(out / "plan-before-decode-and-fit.json", selection)
shutil.copy2(helper, out / "frozen-feature-decoder-r02.py")
shutil.copy2(frozen, out / "selected-hysteresis-source.py")
shutil.copy2(__file__, out / "review-source.py")
shutil.copy2(analysis / "align_optical_sync.py", out / "align_optical_sync.py")
previous = 995
active_domain = None
records = []
counts = {"decode_errors": 0, "corrupt_packets": 0, "corrupt_video_frames": 0}
began = time.monotonic()
last_saved = -1
with av.open(info["archived_path"]) as c:
    c.streams.video[0].thread_type = "AUTO"
    for packet in c.demux():
        counts["corrupt_packets"] += int(packet.is_corrupt)
        try:
            frames = packet.decode()
        except av.FFmpegError:
            counts["decode_errors"] += 1
            continue
        for frame in frames:
            if packet.stream.type != "video":
                continue
            i = len(records)
            t = float(frame.pts * frame.time_base)
            domain_now = next(
                (d["run"] for d in domains if d["start_s"] <= t <= d["end_s"]), None
            )
            if domain_now != active_domain:
                previous = 995 if domain_now in ("pre-control", "post-control") else 265
                active_domain = domain_now
            rgb = frame.to_ndarray(format="rgb24")
            a = rgb[445:541]
            x, y, previous, tracking_status = ns["extract_with_status"](a, previous)
            score = None
            if x is not None:
                cx, cy = int(round(x)), int(round(y - 445))
                z = a[cy + 1 : cy + 10, cx - 38 : cx - 25, :2]
                if z.shape == (9, 13, 2):
                    score = float(np.sort(z.min(axis=2).ravel())[-6:].mean())
            counts["corrupt_video_frames"] += int(frame.is_corrupt)
            records.append(
                {
                    "frame_index": i,
                    "pts": int(frame.pts),
                    "video_pts_s": t,
                    "F01_x_px": x,
                    "F01_y_px": y,
                    "led_score": score,
                    "corrupt": int(frame.is_corrupt),
                    "tracking_status": tracking_status,
                }
            )
            if int(t) // 10 > last_saved and x is not None:
                last_saved = int(t) // 10
                frame.to_image().crop(
                    (max(0, int(x) - 85), 445, min(1920, int(x) + 65), 541)
                ).save(folder / f"board-{int(t):04d}.png")
            if i % 3600 == 0:
                print(
                    "frame",
                    i,
                    "elapsed",
                    round(time.monotonic() - began, 1),
                    flush=True,
                )
with (folder / "tracked-feature-and-led.csv").open("x", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
allpts = np.array([r["pts"] for r in records])
u, nn = np.unique(np.diff(allpts), return_counts=True)
decode = {
    "frames": len(records),
    "first_last_pts": [int(allpts[0]), int(allpts[-1])],
    "time_base": info["time_base"],
    "pts_delta_counts": {str(int(k)): int(v) for k, v in zip(u, nn)},
    "decode": counts,
    "feature_missing_frames": sum(r["F01_x_px"] is None for r in records),
    "led_missing_frames": sum(r["led_score"] is None for r in records),
    "full_frame_repeats_checked": False,
    "source_sha256": info["sha256"],
    "elapsed_s": time.monotonic() - began,
}
write(folder / "decode-review.json", decode)
print(json.dumps(decode), flush=True)
results = []
for domain in domains:
    d = folder / domain["run"]
    d.mkdir()
    selected = [
        r
        for r in records
        if domain["host_index_start_s"]
        <= r["video_pts_s"]
        <= domain["host_index_end_s"]
    ]
    t = np.array([r["video_pts_s"] for r in selected])
    x = np.array(
        [r["F01_x_px"] if r["F01_x_px"] is not None else np.nan for r in selected]
    )
    v = np.array(
        [r["led_score"] if r["led_score"] is not None else np.nan for r in selected]
    )
    pts = np.array([r["pts"] for r in selected])
    b = domain["host_index_start_s"]
    windows = [(t >= b) & (t <= b + 18), (t >= b + 32) & (t <= b + 58)]
    anchors = [float(np.nanmedian(x[w])) for w in windows]
    off = [float(np.nanpercentile(v[w], 20)) for w in windows]
    on = [float(np.nanpercentile(v[w], 97)) for w in windows]
    assert domain["run"] in ("pre-control", "post-control") or anchors[1] > anchors[0]
    score = (
        (v - float(np.mean(off))) / (float(np.mean(on)) - float(np.mean(off)))
        if domain["run"] in ("pre-control", "post-control")
        else (v - np.interp(x, anchors, off))
        / (np.interp(x, anchors, on) - np.interp(x, anchors, off))
    )
    photo = {
        "domain": domain,
        "anchor_x_px": anchors,
        "off_p20": off,
        "on_p97": on,
        "selected_LED_method": "hysteresis_normalized_v0.1",
        "primary_rise_fall": [0.75, 0.35],
        "pairs": selection["sensitivity_rise_fall"],
        "selected_before_fit": True,
        "original_source_pts_retained": True,
    }
    write(d / "photometry-before-fit.json", photo)
    with (d / "led-score-per-frame.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "source_frame_index",
                "source_pts_s",
                "F01_x_px",
                "raw_score",
                "normalized_score",
            ]
        )
        w.writerows(zip([r["frame_index"] for r in selected], t, x, v, score))
    pairs = {}
    cap = Path(domain["capture_path"])
    manifest = load(cap / "capture.json")
    assert sha(cap / "optical-sync.csv") == manifest["checksums"]["optical-sync.csv"]
    sensor = read(cap / "optical-sync.csv")
    for rise, fall in selection["sensitivity_rise_fall"]:
        scope = dict(
            np=np,
            score=score,
            t=t,
            pts=pts,
            rise=rise,
            fall=fall,
            state=None,
            events=[],
            initial=None,
        )
        exec(frozencode, scope)
        events = scope["events"]
        key = f"{rise:.2f}-{fall:.2f}"
        for e in events:
            k = e["first_new_state_frame_index"]
            assert (
                pts[k] == pts[k - 1] + 1
                and selected[k]["frame_index"] == selected[k - 1]["frame_index"] + 1
            )
            e["previous_source_frame_index"] = selected[k - 1]["frame_index"]
            e["first_new_state_source_frame_index"] = selected[k]["frame_index"]
        path = d / f"video-led-events-{key}.csv"
        fields = [
            "event_sequence",
            "level",
            "previous_frame_pts_s",
            "first_new_state_frame_pts_s",
            "previous_frame_index",
            "first_new_state_frame_index",
            "rise_threshold",
            "fall_threshold",
            "previous_source_frame_index",
            "first_new_state_source_frame_index",
        ]
        with path.open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(events)
        r = {
            "event_count": len(events),
            "initial_level": scope["initial"],
            "final_level": scope["state"],
            "missing_score_frames": int((~np.isfinite(score)).sum()),
            "native_pts_gaps": int((np.diff(pts) != 1).sum()),
            "exact_frozen_source_loop_used": True,
        }
        if (
            len(events) == len(sensor)
            and scope["initial"] == 0
            and scope["state"] == 0
            and all(int(a["level"]) == int(b["level"]) for a, b in zip(sensor, events))
        ):
            cmd = [
                sys.executable,
                str(analysis / "align_optical_sync.py"),
                "--sensor-events",
                str(cap / "optical-sync.csv"),
                "--video-events",
                str(path),
                "--capture-manifest",
                str(cap / "capture.json"),
                "--out",
                str(d / f"alignment-{key}"),
            ]
            z = subprocess.run(cmd, capture_output=True, text=True)
            (d / f"alignment-{key}.log").write_text(z.stdout + z.stderr)
            assert z.returncode == 0, z.stderr
            fit = load(d / f"alignment-{key}/alignment.json")
            replay = fit_alignment(
                sensor,
                read(path),
                manifest["timestamp_tick_numerator_us"],
                manifest["timestamp_tick_denominator"],
            )
            for k in [
                "offset_s",
                "scale",
                "check_rms_residual_s",
                "check_max_abs_residual_s",
                "valid_sensor_observation_interval_s",
            ]:
                assert fit[k] == replay[k]
                r[k] = fit[k]
            changed = copy.deepcopy(events)
            for k in fit["check_event_sequences"]:
                for f in ["previous_frame_pts_s", "first_new_state_frame_pts_s"]:
                    changed[k][f] += 1e-5
            altered = fit_alignment(
                sensor,
                changed,
                manifest["timestamp_tick_numerator_us"],
                manifest["timestamp_tick_denominator"],
            )
            assert (fit["offset_s"], fit["scale"]) == (
                altered["offset_s"],
                altered["scale"],
            )
            r.update(
                fit_edges=len(fit["fit_event_sequences"]),
                withheld_edges=len(fit["check_event_sequences"]),
                exact_fit_replay=True,
                withheld_perturbation_preserves_fit=True,
            )
        else:
            r["status"] = "No fit; observed extraction retained without repair"
        pairs[key] = r
    # Preserve legacy fixed outputs as secondary diagnostics, never choose a new primary.
    legacy = {}
    for q in [0.65, 0.75, 0.85]:
        high = score > q
        finite = np.isfinite(score)
        ii = (
            np.flatnonzero(
                (high[1:] != high[:-1]) & finite[1:] & finite[:-1] & (np.diff(pts) == 1)
            )
            + 1
        )
        rows = [
            {
                "event_sequence": i,
                "level": int(high[k]),
                "previous_frame_pts_s": float(t[k - 1]),
                "first_new_state_frame_pts_s": float(t[k]),
                "previous_source_frame_index": selected[k - 1]["frame_index"],
                "first_new_state_source_frame_index": selected[k]["frame_index"],
            }
            for i, k in enumerate(ii)
        ]
        with (d / f"legacy-video-led-events-{q}.csv").open("x", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "event_sequence",
                    "level",
                    "previous_frame_pts_s",
                    "first_new_state_frame_pts_s",
                    "previous_source_frame_index",
                    "first_new_state_source_frame_index",
                ],
            )
            w.writeheader()
            w.writerows(rows)
        legacy[str(q)] = {"count": len(rows), "secondary_only": True}
    result = {
        "run": domain["run"],
        "source_sha256": info["sha256"],
        "domain": domain,
        "results": pairs,
        "legacy": legacy,
        "full_visibility": bool(np.isfinite(score).all() and (np.diff(pts) == 1).all()),
        "visibility_scope": "Actual manifest capture bounds; padded records retained separately",
        "distance_labels_accepted": False,
        "complete_physical_timing_uncertainty_accepted": False,
    }
    write(d / "paired-optical-review.json", result)
    results.append(result)
    print(domain["run"], json.dumps(pairs), flush=True)
write(
    out / "optical-review.json",
    {
        "source": info,
        "decode": decode,
        "runs": results,
        "all_primary_associate": all(
            "offset_s" in r["results"]["0.75-0.35"] for r in results
        ),
        "all_sensitivities_associate": all(
            "offset_s" in p for r in results for p in r["results"].values()
        ),
        "source_registration_review_pending": True,
        "distance_labels_accepted": False,
        "no_hardware_commands_sent": True,
    },
)

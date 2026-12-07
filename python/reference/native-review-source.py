import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image

root = Path("/mnt/brickscout")
base = root / "tests/artifacts/quantization-distance/2026-11-13-session-automation"
review = base / "r16-s02-completion-video-r02"
out = base / "r16-s02-completion-native-r02"
project = (
    root
    / "classes/ECE-508-DL1 Fall 2026 - Internet of Things /Project/quanitization-effects-on-distance-estimation"
)
sys.path.insert(0, str(project / "analysis"))
from calibrate_plane_cubic import apply_correction
from reference_geometry_anchor import AnchoredNativeMarkers
from reference_geometry_warp import fit_warp, transform

model = json.loads(
    (base / "motion-video-review-03/frozen-current-map.json").read_text()
)
ref = np.asarray(
    Image.open(
        base.parent / "2026-11-12-phase02/train-r02-reference-01/frame-00000.png"
    ).convert("RGB")
)
fitids = model["baseline"]["fit_ids"]
checkids = model["baseline"]["check_ids"]
anchor = np.asarray(
    Image.open(review / "stationary-anchor-baseline.png").convert("RGB")
)
tracker = AnchoredNativeMarkers(ref, model["observations"], anchor, fitids, checkids)
opt = json.loads((review / "optical-review.json").read_text())
clocks = {
    r["run"]: r["results"]["0.75-0.35"]
    for r in opt["runs"]
    if r["run"].startswith("step-")
}
with (review / "clip-01/tracked-feature-and-led.csv").open() as f:
    original = list(csv.DictReader(f))
targets = {}
for row in original:
    t = float(row["video_pts_s"])
    for name, clock in clocks.items():
        sensor = (t - clock["offset_s"]) / clock["scale"]
        if 5 <= sensor <= 55:
            targets[int(row["pts"])] = dict(
                run=name,
                sensor_s=sensor,
                xy=[float(row["F01_x_px"]), float(row["F01_y_px"])],
            )
(out / "native-plan-before-reference-review.json").write_text(
    json.dumps(
        dict(
            scope="Complete native 5..55s reference assessment for all nine reserved confirmation journeys before any new scoring",
            target_frames=len(targets),
            source_video_sha256=opt["source"]["sha256"],
            guard="ADR016 stationary anchor search; ADR012 fixed fit/check and map unchanged; no interpolation or replacement of unsupported frames",
            distance_labels_accepted=False,
            no_model_metrics=True,
        ),
        indent=2,
    )
    + "\n"
)
shutil.copy2(__file__, out / "native-review-source.py")
fields = [
    "run",
    "pts",
    "sensor_s",
    "supported",
    "mapped_x_m",
    "corrected_x_px",
    "corrected_y_px",
    "failure",
    "max_supported_check_residual_px",
    "unsupported_checks",
]
rows = []
began = time.monotonic()
seen = set()
with (out / "native-reference.csv").open("x", newline="") as stream, (
    out / "native-markers.jsonl"
).open("x") as markers:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    with av.open(opt["source"]["archived_path"]) as c:
        c.streams.video[0].thread_type = "AUTO"
        for frame in c.decode(video=0):
            pts = int(frame.pts)
            if pts > max(targets):
                break
            if pts not in targets:
                continue
            seen.add(pts)
            target = targets[pts]
            observed = tracker.measure(frame.to_ndarray(format="rgb24"))
            markers.write(
                json.dumps(dict(pts=pts, run=target["run"], observations=observed))
                + "\n"
            )
            row = dict(
                run=target["run"], pts=pts, sensor_s=target["sensor_s"], supported=False
            )
            try:
                warp = fit_warp(observed, fitids, checkids)
                xy = transform(warp, np.array([target["xy"]]))
                mapped = apply_correction(model, xy)
                row.update(
                    supported=True,
                    mapped_x_m=float(mapped[0, 0]),
                    corrected_x_px=float(xy[0, 0]),
                    corrected_y_px=float(xy[0, 1]),
                    max_supported_check_residual_px=max(
                        abs(np.array(q["residual_xy_px"])).max()
                        for q in warp["checks"]
                        if q["input_supported"]
                    ),
                    unsupported_checks=sum(
                        not q["input_supported"] for q in warp["checks"]
                    ),
                )
            except ValueError as error:
                row["failure"] = str(error)
            writer.writerow(row)
            rows.append(row)
            if len(rows) % 600 == 0:
                stream.flush()
                markers.flush()
                print(
                    len(rows),
                    "/",
                    len(targets),
                    "frames",
                    round(time.monotonic() - began, 1),
                    "s",
                    flush=True,
                )
assert seen == set(targets)
results = []
for name in clocks:
    selected = [r for r in rows if r["run"] == name]
    bad = [r for r in selected if not r["supported"]]
    record = dict(
        run=name,
        frames=len(selected),
        unsupported_frames=len(bad),
        failures=bad[:8],
        full_5_55s_native_reference_supported=not bad,
        physical_reference_certified=False,
        final_test_member=False,
    )
    if not bad:
        poses = []
        for a, b in [(8, 12), (48, 52)]:
            h = [r for r in selected if a <= r["sensor_s"] <= b]
            poses.append(
                np.median(
                    [[r["corrected_x_px"], r["corrected_y_px"]] for r in h], axis=0
                )
            )
        D = float(
            np.median([r["mapped_x_m"] for r in selected if 48 <= r["sensor_s"] <= 52])
            - np.median([r["mapped_x_m"] for r in selected if 8 <= r["sensor_s"] <= 12])
        )
        a = [r["mapped_x_m"] for r in selected if 5 <= r["sensor_s"] <= 15]
        z = [r["mapped_x_m"] for r in selected if 45 <= r["sensor_s"] <= 55]
        lo = min(z) - max(a)
        hi = max(z) - min(a)
        sensitivity = max(abs(lo - D), abs(hi - D))
        extra = []
        for pose in poses:
            q = np.array([pose])
            center = float(apply_correction(model, q)[0, 0])
            extra.append(
                float(
                    abs(
                        apply_correction(
                            model, q + np.array([[-2, -2], [-2, 2], [2, -2], [2, 2]])
                        )[:, 0]
                        - center
                    ).max()
                )
            )
        budget = 0.018 + abs(D) * (6 / 2044 + 0.75 / 1310) + sensitivity + sum(extra)
        record.update(
            corrected_displacement_m=D,
            corrected_neighborhood_displacement_range_m=[lo, hi],
            parked_selection_scenario_m=sensitivity,
            registration_scenario_per_endpoint_m=extra,
            total_conditional_reference_scenario_m=budget,
            D_over30_m=abs(D) / 30,
            conditional_reference_allocation_passed=bool(budget <= abs(D) / 30),
            accuracy_score_assigned=False,
        )
    results.append(record)
(out / "native-reference-review.json").write_text(
    json.dumps(
        dict(
            runs=results,
            frames=len(rows),
            elapsed_s=time.monotonic() - began,
            no_hardware_commands_sent=True,
        ),
        indent=2,
    )
    + "\n"
)
print(json.dumps(results, indent=2))

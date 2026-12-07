import csv
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

root = Path("/mnt/brickscout")
video = (
    root
    / "tests/artifacts/quantization-distance/2026-11-08-phase01/development-training-01/setting-03-pass-06-video"
)
out = video / "hysteresis-review-01"
out.mkdir()
capture = video.parent / "setting-03-pass-06"
analysis = (
    root
    / "classes/ECE-508-DL1 Fall 2026 - Internet of Things /Project/quanitization-effects-on-distance-estimation/analysis"
)
plan = {
    "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    "revision": "hysteresis_normalized_v0.1",
    "development_trigger": "Inherited 0.75 threshold chatters twice within post-motion on-pulses, producing 76 rather than 72 transitions.",
    "selection_status": "selected algorithm and thresholds unchanged; per-run development check",
    "input": "unchanged inherited normalized per-frame emitter score; no change to normalization, feature, source frames or sensor events",
    "primary_rise_fall": [0.75, 0.35],
    "sensitivity_rise_fall": [[0.70, 0.30], [0.75, 0.35], [0.80, 0.40]],
    "state_rule": "Initially LOW only if first score <=fall; HIGH only if >=rise; otherwise unknown. LOW->HIGH on score >=rise; HIGH->LOW on score <=fall; intermediate scores retain state. No duration filter, event deletion, pulse template or sensor-event count is used to extract transitions.",
    "gap_rule": "Unknown state across non-finite scores or nonadjacent PTS; do not fabricate an edge across a gap.",
    "fit_plan": "if all extracted alternating events match recorded identity/count/levels, first/last six fit and middle sixty withheld; otherwise preserve no-fit output",
    "adoption": "must prospectively validate unchanged algorithm on a fresh capture before treating as selected development method",
    "phase_gate_passed": False,
}
(out / "plan-before-extraction.json").write_text(json.dumps(plan, indent=2) + "\n")
with (video / "led-score-per-frame.csv").open() as f:
    rows = list(csv.DictReader(f))
with (video / "video-frames.csv").open() as f:
    frames = list(csv.DictReader(f))
score = np.array([float(r["normalized_score"]) for r in rows])
t = np.array([float(r["video_pts_s"]) for r in rows])
pts = np.array([int(r["pts"]) for r in frames])
results = {}
for rise, fall in plan["sensitivity_rise_fall"]:
    state = None
    events = []
    initial = None
    for i, value in enumerate(score):
        if not np.isfinite(value) or (i and pts[i] != pts[i - 1] + 1):
            state = None
            continue
        if state is None:
            state = 0 if value <= fall else 1 if value >= rise else None
            if i == 0:
                initial = state
            continue
        new = (
            1
            if state == 0 and value >= rise
            else 0 if state == 1 and value <= fall else state
        )
        if new != state:
            events.append(
                {
                    "event_sequence": len(events),
                    "level": new,
                    "previous_frame_pts_s": float(t[i - 1]),
                    "first_new_state_frame_pts_s": float(t[i]),
                    "previous_frame_index": i - 1,
                    "first_new_state_frame_index": i,
                    "rise_threshold": rise,
                    "fall_threshold": fall,
                }
            )
            state = new
    key = f"{rise:.2f}-{fall:.2f}"
    path = out / f"video-led-events-{key}.csv"
    with path.open("x", newline="") as f:
        fields = [
            "event_sequence",
            "level",
            "previous_frame_pts_s",
            "first_new_state_frame_pts_s",
            "previous_frame_index",
            "first_new_state_frame_index",
            "rise_threshold",
            "fall_threshold",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(events)
    result = {
        "event_count": len(events),
        "initial_level": initial,
        "final_level": state,
    }
    if len(events) == 72 and initial == 0 and state == 0:
        cmd = [
            sys.executable,
            str(analysis / "align_optical_sync.py"),
            "--sensor-events",
            str(capture / "optical-sync.csv"),
            "--video-events",
            str(path),
            "--capture-manifest",
            str(capture / "capture.json"),
            "--out",
            str(out / f"alignment-{key}"),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        (out / f"alignment-{key}.log").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise RuntimeError(r.stderr)
        fit = json.loads((out / f"alignment-{key}/alignment.json").read_text())
        result.update(
            {
                k: fit[k]
                for k in [
                    "offset_s",
                    "scale",
                    "check_rms_residual_s",
                    "check_max_abs_residual_s",
                    "valid_sensor_observation_interval_s",
                ]
            }
        )
    else:
        result["status"] = "no fit; all transitions preserved"
    results[key] = result
(out / "candidate-review.json").write_text(
    json.dumps(
        {
            "revision": plan["revision"],
            "primary": "0.75-0.35",
            "results": results,
            "fresh_validation_completed": all(
                x["event_count"] == 72 and "check_rms_residual_s" in x
                for x in results.values()
            ),
            "inherited_outputs_preserved": True,
            "reference_labels_accepted": False,
            "phase_gate_passed": False,
        },
        indent=2,
    )
    + "\n"
)
shutil.copy2(__file__, out / "candidate-source.py")
shutil.copy2(analysis / "align_optical_sync.py", out / "align_optical_sync.py")
print(json.dumps(results, indent=2))

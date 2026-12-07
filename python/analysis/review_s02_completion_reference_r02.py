import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import av
from PIL import Image, ImageDraw

root = Path("/mnt/brickscout")
b = root / "tests/artifacts/quantization-distance/2026-11-13-session-automation"
project = (
    root
    / "classes/ECE-508-DL1 Fall 2026 - Internet of Things /Project/quanitization-effects-on-distance-estimation"
)
sys.path.insert(0, str(project / "analysis"))
from final_test_r16 import RUNS, check_freeze, digest, load, save, stamp
from s02_completion_membership_r02 import verify_group_seal

seal = verify_group_seal(b, "s02")
from precision_confirmation import capture_rows, read, reference_quality

protocol = b / "r16-s02-completion-reference-protocol-r02"
protocol.mkdir(exist_ok=False)
out = b / "r16-s02-completion-video-r02"
qualification = b / "r16-s02-completion-native-r02"
audit = b / "r16-s02-completion-reference-audit-r02"
out.mkdir(exist_ok=False)
audit.mkdir(exist_ok=False)
source = b / "r08-precision-protocol-r02"
session = b / "r16-s02-completion-r02"
video = Path(seal["videos"]["completion"]["path"])
identity = dict(reported_video=str(video), video_sha256=digest(video))
RUNS = RUNS[6:]
save(
    audit / "source-identity-before-review.json",
    dict(
        created_utc=stamp(),
        video=identity,
        completion_session_files_sha256={
            str(x.relative_to(session)): digest(x)
            for x in sorted(session.rglob("*"))
            if x.is_file()
        },
        no_model_prediction_values_accessed=True,
        original_attempt06_still_incomplete=True,
    ),
)
with av.open(str(video)) as c:
    s = c.streams.video[0]
    info = dict(
        path=str(video),
        archived_path=str(video),
        sha256=identity["video_sha256"],
        bytes=video.stat().st_size,
        width=s.width,
        height=s.height,
        rate=str(s.average_rate),
        frames=s.frames,
        time_base=str(s.time_base),
        duration_s=c.duration / av.time_base,
        metadata=c.metadata,
    )
assert (info["width"], info["height"], info["rate"], info["time_base"]) == (
    1920,
    1080,
    "60",
    "1/60",
)
creation = datetime.fromisoformat(
    info["metadata"]["creation_time"].replace("Z", "+00:00")
)
domains = []
for entry in RUNS:
    m = load(session / entry["run"] / "capture/nano/capture.json")
    start = (datetime.fromisoformat(m["started_at"]) - creation).total_seconds()
    end = (datetime.fromisoformat(m["finished_at"]) - creation).total_seconds()
    assert 0 <= start < end <= info["duration_s"]
    domains.append(
        dict(
            run=entry["run"],
            start_s=max(0, start - 3),
            end_s=min(info["duration_s"], end + 3),
            host_index_start_s=start,
            host_index_end_s=end,
            capture_path=str(session / entry["run"] / "capture/nano"),
        )
    )
save(out / "source-info.json", info)
save(out / "domains-before-fit.json", domains)
save(
    audit / "plan-before-video-review.json",
    dict(
        created_utc=stamp(),
        purpose="Unchanged reference review of five completed s02 continuation captures; original attempt06 remains incomplete",
        original_post_control_still_invalid=True,
        reference_quality_does_not_override_raw_terminal_failure=True,
        no_model_prediction_values_accessed=True,
        source_sha256=identity["video_sha256"],
    ),
)
canvas = Image.new("RGB", (960, len(domains) * 180))
draw = ImageDraw.Draw(canvas)
with av.open(str(video)) as c:
    s = c.streams.video[0]
    for i, d in enumerate(domains):
        target = d["host_index_start_s"] + 8
        c.seek(int(target / float(s.time_base)), stream=s, backward=True)
        for frame in c.decode(s):
            if float(frame.pts * frame.time_base) >= target:
                break
        im = frame.to_image()
        im.save(out / (d["run"] + "-baseline.png"))
        if i == 0:
            im.save(out / "stationary-anchor-baseline.png")
        canvas.paste(im.crop((0, 360, 1920, 650)).resize((960, 145)), (0, i * 180 + 25))
        draw.text((5, i * 180 + 5), d["run"], fill="white")
canvas.save(out / "baseline-contact.jpg")
folder = out / "clip-01"
folder.mkdir()
save(folder / "source-info.json", info)
save(folder / "domains-before-fit.json", domains)
ledger = []
for name in (
    "decode-and-optical-review.py",
    "native-reference-review.py",
    "independent-native-replay.py",
):
    original = (source / name).read_text()
    text = original
    changes = []
    for old, new in [
        ("r08-precision-video-r02", out.name),
        ("r08-precision-qualification-r02", qualification.name),
        ("pre-control-baseline.png", "stationary-anchor-baseline.png"),
    ]:
        if old in text:
            text = text.replace(old, new)
            changes.append((old, new))
    restored = text
    for old, new in reversed(changes):
        restored = restored.replace(new, old)
    assert restored == original
    target = protocol / name
    target.write_text(text)
    ledger.append(
        dict(
            source=str(source / name),
            source_sha256=digest(source / name),
            target_sha256=digest(target),
            reversible_substitutions=changes,
            algorithm_and_thresholds_changed=False,
        )
    )
save(protocol / "transformation-ledger.json", ledger)
stage = "decode-and-optical-review"
try:

    def run(name, python="/mnt/g/codex/brickscout-video-review-venv/bin/python"):
        with (audit / (name + ".log")).open("x") as f:
            subprocess.run(
                [python, "-u", str(protocol / (name + ".py"))],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )

    run(stage)
    optical = load(out / "optical-review.json")
    assert optical["all_primary_associate"] and optical["all_sensitivities_associate"]
    for d in domains:
        capture_rows(
            read(folder / d["run"] / "led-score-per-frame.csv"),
            d["host_index_start_s"],
            d["host_index_end_s"],
        )
    qualification.mkdir()
    stage = "native-reference-review"
    run(stage)
    stage = "independent-native-replay"
    run(stage, str(project / "analysis/.venv/bin/python"))
    native = load(qualification / "native-reference-review.json")
    save(
        audit / "native-diagnostic-result.json",
        dict(
            raw_acquisition_completed=5,
            moving_runs=native["runs"],
            independent_replay=load(qualification / "independent-native-replay.json"),
            original_whole_session_not_accepted=True,
            no_model_prediction_values_accessed=True,
        ),
    )
    check_freeze(b / "r16-final-freeze-r01.json")
    assert digest(video) == identity["video_sha256"]
    verify_group_seal(b, "s02")
except Exception as e:
    save(
        audit / "failure.json",
        dict(
            stage=stage,
            error=type(e).__name__ + ": " + str(e),
            no_model_prediction_values_accessed=True,
            original_session_not_accepted=True,
        ),
    )
    raise

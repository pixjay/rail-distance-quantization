"""Five operator-cued captures using the frozen trial; no firmware/model changes."""

import argparse
import fcntl
import json
import queue
import sys
import time
import uuid
from pathlib import Path

import paho.mqtt.client as mqtt
from collect_final_test_r16 import trial
from collect_inference_session import prompt
from inference_client import OUTPUT, parse_state
from nano_control import FIRMWARE, NanoLink

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "analysis"))
from final_test_r16 import digest, save, stamp
from s02_completion_membership_r02 import (
    BASE,
    CONTINUATION,
    DEFAULT_CONTEXT,
    REMAINING,
    SEAL,
    check_context,
    seal_completion,
)


def assert_clean_c3(state):
    if (
        state["phase"] != 0
        or state["fault"]
        or state["armed"]
        or state["sequence"]
        or state["last_drop"] != "none"
        or state["rx_faults"]
        or state.get("input_prefix") != "brickscout/quantization/pilot-01"
    ):
        raise ValueError(
            "C3 is not at a clean boot. Motor supply OFF; press C3 RESET/EN once and wait15s. No capture or motor ARM was sent."
        )


def preflight():
    """Subscribe to lifecycle only; Nano INFO is the only publication."""
    config = json.loads((PROJECT / "local/mqtt/connection.json").read_text())
    received = queue.Queue()
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id="completion-preflight-" + uuid.uuid4().hex,
        reconnect_on_failure=False,
    )
    client.username_pw_set(
        config["recorder"]["username"], config["recorder"]["password"]
    )
    client.connect_timeout = 5
    client.on_connect = lambda c, u, f, r, p: (
        c.subscribe(OUTPUT + "/status", 1)
        if not r.is_failure
        else received.put(ValueError("Broker rejected preflight"))
    )
    client.on_message = lambda c, u, msg: received.put(
        (msg.retain, msg.payload.decode("ascii"))
    )
    result = {}
    nano = None
    log = BASE / ("r16-s02-completion-preflight-" + uuid.uuid4().hex + ".json")
    try:
        client.connect(config["broker_host_from_this_computer"], config["port"], 10)
        client.loop_start()
        item = received.get(timeout=12)
        if isinstance(item, Exception):
            raise item
        retained, payload = item
        if retained:
            raise ValueError("Fresh lifecycle state required")
        state = parse_state(payload)
        result["c3"] = state
        assert_clean_c3(state)
        nano = NanoLink()
        nano.open()
        nonce = uuid.uuid4().hex
        sent = nano.send("INFO " + nonce)
        reply = nano.wait("INFO," + nonce + ",", after=sent)
        result["nano_info"] = reply
        if reply.split(",")[2:] != [FIRMWARE, "idle", "NA"]:
            raise ValueError(
                "Nano is not freshly idle. Motor supply OFF; press Nano RESET once, wait15s, then rerun. No capture started."
            )
        result["passed"] = True
        return result
    except BaseException as error:
        result["error"] = type(error).__name__ + ": " + str(error)
        raise
    finally:
        if nano:
            result["nano_events"] = nano.events
            nano.close()
        client.disconnect()
        client.loop_stop()
        save(
            log,
            dict(
                checked_utc=stamp(),
                read_only_lifecycle=True,
                nano_INFO_only=True,
                result=result,
            ),
        )


def run(args):
    c, _ = check_context(args.context)
    print(
        "KEEP six qualified s02 captures. Collect ONLY:",
        ", ".join(e["run"] for e in REMAINING),
        flush=True,
    )
    print(
        "60 sensor seconds each. Unchanged trial, motion timing and strict END; model values remain unopened.",
        flush=True,
    )
    if not args.execute:
        return 0
    with (BASE / ".interactive-collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if CONTINUATION.exists() or SEAL.exists():
            raise ValueError(
                "Continuation already exists; preserve it for review rather than overwrite/retry"
            )
        print(
            "Before this batch: motor supply OFF; reset BOTH boards in place, wait15s, then start a NEW OBS1080p60 clip. No USB upload/removal needed.",
            flush=True,
        )
        battery = input(
            "Actual battery/setup changes since attempt06 (or unchanged): "
        ).strip()
        if not battery or battery.lower() in ("todo", "example"):
            raise ValueError("Actual setup note required")
        answer = input(
            "Motor supply OFF; both boards reset, network reconnected and NEW OBS recording? Enter=preflight; q=quit: "
        ).strip()
        if answer.lower() == "q":
            return 2
        if answer:
            raise ValueError("Operator stopped before preflight: " + answer)
        clean = preflight()
        check_context(args.context)
        CONTINUATION.mkdir(exist_ok=False)
        meta = dict(
            purpose="s02-five-capture-completion",
            started_utc=stamp(),
            amendment_sha256=digest(args.context),
            runs=[],
            battery_note=battery,
            preflight=clean,
            acquisition_complete=False,
            no_model_values_accessed=True,
        )
        save(CONTINUATION / "session.json", meta)
        save(
            CONTINUATION / "plan.json",
            dict(
                runs=REMAINING,
                freeze_sha256=c["core_freeze_sha256"],
                amendment_sha256=digest(args.context),
                retained_six_unchanged=True,
            ),
        )
        try:
            for index, entry in enumerate(REMAINING, 1):
                print(
                    f"\n[{index}/5] {entry['run']}: step{entry['step']}, {entry['duration_ms']/1000:g}s",
                    flush=True,
                )
                if not prompt(entry):
                    meta["operator_ended"] = True
                    break
                check_context(args.context)
                observed = trial(
                    entry, CONTINUATION / entry["run"], BASE, Path(c["core_freeze"])
                )
                meta["runs"].append(dict(run=entry["run"], passed=observed["passed"]))
                save(CONTINUATION / "session.json", meta)
                print(
                    "Strict raw/lifecycle checks passed; keep OBS running through the next prompt.",
                    flush=True,
                )
            meta["acquisition_complete"] = len(meta["runs"]) == 5 and all(
                r["passed"] for r in meta["runs"]
            )
            if meta["acquisition_complete"]:
                print(
                    "Motor supply OFF. Stop/save OBS and FINISH copying the clip under /mnt/brickscout.",
                    flush=True,
                )
                meta["reported_video"] = input(
                    "Copied completion video filename (Enter to bind later): "
                ).strip()
        except BaseException as error:
            meta["error"] = type(error).__name__ + ": " + str(error)
            raise
        finally:
            meta["finished_utc"] = stamp()
            save(CONTINUATION / "session.json", meta)
            print("Evidence preserved:", CONTINUATION, flush=True)
        if meta["acquisition_complete"] and meta.get("reported_video"):
            video = Path(meta["reported_video"])
            video = video if video.is_absolute() else PROJECT.parents[3] / video
            if video.is_file():
                seal_completion(video, args.context)
                print(
                    "Amended s02 source group sealed. Reference review still required; model values unopened.",
                    flush=True,
                )
            else:
                print(
                    "Video not yet available; bind it after copying. No new capture needed.",
                    flush=True,
                )
    return 0 if meta["acquisition_complete"] else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", type=Path, default=DEFAULT_CONTEXT)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    try:
        raise SystemExit(run(args))
    except (ValueError, RuntimeError, OSError, EOFError, queue.Empty) as error:
        print(
            str(error) or "No fresh C3 status before preflight timeout", file=sys.stderr
        )
        raise SystemExit(2)

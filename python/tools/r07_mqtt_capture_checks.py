"""Strict live MQTT lifecycle checks; no device-stage timing is inferred."""

from inference_client import OUTPUT, parse_state


def runtime(event, boot, token):
    if event["topic"] != OUTPUT + "/status":
        return None
    if event["retained"]:
        raise ValueError("Retained inference state is not live evidence")
    state = parse_state(event["payload"])
    if state["boot"] != boot:
        raise ValueError("C3 boot changed during live capture")
    if state["token"] == token and (state["phase"] == 5 or state["fault"]):
        raise ValueError("C3 invalidated the live capture")
    return state


def summarize(events, boot, token, *, samples, windows):
    states = []
    for event in events:
        state = runtime(event, boot, token)
        if state and state["token"] == token:
            states.append(state)
    if (
        not states
        or states[-1]["phase"] != 4
        or states[-1]["samples"] != samples
        or states[-1]["windows"] != windows
    ):
        raise ValueError("Complete matched live END state required")
    if any(s["rx_faults"] or s["last_drop"] != "none" for s in states):
        raise ValueError("Live MQTT receive/drop fault")
    return dict(
        scope="Observed MQTT lifecycle snapshots only",
        observations=len(states),
        boot_unchanged=True,
        minimum_observed_heap_free_bytes=min(s["heap"] for s in states),
        maximum_reported_rx_ms=max(s["rx_ms"] for s in states),
        device_stage_timing_available=False,
        active_loop_deadlines_measured=False,
        task_stack_minima_available=False,
        total_peak_ram_established=False,
        physical_sensor_to_subscriber_latency_established=False,
    )

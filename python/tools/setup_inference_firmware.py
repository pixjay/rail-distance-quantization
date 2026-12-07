"""Generate the ignored C3 MQTT header from existing private project settings."""

import argparse
import json
import os
import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-mode", choices=("replay", "nano"), default="replay")
    parser.add_argument(
        "--motor-control",
        action="store_true",
        help="Generate the separately privileged combined candidate header",
    )
    args = parser.parse_args()
    folder = PROJECT / "local/mqtt"
    network = json.loads((folder / "wifi.json").read_text())
    connection = json.loads((folder / "connection.json").read_text())
    account = json.loads(
        (
            folder
            / ("train-inference.json" if args.motor_control else "inference.json")
        ).read_text()
    )
    if connection["tls"]:
        raise SystemExit(
            "This local bench candidate requires the existing plaintext project broker."
        )
    port = connection["port"]
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise SystemExit("Invalid broker port")
    values = {
        "WIFI_SSID": network["ssid"],
        "WIFI_PASSWORD": network["password"],
        "MQTT_HOST": connection["device_broker_host"],
        "MQTT_USERNAME": account["username"],
        "MQTT_PASSWORD": account["password"],
        "INFERENCE_INPUT_PREFIX": (
            "brickscout/quantization/infer-replay-01"
            if args.input_mode == "replay"
            else connection["topic_prefix"]
        ),
        "INFERENCE_OUTPUT_PREFIX": "brickscout/quantization/c3-infer-01",
    }
    for key, value in values.items():
        if (
            not isinstance(value, str)
            or not value
            or value.startswith("SET_")
            or any(ord(c) < 32 for c in value)
        ):
            raise SystemExit(f"Fill {key} in the private configuration")
    if values["MQTT_HOST"] in ("localhost", "127.0.0.1", "0.0.0.0"):
        raise SystemExit("C3 needs the recording computer's reachable LAN address")
    if (
        len(values["WIFI_SSID"].encode()) > 32
        or len(values["WIFI_PASSWORD"].encode()) > 63
    ):
        raise SystemExit("Wi-Fi settings exceed supported lengths")
    if not re.fullmatch(
        r"brickscout/quantization/[a-zA-Z0-9_-]{1,60}",
        values["INFERENCE_OUTPUT_PREFIX"],
    ):
        raise SystemExit("Unsupported project namespace")
    if values["INFERENCE_INPUT_PREFIX"] not in (
        "brickscout/quantization/infer-replay-01",
        "brickscout/quantization/pilot-01",
    ):
        raise SystemExit("Unsupported inference input profile")
    header = (
        PROJECT
        / "firmware"
        / ("c3_train_inference" if args.motor_control else "c3_live_inference")
        / "arduino_secrets.h"
    )
    with header.open("w") as handle:
        os.chmod(header, 0o600)
        handle.write(
            "#pragma once\n// PRIVATE GENERATED FILE; never commit or share.\n"
        )
        for key, value in values.items():
            handle.write(f"#define {key} {json.dumps(value, ensure_ascii=False)}\n")
        handle.write(f"#define MQTT_PORT {port}\n")
    print(
        "Generated ignored inference header for "
        + ("combined motor candidate" if args.motor_control else "non-actuating image")
        + "; no secrets printed."
    )


if __name__ == "__main__":
    main()

"""Generate the ignored Nano secrets header from private local configuration."""

import argparse
import json
import os
import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing private generated header",
    )
    args = parser.parse_args()
    folder = PROJECT / "local/mqtt"
    wifi = folder / "wifi.json"
    if not wifi.exists():
        with wifi.open("x") as handle:
            os.chmod(wifi, 0o600)
            json.dump(
                {"ssid": "SET_WIFI_SSID", "password": "SET_WIFI_PASSWORD"},
                handle,
                indent=2,
            )
            handle.write("\n")
        print(
            "Created private local/mqtt/wifi.json template; edit it locally, never paste credentials into chat."
        )
        print(
            "Set device_broker_host in local/mqtt/connection.json, then rerun to generate the header."
        )
        return
    network = json.loads(wifi.read_text())
    connection = json.loads((folder / "connection.json").read_text())
    strings = {
        "WIFI_SSID": network["ssid"],
        "WIFI_PASSWORD": network["password"],
        "MQTT_HOST": connection["device_broker_host"],
        "MQTT_USERNAME": connection["device"]["username"],
        "MQTT_PASSWORD": connection["device"]["password"],
        "MQTT_PREFIX": connection["topic_prefix"],
    }
    if connection["tls"]:
        parser.error(
            "Current pilot firmware supports the selected local plaintext MQTT endpoint only"
        )
    for key, value in strings.items():
        if (
            not isinstance(value, str)
            or not value
            or value.startswith("SET_")
            or any(ord(c) < 32 for c in value)
        ):
            parser.error(
                f"Fill {key} in the local configuration before generating the header"
            )
    if (
        len(strings["WIFI_SSID"].encode()) > 32
        or len(strings["WIFI_PASSWORD"].encode()) > 63
    ):
        parser.error("Wi-Fi SSID/password exceed supported lengths")
    if strings["MQTT_HOST"] in ("localhost", "127.0.0.1", "0.0.0.0"):
        parser.error(
            "Nano broker endpoint must be the recording computer's reachable LAN address"
        )
    if not re.fullmatch(
        r"brickscout/quantization/[a-zA-Z0-9_-]{1,60}", strings["MQTT_PREFIX"]
    ):
        parser.error("Unsupported project topic namespace")
    port = connection["port"]
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        parser.error("Invalid MQTT port")
    header = PROJECT / "firmware/mqtt_recorder/arduino_secrets.h"
    with header.open("w" if args.replace else "x") as handle:
        os.chmod(header, 0o600)
        handle.write(
            "#pragma once\n// Private generated file. Do not commit or share.\n"
        )
        for key, value in strings.items():
            handle.write(f"#define {key} {json.dumps(value, ensure_ascii=False)}\n")
        handle.write(f"#define MQTT_PORT {port}\n")
    print(
        "Generated private firmware/mqtt_recorder/arduino_secrets.h; no secrets printed."
    )


if __name__ == "__main__":
    main()

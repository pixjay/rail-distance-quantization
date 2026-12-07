"""Add a local MQTT Explorer login and read-only broker account without rotating existing credentials."""

import json
import os
import secrets
import subprocess
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
FILES = ("observer.conf", "ui.env", "ui-login.json", "ui-settings.json")
USER = "brickscout-observer"


def settings(password):
    return {
        "ConnectionManager_connections": {
            "quantization-observer": {
                "configVersion": 1,
                "type": "mqtt",
                "id": "quantization-observer",
                "name": "Quantization pilot (read only)",
                "protocol": "mqtt",
                "host": "mqtt",
                "port": 1883,
                "username": USER,
                "password": password,
                "encryption": False,
                "certValidation": True,
                "subscriptions": [
                    {"topic": "brickscout/quantization/#", "qos": 0},
                    {"topic": "brickscout/health", "qos": 0},
                ],
            }
        }
    }


def main():
    folder = PROJECT / "local/mqtt"
    passwords = folder / "passwords"
    if not passwords.is_file():
        raise SystemExit("Run python3 tools/setup_mqtt.py first.")
    original = passwords.read_text()
    observer_exists = any(line.startswith(USER + ":") for line in original.splitlines())
    present = [(folder / name).exists() for name in FILES]
    if all(present) and observer_exists:
        print("Existing UI login and observer credentials retained; no files replaced.")
        return
    if any(present) or observer_exists:
        raise SystemExit(
            "Partial UI setup exists; preserve local/mqtt files and resolve before retrying."
        )
    model = json.loads(
        subprocess.check_output(
            ["docker", "compose", "config", "--no-env-resolution", "--format", "json"],
            cwd=PROJECT,
            text=True,
        )
    )
    image = model["services"]["mqtt"]["image"]
    uid = os.getuid() if hasattr(os, "getuid") else 1000
    gid = os.getgid() if hasattr(os, "getgid") else 1000
    observer_password, login_password = secrets.token_hex(24), secrets.token_hex(24)
    with tempfile.TemporaryDirectory(prefix=".ui-init-", dir=folder) as temporary:
        stage = Path(temporary)
        seed = stage / "observer-hash"
        seed.write_text(f"{USER}:{observer_password}\n")
        seed.chmod(0o600)
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--user",
                f"{uid}:{gid}",
                "--mount",
                f"type=bind,src={stage},dst=/work",
                image,
                "mosquitto_passwd",
                "-H",
                "sha512-pbkdf2",
                "-U",
                "/work/observer-hash",
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=PROJECT,
        )
        hashed = seed.read_text()
        if not hashed.startswith(USER + ":$7$") or len(hashed.splitlines()) != 1:
            raise RuntimeError("Observer password hashing failed")
        (stage / "passwords").write_text(original.rstrip("\n") + "\n" + hashed)
        (stage / "passwords").chmod(0o640)
        (stage / "observer.conf").write_text(f"-u {USER}\n-P {observer_password}\n")
        (stage / "ui.env").write_text(
            f"MQTT_EXPLORER_USERNAME=viewer\nMQTT_EXPLORER_PASSWORD={login_password}\n"
        )
        (stage / "ui-settings.json").write_text(
            json.dumps(settings(observer_password), indent=2) + "\n"
        )
        (stage / "ui-login.json").write_text(
            json.dumps(
                {
                    "url": "http://127.0.0.1:8088",
                    "username": "viewer",
                    "password": login_password,
                    "connection": "Choose Quantization pilot (read only), then Connect; mqtt:1883 is inside Compose",
                    "topics": [
                        "brickscout/quantization/+/command",
                        "brickscout/quantization/+/status",
                        "brickscout/quantization/+/data",
                        "brickscout/health",
                    ],
                },
                indent=2,
            )
            + "\n"
        )
        for name in FILES:
            (stage / name).chmod(0o600)
        (stage / "ui-settings.json").chmod(
            0o640
        )  # Container's supplementary group can read the seed.
        # Every existing broker account/hash is preserved verbatim.
        assert (
            passwords.read_text() == original
        ), "Broker credentials changed during initialization"
        (stage / "passwords").replace(passwords)
        for name in FILES:
            (stage / name).replace(folder / name)
    print(
        "Created private local/mqtt/ui-login.json and read-only observer credentials; no passwords printed."
    )
    print(
        "Refresh broker auth with mqtt-init and SIGHUP, then start the ui profile; see infra/mosquitto/README.md."
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"Docker UI initialization failed (exit {exc.returncode}); local files preserved"
        )

"""Prepare local broker credentials without printing passwords or replacing a setup."""

import json
import os
import secrets
import subprocess
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "passwords",
    "device.conf",
    "recorder.conf",
    "health.conf",
    "connection.json",
)


def main():
    uid = os.getuid() if hasattr(os, "getuid") else 1000
    gid = os.getgid() if hasattr(os, "getgid") else 1000
    env_file = PROJECT / ".env"
    if not env_file.exists():
        with env_file.open("x") as handle:
            handle.write(
                f"MQTT_BIND_ADDRESS=0.0.0.0\nMQTT_PORT=1883\nLOCAL_UID={uid}\nLOCAL_GID={gid}\n"
            )
    local = PROJECT / "local"
    local.mkdir(mode=0o700, exist_ok=True)
    target = local / "mqtt"
    target.mkdir(mode=0o700, exist_ok=True)
    existing = [(target / name).exists() for name in REQUIRED]
    if all(existing):
        print("Existing MQTT credentials retained; no files replaced.")
        return
    if any(existing):
        raise RuntimeError(
            "Partial MQTT setup exists in local/mqtt; preserve it and resolve before retrying"
        )
    command = ["docker", "compose", "-f", str(PROJECT / "compose.yaml")]
    model = json.loads(
        subprocess.check_output(
            command + ["config", "--no-env-resolution", "--format", "json"],
            cwd=PROJECT,
            text=True,
        )
    )
    image = model["services"]["mqtt"]["image"]
    users = {
        role: (f"brickscout-{role}", secrets.token_hex(24))
        for role in ("device", "recorder", "health")
    }
    with tempfile.TemporaryDirectory(prefix=".init-", dir=target) as temporary:
        stage = Path(temporary)
        passwd = stage / "passwords"
        passwd.write_text(
            "".join(f"{user}:{password}\n" for user, password in users.values())
        )
        passwd.chmod(0o600)
        # Hash the private staging file using the exact broker image. Passwords
        # are passed through a file, never subprocess arguments or console output.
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
                "/work/passwords",
            ],
            cwd=PROJECT,
            check=True,
            capture_output=True,
            text=True,
        )
        hashed = passwd.read_text().splitlines()
        if len(hashed) != 3 or any(
            not line.partition(":")[2].startswith("$7$") for line in hashed
        ):
            raise RuntimeError("Password hashing did not produce the expected format")
        passwd.chmod(0o640)
        for role, (user, password) in users.items():
            config = stage / f"{role}.conf"
            config.write_text(f"-u {user}\n-P {password}\n")
            config.chmod(0o640)
        connection = {
            "broker_host_from_this_computer": "127.0.0.1",
            "port": 1883,
            "tls": False,
            "device_broker_host": "SET_RECORDING_PC_LAN_IP",
            "topic_prefix": "brickscout/quantization/pilot-01",
            "device": {"username": users["device"][0], "password": users["device"][1]},
            "recorder": {
                "username": users["recorder"][0],
                "password": users["recorder"][1],
            },
        }
        (stage / "connection.json").write_text(json.dumps(connection, indent=2) + "\n")
        (stage / "connection.json").chmod(0o600)
        for name in REQUIRED:
            (stage / name).replace(target / name)
    print(
        "Created private MQTT credentials under local/mqtt; passwords were not printed."
    )
    print(
        "Review .env for binding/port and local/mqtt/connection.json for the Nano's LAN endpoint."
    )
    print("Start: docker compose up -d --wait mqtt")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        # Preserve tooling errors without echoing any credential file contents.
        raise SystemExit(
            f"Docker credential initialization failed (exit {error.returncode}); local files preserved"
        )

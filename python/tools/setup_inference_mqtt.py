"""Add an isolated inference account without rotating existing broker credentials."""

import argparse
import json
import os
import secrets
import subprocess
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
FILES = ("inference.json",)
USER = "brickscout-inference"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--motor-control",
        action="store_true",
        help="Create a separate combined inference/IR account",
    )
    args = parser.parse_args()
    user = "brickscout-train-inference" if args.motor_control else USER
    files = ("train-inference.json",) if args.motor_control else FILES
    folder = PROJECT / "local/mqtt"
    passwords = folder / "passwords"
    if not passwords.is_file():
        raise SystemExit("Run python3 tools/setup_mqtt.py first.")
    original = passwords.read_text()
    account_exists = any(line.startswith(user + ":") for line in original.splitlines())
    present = [(folder / name).exists() for name in files]
    if all(present) and account_exists:
        print("Existing inference credentials retained; no files replaced.")
        return
    if any(present) or account_exists:
        raise SystemExit(
            "Partial inference setup exists; preserve local/mqtt files and resolve before retrying."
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
    inference_password = secrets.token_hex(24)
    with tempfile.TemporaryDirectory(
        prefix=".inference-init-", dir=folder
    ) as temporary:
        stage = Path(temporary)
        seed = stage / "inference-hash"
        seed.write_text(f"{user}:{inference_password}\n")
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
                "/work/inference-hash",
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=PROJECT,
        )
        hashed = seed.read_text()
        if not hashed.startswith(user + ":$7$") or len(hashed.splitlines()) != 1:
            raise RuntimeError("Inference password hashing failed")
        (stage / "passwords").write_text(original.rstrip("\n") + "\n" + hashed)
        (stage / "passwords").chmod(0o640)
        (stage / files[0]).write_text(
            json.dumps({"username": user, "password": inference_password}) + "\n"
        )
        for name in files:
            (stage / name).chmod(0o600)
        # Every existing broker account/hash is preserved verbatim.
        assert (
            passwords.read_text() == original
        ), "Broker credentials changed during initialization"
        (stage / "passwords").replace(passwords)
        for name in files:
            (stage / name).replace(folder / name)
    print(
        "Created private local/mqtt/"
        + files[0]
        + "; existing account hashes preserved; no secrets printed."
    )
    print("Refresh broker auth with mqtt-init and SIGHUP before using the account.")


if __name__ == "__main__":
    main()

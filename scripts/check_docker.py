"""Build and smoke-test the documented Docker setup."""

import http.client
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ["docker", "compose", "-p", f"mlr-docker-smoke-{os.getpid()}"]
NOTEBOOK_PATH = "/api/contents/exercises/chapter_10/chapter_10_exercises.ipynb"


def compose(*args, **kwargs):
    return subprocess.run([*COMPOSE, *args], cwd=ROOT, check=True, text=True, **kwargs)


def request(path, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", 8888, timeout=2)
    try:
        connection.request("GET", path, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.headers, response.read()
    finally:
        connection.close()


def wait_for_token():
    for _ in range(45):
        logs = compose("logs", "--no-color", "mlr2", capture_output=True).stdout
        match = re.search(r"[?&]token=([0-9a-f]{32,})", logs)
        if match:
            try:
                request("/login")
            except OSError:
                pass
            else:
                return match[1]
        time.sleep(1)
    raise SystemExit("Jupyter did not start with a login token within 45 seconds.")


def main():
    try:
        compose("up", "--build", "-d")
        published = compose("port", "mlr2", "8888", capture_output=True).stdout.strip()
        if published != "127.0.0.1:8888":
            raise SystemExit(f"Expected Jupyter on 127.0.0.1:8888, got {published!r}.")
        compose(
            "exec",
            "-T",
            "mlr2",
            "python",
            "-c",
            "import sys; assert sys.version_info[:2] == (3, 12), sys.version",
        )
        token = wait_for_token()
        status, _, _ = request(NOTEBOOK_PATH)
        if status != 403:
            raise SystemExit(f"Expected HTTP 403 without a token, got {status}.")
        status, headers, _ = request(f"/tree?token={token}")
        if status not in {200, 302} or not headers.get("Set-Cookie"):
            raise SystemExit(
                f"Token login did not establish a session (HTTP {status})."
            )
        status, _, body = request(NOTEBOOK_PATH, {"Authorization": f"token {token}"})
        if status != 200 or json.loads(body).get("type") != "notebook":
            raise SystemExit(
                f"The authenticated notebook request failed (HTTP {status})."
            )
        print(
            "Docker built Python 3.12 and served a notebook after token login on loopback."
        )
    finally:
        compose("down", "--rmi", "local", "--timeout", "5")


if __name__ == "__main__":
    main()

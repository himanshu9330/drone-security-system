"""Start both the DroneGuard FastAPI backend and Next.js frontend with one command."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    frontend_dir = root / "frontend"
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm") or "npm"

    backend_env = os.environ.copy()
    backend_env.setdefault("FRONTEND_ORIGIN", "http://localhost:3000")

    frontend_env = os.environ.copy()
    frontend_env.setdefault("NEXT_PUBLIC_API_URL", "http://localhost:8000")

    print("Starting DroneGuard FastAPI backend on http://localhost:8000 ...")
    backend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app:create_app",
            "--factory",
            "--host",
            "localhost",
            "--port",
            "8000",
        ],
        cwd=str(root),
        env=backend_env,
    )

    prod_mode = "--prod" in sys.argv
    frontend_cmd = [npm_cmd, "run", "start" if prod_mode else "dev"]

    print(
        f"Starting DroneGuard Next.js frontend ({'production' if prod_mode else 'dev'}) on http://localhost:3000 ..."
    )
    frontend_proc = subprocess.Popen(
        frontend_cmd,
        cwd=str(frontend_dir),
        env=frontend_env,
    )

    def _shutdown(*_args: object) -> None:
        print("\nShutting down DroneGuard servers...")
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (frontend_proc, backend_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        while True:
            if backend_proc.poll() is not None:
                print(f"Backend exited with code {backend_proc.returncode}")
                _shutdown()
            if frontend_proc.poll() is not None:
                print(f"Frontend exited with code {frontend_proc.returncode}")
                _shutdown()
            time.sleep(0.5)
    except KeyboardInterrupt:
        _shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

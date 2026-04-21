#!/usr/bin/env python3
"""
main.py — Entry point for the Banking AI Multi-Agent System.

Wires together:
  1. AppConfig          — shared configuration singleton
  2. PolicyStore        — policy knowledge base I/O
  3. CrewManager        — imports & instantiates all 4 agent classes
  4. APIServer          — FastAPI app with all routes

The API server (uvicorn) runs in a **daemon thread** so the main
thread stays free for graceful shutdown via Ctrl-C.
"""

from __future__ import annotations

import os
import sys
import signal
import threading

import uvicorn

# ── Resolve paths ───────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# Ensure the project root is on sys.path so ``app.*`` imports work
# regardless of which directory the user runs the script from.
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.core.config import AppConfig
from app.core.policy_store import PolicyStore
from app.crew_manager import CrewManager
from app.api_server import APIServer


# ── Configuration ───────────────────────────────────────────────────
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
STATIC_DIR = os.path.join(PROJECT_ROOT, "static")
POLICIES_PATH = os.path.join(PROJECT_ROOT, "app", "policies.json")


def build_application() -> APIServer:
    """
    Instantiate the full object graph:
        AppConfig → PolicyStore → CrewManager → APIServer
    """
    # 1) Shared config
    config = AppConfig()

    # 2) Policy store (points at policies.json)
    policy_store = PolicyStore(path=POLICIES_PATH)

    # 3) Crew manager — imports and instantiates all agent classes
    crew_manager = CrewManager(config=config, policy_store=policy_store)

    # 4) API server — wraps FastAPI, registers all routes
    server = APIServer(
        config=config,
        policy_store=policy_store,
        crew_manager=crew_manager,
        static_dir=STATIC_DIR,
    )

    return server


def run_server(server: APIServer) -> None:
    """Run uvicorn in the current thread (blocking)."""
    uvicorn.run(
        server.app,
        host=HOST,
        port=PORT,
        log_level="info",
    )


def main() -> None:
    """
    Build the application and launch the API server in a daemon thread.
    The main thread waits for a SIGINT / Ctrl-C to shut down cleanly.
    """
    print("=" * 56)
    print("  Banking AI Multi-Agent System (CrewAI)")
    print("=" * 56)
    print()

    server = build_application()

    print(f"  Web UI:    http://localhost:{PORT}")
    print(f"  API Docs:  http://localhost:{PORT}/docs")
    print(f"  Health:    http://localhost:{PORT}/api/health")
    print()
    print("  Press Ctrl+C to stop.")
    print("=" * 56)
    print()

    # Launch uvicorn in a daemon thread so the main thread
    # can catch SIGINT / KeyboardInterrupt for clean shutdown.
    server_thread = threading.Thread(
        target=run_server,
        args=(server,),
        daemon=True,
        name="uvicorn-server",
    )
    server_thread.start()

    # Block the main thread until interrupted
    shutdown_event = threading.Event()

    def _handle_signal(signum, frame):
        print("\n  Shutting down...")
        shutdown_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    shutdown_event.wait()
    print("  Goodbye!")
    sys.exit(0)


if __name__ == "__main__":
    main()
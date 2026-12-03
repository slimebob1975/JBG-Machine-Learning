"""301x (Azure step 1): start the JBG web server without PowerShell.

    python -m JBGServe            (from the src folder, or with src on PYTHONPATH)
    python src/JBGServe.py        (from the repository)

The host and port come from the environment, as Azure App Service gives them:

- JBG_HOST: the address to listen on. Unset: 0.0.0.0 on App Service (where
  WEBSITE_SITE_NAME is set), else 127.0.0.1, so a local server is not reachable
  from other computers.
- JBG_PORT, else PORT or WEBSITES_PORT (App Service), else 8000.
- JBG_DATA_ROOT: where logs, CSV files, models, results and the SQLite
  metadata store are kept (an Azure Files share); unset, the repository's
  folders as before.
- JBG_LOG_FILE: a file to log to as well; the log always goes to standard
  output, which App Service shows in its log stream.

The worker processes the server starts inherit the environment set here
(UTF-8, a fixed hash seed and src on PYTHONPATH), as with the PowerShell script.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent


def settings(environment: dict | None = None) -> dict:
    env = os.environ if environment is None else environment
    on_app_service = bool(env.get("WEBSITE_SITE_NAME"))
    host = (env.get("JBG_HOST") or "").strip() or ("0.0.0.0" if on_app_service else "127.0.0.1")
    port = next((env.get(k) for k in ("JBG_PORT", "PORT", "WEBSITES_PORT") if env.get(k)), "8000")
    try:
        port = int(port)
    except ValueError:
        raise SystemExit(f"JBGServe: the port must be a whole number, not {port!r}")
    if not 1 <= port <= 65535:
        raise SystemExit(f"JBGServe: the port must be between 1 and 65535, not {port}")
    return {"host": host, "port": port, "log_file": (env.get("JBG_LOG_FILE") or "").strip() or None}


def log_config(log_file: str | None) -> dict:
    """Uvicorn's log on standard output (and a file if asked), INFO and up."""
    handlers = {"console": {"class": "logging.StreamHandler", "formatter": "default",
                            "stream": "ext://sys.stdout"}}
    if log_file:
        handlers["logfile"] = {"class": "logging.FileHandler", "formatter": "default",
                               "filename": log_file, "encoding": "utf-8"}
    return {"version": 1, "disable_existing_loggers": False,
            "formatters": {"default": {"format": "%(asctime)s %(levelname)s: %(message)s"}},
            "handlers": handlers,
            "loggers": {"uvicorn": {"handlers": list(handlers), "level": "INFO", "propagate": False},
                        "uvicorn.error": {"level": "INFO"}, "uvicorn.access": {"level": "INFO"}}}


def prepare_environment(environment=None) -> None:
    """What the worker processes need, set before the server starts them."""
    env = os.environ if environment is None else environment
    paths = [p for p in (env.get("PYTHONPATH") or "").split(os.pathsep) if p]
    if str(SRC) not in paths:
        env["PYTHONPATH"] = os.pathsep.join([str(SRC)] + paths)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONHASHSEED", "0")
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


def main(argv=None) -> int:
    import uvicorn
    prepare_environment()
    chosen = settings()
    # 303f: the address actually listened on, so that local mode can refuse
    # any address other than loopback (uvicorn's factory takes no arguments).
    os.environ["JBG_BIND_HOST"] = chosen["host"]
    print(f"JBG web interface: http://{chosen['host']}:{chosen['port']}/", flush=True)
    uvicorn.run("JBGFastAPIServer:create_server_app", factory=True, host=chosen["host"],
                port=chosen["port"], log_config=log_config(chosen["log_file"]), app_dir=str(SRC))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

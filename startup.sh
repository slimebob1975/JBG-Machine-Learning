#!/bin/bash
# 303i: start command for Azure App Service (Linux, built-in Python image).
# Set it under Configuration -> General settings -> Startup Command: startup.sh
#
# One process only: JBG's server starts and tracks the training runs' worker
# processes itself, so it must not run as several Gunicorn or uvicorn workers.
# JBGServe listens on 0.0.0.0 and App Service's PORT when on App Service.
set -e
cd "$(dirname "$0")"

echo "[INFO] Starting the JBG web server (one process)"
exec python src/JBGServe.py

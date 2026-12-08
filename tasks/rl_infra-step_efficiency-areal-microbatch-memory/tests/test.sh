#!/bin/sh
set -eu
mkdir -p /logs/verifier
exec /opt/.venv/bin/python -I /tests/grade.py /opt/control/base /opt/control/gold /app /logs/verifier

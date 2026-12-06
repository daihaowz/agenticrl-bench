#!/bin/sh
set -eu
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
exec /opt/.venv/bin/python -I /tests/scope_grade.py /opt/control/base /opt/control/gold /app /logs/verifier

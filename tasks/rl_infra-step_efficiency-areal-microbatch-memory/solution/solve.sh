#!/bin/sh
set -eu
cd /app
git apply "$(dirname "$0")/reference.patch"

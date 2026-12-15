#!/bin/sh
set -eu
kit=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "${VISIONSTATE_PYTHON:-python3}" -B "$kit/tools/run_test.py" "$@"

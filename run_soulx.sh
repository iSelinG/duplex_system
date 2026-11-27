#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src"
exec "$PWD/.venv-soulx/bin/python" -m duplex_system --profile soulx_local "$@"

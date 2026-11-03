#!/usr/bin/env bash
set -euo pipefail
launcher_path="$(readlink -f "${BASH_SOURCE[0]}")"
checkout_dir="$(dirname "$(dirname "$launcher_path")")"
cd "$checkout_dir"
exec "$checkout_dir/.venv/bin/python" -m cea_irrigation "$@"

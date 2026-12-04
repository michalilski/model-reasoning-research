#!/bin/bash
# Run a command with the Helios environment, refusing to run it on the login node.
set -euo pipefail
source "$(dirname "$0")/env.sh"
require_compute_node "$@"
exec "$@"

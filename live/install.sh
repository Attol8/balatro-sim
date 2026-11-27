#!/bin/bash
# Installs the live mod into Lovely's mod folder: live/mod plus the reference's
# environment-agnostic core (reference/harness/core) as core/. Rerun after
# either changes. Lovely itself is version.dll in the game folder (live/SETUP.md).
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ -f "$GAME/version.dll" ] || { echo "Lovely missing: $GAME/version.dll (see live/SETUP.md)" >&2; exit 1; }
rm -rf "$LIVE_MOD"
mkdir -p "$LIVE_MOD"
cp "$ROOT/live/mod/lovely.toml" "$ROOT/live/mod/live.lua" "$LIVE_MOD/"
cp -r "$ROOT/reference/harness/core" "$LIVE_MOD/core"
echo "installed to $LIVE_MOD ($(git -C "$ROOT" rev-parse --short HEAD))"

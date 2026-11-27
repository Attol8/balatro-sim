#!/bin/bash
# Starts Balatro under Proton with Lovely and the live mod switched on, outside the
# Steam client's launcher (like BalatroBot's linux launcher). Steam must be running.
# Extra args go to the game; --dump-all makes Lovely dump every loaded game file to
# Mods/lovely/game-dump (for live/verify_vanilla.py).
#   BALATRO_SIM_PORT (12347), BALATRO_SIM_GAMESPEED (4)
set -euo pipefail
source "$(dirname "$0")/env.sh"
export STEAM_COMPAT_CLIENT_INSTALL_PATH=$STEAM
export STEAM_COMPAT_DATA_PATH=$COMPAT
export SteamAppId=2379780 SteamGameId=2379780
export WINEDLLOVERRIDES="version=n,b"
export BALATRO_SIM_LIVE=1
export BALATRO_SIM_PORT=${BALATRO_SIM_PORT:-12347}
mkdir -p "$ROOT/runs/live"
LOG=$ROOT/runs/live/game-$(date +%Y%m%d-%H%M%S).log
echo "log: $LOG"
exec "$PROTON" run "$GAME/Balatro.exe" --disable-console "$@" >"$LOG" 2>&1

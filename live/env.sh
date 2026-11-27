# Shared paths for the live scripts (sourced).
STEAM=${STEAM_ROOT:-$HOME/.local/share/Steam}
GAME=$STEAM/steamapps/common/Balatro
COMPAT=$STEAM/steamapps/compatdata/2379780
PROTON=${PROTON:-"$STEAM/steamapps/common/Proton - Experimental/proton"}
MODS=$COMPAT/pfx/drive_c/users/steamuser/AppData/Roaming/Balatro/Mods
LIVE_MOD=$MODS/balatro-sim-live
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

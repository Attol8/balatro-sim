#!/bin/bash
# Stops the game and every Wine process in Balatro's prefix.
source "$(dirname "$0")/env.sh"
WINEPREFIX=$COMPAT/pfx "$(dirname "$PROTON")/files/bin/wineserver" -k

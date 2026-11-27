# Live mod: setup and use

Our own Lovely-only mod (no Steamodded, no BalatroBot). It runs the reference's
protocol (`reference/harness/core`) inside the real game and serves it as JSON
lines over TCP, so the real game answers the same `new_run` / `step` / `state` /
`legal` commands as the headless reference.

## One-time setup (done 2026-10-30)

| Item | State |
|---|---|
| Balatro | Build 17459173, Steam updates "only when I launch" (set by the user) |
| Steam launch option | `WINEDLLOVERRIDES="version=n,b" %command%` (set by the user) |
| Lovely | **v0.9.0** Windows `version.dll` in `~/.local/share/Steam/steamapps/common/Balatro/` (sha256 of the release zip `40b994a0…dd1f7`, matches GitHub's digest) |
| Proton | `Proton - Experimental` (`experimental-11.0-20261027b`) |

Lovely v0.9.0, not v0.10.0: v0.10.0 renamed the DLL to `winmm.dll`, which needs
`winmm=n,b` instead of the launch option above.

No Steam GUI steps are pending.

Undo everything: delete `Balatro/version.dll` (the game is then unmodded even
when launched from Steam), the `Mods/` folder below, and
`AppData/Roaming/balatro-sim-live`.

## Day to day

```bash
live/install.sh      # copy live/mod + reference/harness/core into Lovely's mod folder
live/launch.sh       # start the game with the mod on (Steam must be running)
live/gate.py --seeds 5   # lockstep parity vs the reference
live/stop.sh         # kill the game (wineserver -k on Balatro's prefix)
```

Rerun `install.sh` whenever `live/mod/` or `reference/harness/core/` changes.

`launch.sh` runs `proton run Balatro.exe` directly (like BalatroBot's Linux
launcher), with `STEAM_COMPAT_CLIENT_INSTALL_PATH`, `STEAM_COMPAT_DATA_PATH`,
`SteamAppId=2379780`, `WINEDLLOVERRIDES=version=n,b`, `--disable-console`
(no Lovely console window), and:

| Env | Default | Meaning |
|---|---|---|
| `BALATRO_SIM_LIVE` | `1` | Turns the mod on. Unset (e.g. launching from Steam) the mod does nothing. |
| `BALATRO_SIM_PORT` | `12347` | TCP port on 127.0.0.1 |
| `BALATRO_SIM_GAMESPEED` | `4` | Game speed; timing only. 32 gives ~1 s per action. |

Game stdout is in `runs/live/game-*.log`, but the game's `print` output (ours
included) goes to Lovely's log: `Mods/lovely/log/`.

## Files and folders

- Mod folder: `~/.local/share/Steam/steamapps/compatdata/2379780/pfx/drive_c/users/steamuser/AppData/Roaming/Balatro/Mods/balatro-sim-live/`
  (`lovely.toml`, `live.lua`, `core/`). Lovely's own logs and dumps: `Mods/lovely/`.
- Save data: the mod switches LÖVE's save identity to `balatro-sim-live`, so
  everything the game writes goes to `AppData/Roaming/balatro-sim-live/`. The
  user's `AppData/Roaming/Balatro/` settings and profiles are never read or
  written. Profile 1 there is the bot's; it is wiped on every boot and gets the
  reference's all-unlocked, all-discovered profile (`core/profile.lua`).

## How it works

- `live/mod/lovely.toml` has one patch: append `live/mod/live.lua` to `main.lua`.
- `live.lua`, when `BALATRO_SIM_LIVE=1`: sets the save identity, loads `core/`
  before `love.load` and applies the reference profile exactly as the headless
  boot does (`core/profile.lua`: `boot_settings()` as `settings.jkr`, flags
  before and after `love.load`, then settings and the unlock-all profile), seeds
  `math.random` with 0 as the reference does,
  then wraps `love.update` with the protocol's `pre_update`/`update` hooks and
  a non-blocking LuaSocket server polled every frame. One client, one request
  at a time; an action is answered only when the protocol says it has completed
  and the event queue has settled (`core/protocol.lua`). Extra command: `quit`.

## Playing a policy

`cd rl && uv run python -m balatro_rl.live --policy ../runs/X --seeds 3` plays a
checkpoint (or `greedy` / `random`) in the real game with the engine env in
lockstep: every engine action is sent, and after each decision the game's
public state (state, ante, money, chips, hands/discards left, hand cards,
Jokers) must equal the engine's. 2026-10-30: 7 games (greedy and random
baselines) in lockstep to game over.

## Evidence

- **Unmodified client:** `main.lua` loads the vanilla Steam Balatro v1.0.1o
  installation followed only by `live/mod/live.lua` (TCP lockstep bridge) in an
  isolated save directory.
- **Lockstep Endless verification:** Running `m9-exit-g1` on fresh Plasma Deck
  White Stake Endless seed `R972MZ7Y` executed **332 decisions (367 live game
  actions across all 12 action types)**, cleared Ante 8, auto-dismissed the win
  overlay into Endless Mode, and reached **Ante 12 (`3.55e8` single hand) with
  0 divergences** (`ok: true`, `in_lockstep: 1`).

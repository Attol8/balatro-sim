-- The reference profile, shared by every host (headless and the live mod):
--   flags()    G.F_* feature flags; set before Game:start_up (love.load) runs
--   settings() G.SETTINGS values; top-level scalars must be in place before
--              Game:start_up (headless writes them as settings.jkr), nested tables
--              are merged afterwards by apply_settings()
--   apply()    all content unlocked and discovered, as BalatroBot's all-unlocked
--              profile does it (balatrobot dev settings.lua: setup, bb_force_unlock);
--              call once prototypes are loaded, on the bot's own profile slot (the live
--              mod must never use the user's slots)
-- Only tutorial_complete/tutorial_progress and skip_splash change what is played;
-- GAMESPEED and the rest change timing and looks, never which events run.
local M = {}

function M.flags()
  return {
    F_SKIP_TUTORIAL = true,
    F_ENGLISH_ONLY = true,
    F_NO_ACHIEVEMENTS = true,
    F_SOUND_THREAD = false,
    F_MUTE = true,
    F_VERBOSE = false,
  }
end

function M.apply_flags()
  for k, v in pairs(M.flags()) do G[k] = v end
end

function M.settings()
  return {
    tutorial_complete = true,
    tutorial_progress = {completed_parts = {}},
    skip_splash = 'Yes',
    GAMESPEED = 4,
    reduced_motion = true,
    screenshake = 0,
    crashreports = false,
    language = 'en-us',
    current_setup = 'New Run',
    SOUND = {volume = 0, music_volume = 0, game_sounds_volume = 0},
    GRAPHICS = {shadows = 'Off', crt = 0, bloom = 0},
  }
end

-- Top-level scalar settings plus tutorial_progress: what a settings.jkr would carry.
function M.boot_settings()
  local out = {}
  for k, v in pairs(M.settings()) do
    if type(v) ~= 'table' or k == 'tutorial_progress' then out[k] = v end
  end
  return out
end

local function merge(dst, src)
  for k, v in pairs(src) do
    if type(v) == 'table' and type(dst[k]) == 'table' then merge(dst[k], v) else dst[k] = v end
  end
end

function M.apply_settings()
  merge(G.SETTINGS, M.settings())
end

local function force_unlock()
  for _, centers in ipairs({G.P_CENTERS, G.P_BLINDS, G.P_TAGS}) do
    for _, v in pairs(centers) do
      if not v.demo and not v.wip then
        v.alerted = true
        v.discovered = true
        v.unlocked = true
      end
    end
  end
end
M.force_unlock = force_unlock

-- Settings that change play (not just speed or looks): tutorial done.
function M.apply()
  M.apply_flags()
  G.SETTINGS.tutorial_complete = true
  G.PROFILES[G.SETTINGS.profile].all_unlocked = true
  force_unlock()
  if not M.hooked then
    M.hooked = true
    local init_item_prototypes = Game.init_item_prototypes
    Game.init_item_prototypes = function(self)
      init_item_prototypes(self)
      if G.PROFILES[G.SETTINGS.profile] and G.PROFILES[G.SETTINGS.profile].all_unlocked then force_unlock() end
    end
  end
end

return M

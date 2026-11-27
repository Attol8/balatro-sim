-- Reference core: actions, legality, state and protocol for Balatro build 17459173.
-- Environment-agnostic: it uses only the game's globals (G, G.FUNCS, Event, ...) and
-- standard LuaJIT, so it runs unchanged headless (reference/harness/headless) and
-- inside the real game (the live mod).
--
-- The host loads this chunk with a loader for files under reference/harness/core:
--   local REF = assert(loadfile(dir..'/core/init.lua'))(function(rel)
--     return assert(loadfile(dir..'/core/'..rel..'.lua'))
--   end)
-- Each module chunk is called with REF as its only argument.

local load_chunk = assert(..., 'core/init.lua needs a loader function')

local REF = {loaded = {}}
function REF.require(name)
  local m = REF.loaded[name]
  if m == nil then
    m = load_chunk(name)(REF)
    REF.loaded[name] = m
  end
  return m
end

REF.json = REF.require('json')
REF.profile = REF.require('profile')
REF.actions = REF.require('actions')
REF.legal = REF.require('legal')
REF.state = REF.require('state')
REF.protocol = REF.require('protocol')
return REF


-- balatro-sim live mod (appended to main.lua by Lovely; see live/mod/lovely.toml).
-- Inert unless BALATRO_SIM_LIVE=1. When on, it serves the reference protocol
-- (reference/harness/core, copied next to this file as core/) as JSON lines over
-- TCP on 127.0.0.1, one request at a time, polled from love.update.
do
  local LIVE_DIR = [[{{lovely:live_dir}}]]

  if os.getenv('BALATRO_SIM_LIVE') == '1' then
    local socket = require('socket')
    local PORT = tonumber(os.getenv('BALATRO_SIM_PORT') or '') or 12347
    local GAMESPEED = tonumber(os.getenv('BALATRO_SIM_GAMESPEED') or '') or 4

    -- Own save directory (%APPDATA%/balatro-sim-live): the user's settings and
    -- profiles are never read or written. Profile 1 there is the bot's, wiped on
    -- every boot so it starts as fresh as the reference's.
    love.filesystem.setIdentity('balatro-sim-live')
    for _, f in ipairs({'profile.jkr', 'meta.jkr', 'save.jkr', 'unlock_notify.jkr'}) do
      love.filesystem.remove('1/'..f)
    end
    -- The reference core loads before love.load (it only needs G), and the
    -- profile's settings and flags are set exactly as the headless boot does.
    REF = assert(loadfile(LIVE_DIR..'/core/init.lua'))(function(rel)
      return assert(loadfile(LIVE_DIR..'/core/'..rel..'.lua'))
    end)
    love.filesystem.write('settings.jkr', STR_PACK(REF.profile.boot_settings()))
    REF.profile.apply_flags()
    -- The reference's global math.random seed (it pins os.time() to 0).
    G.SEED = 0
    math.randomseed(G.SEED)

    local LIVE = {ready = false}
    BALATRO_SIM_LIVE = LIVE

    local function log(...)
      print('[balatro-sim-live]', ...)
    end

    local server, client, pending = nil, nil, ''

    local function send(obj)
      if not client then return end
      client:settimeout(5)
      local ok, e = client:send(REF.json.encode(obj)..'\n')
      client:settimeout(0)
      if not ok then
        log('send failed: '..tostring(e))
        client:close()
        client, pending = nil, ''
      end
    end

    local function poll()
      if not LIVE.ready then
        if G.STATE == G.STATES.MENU and G.MAIN_MENU_UI then
          LIVE.ready = true
          log('ready on port '..PORT)
        else
          return
        end
      end
      if not client then
        local c = server:accept()
        if not c then return end
        client, pending = c, ''
        client:settimeout(0)
        client:setoption('tcp-nodelay', true)
        send({ok = true, ready = true, version = G.VERSION, luajit = jit.version, host = 'live'})
      end
      if REF.protocol.busy() then return end
      local line, err, partial = client:receive('*l', pending)
      if not line then
        if err == 'timeout' then
          pending = partial or pending
        else -- 'closed', or a reset/error from a peer that went away (Wine reports several)
          log('client gone: '..tostring(err))
          client:close()
          client, pending = nil, ''
        end
        return
      end
      pending = ''
      if not line:match('%S') then return end
      local ok, req = pcall(REF.json.decode, line)
      if not ok then
        return send({ok = false, error = REF.actions.err('BAD_REQUEST', 'bad JSON: '..tostring(req))})
      end
      REF.protocol.submit(req, send)
    end

    local love_load = love.load
    function love.load(...)
      love_load(...)
      REF.profile.apply_flags()
      REF.profile.apply_settings()
      REF.profile.apply()
      G.SETTINGS.GAMESPEED = GAMESPEED
      REF.protocol.commands.quit = function()
        REF.protocol.finish({ok = true})
        love.event.quit()
      end
      server = assert(socket.bind('127.0.0.1', PORT))
      server:settimeout(0)
      log('listening on 127.0.0.1:'..PORT..', waiting for the main menu')
    end

    -- The same per-frame hooks the headless harness puts around love.update.
    local love_update = love.update
    function love.update(dt)
      if REF and server then
        local ok, e = pcall(poll)
        if not ok then log('poll error: '..tostring(e)) end
        REF.protocol.pre_update()
      end
      love_update(dt)
      if REF and server then REF.protocol.update() end
    end
  end
end

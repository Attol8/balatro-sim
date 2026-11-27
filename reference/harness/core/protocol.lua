-- Command protocol, shared by the headless server and the live mod.
--
-- The host feeds decoded requests to submit(req, reply) and calls, every frame,
--   pre_update()  before love.update (upstream BalatroBot's check_game_over slot)
--   update()      after love.update
-- reply(resp) is called exactly once per request, possibly frames later. Requests are
-- handled one at a time; submit() while busy() is an error.
--
-- An action is answered only after it has completed (BalatroBot's completion event
-- fired) and the game has settled: no pending events except the run's perpetual
-- background updater, or the game is paused (game over, overlays).
local REF = ...
local A = REF.require('actions')
local STATE = REF.require('state')
local LEGAL = REF.require('legal')

local P = {}
P.MAX_ACTION_FRAMES = 20000
P.MAX_SETTLE_FRAMES = 2000

-- Events that never complete by design: Game:start_run's background-spin updater
-- (game.lua:2298 in build 17459173). Keyed by source file name and line defined.
P.PERPETUAL = {['game.lua:2298'] = true}
local function perpetual(ev)
  local info = debug.getinfo(ev.func, 'S')
  return P.PERPETUAL[(info.short_src:match('[^/\\]*$') or '')..':'..info.linedefined]
end

function P.idle()
  if G.SETTINGS.paused or G.STATE == G.STATES.GAME_OVER then return true end
  for _, q in pairs(G.E_MANAGER.queues) do
    for _, ev in ipairs(q) do
      -- no_delete events still count: stop_use()'s STOP_USE countdown is no_delete.
      if not perpetual(ev) then return false end
    end
  end
  return true
end

-- BalatroBot's request validator (src/lua/core/validator.lua).
local function is_integer(v) return type(v) == 'number' and math.floor(v) == v end
local function is_array(v)
  if type(v) ~= 'table' then return false end
  local count = 0
  for k in pairs(v) do
    count = count + 1
    if type(k) ~= 'number' or k ~= count then return false end
  end
  return true
end
local function validate(args, schema)
  if type(args) ~= 'table' then return false, 'Arguments must be a table' end
  for name, f in pairs(schema) do
    local v = args[name]
    if f.required and v == nil then return false, "Missing required field '"..name.."'" end
    if v ~= nil then
      if f.type == 'integer' then
        if not is_integer(v) then return false, "Field '"..name.."' must be an integer" end
      elseif f.type == 'array' then
        if not is_array(v) then return false, "Field '"..name.."' must be an array" end
        for i, item in ipairs(v) do
          if not (f.items == 'integer' and is_integer(item) or type(item) == f.items) then
            return false, "Field '"..name.."' array item at index "..(i - 1).." must be of type "..f.items
          end
        end
      elseif type(v) ~= f.type then
        return false, "Field '"..name.."' must be of type "..f.type
      end
    end
  end
  return true
end

-- Starts one action. Returns an error table, or nil once execution has begun; the
-- job then completes in update().
local function start_action(job, name, args)
  local d = A.defs[name]
  if not d then return A.err('BAD_REQUEST', 'Unknown method: '..tostring(name)) end
  args = args or {}
  local ok, msg = validate(args, d.schema or {})
  if not ok then return A.err('BAD_REQUEST', msg) end
  if d.requires_state then
    local in_state = false
    for _, s in ipairs(d.requires_state) do if G.STATE == s then in_state = true end end
    if not in_state then
      local names = {}
      for _, s in ipairs(d.requires_state) do names[#names+1] = STATE.state_name(s) end
      return A.err('INVALID_STATE', "Method '"..name.."' requires one of these states: "..table.concat(names, ', '))
    end
  end
  job.action, job.response, job.frames, job.settle_frames = name, nil, 0, 0
  local ok2, e = pcall(d.execute, args, function(r) if job.response == nil then job.response = r end end)
  if not ok2 then return A.err('INTERNAL_ERROR', tostring(e)) end
  return nil
end

local function state_opts(req)
  return {run = req.run ~= false, public = req.public ~= false, hidden = req.hidden ~= false}
end

local job = nil

local function finish(resp)
  local j = job
  job = nil
  if j.req.id ~= nil and resp.id == nil then resp.id = j.req.id end
  j.reply(resp)
end

local function fail(e) finish({ok = false, error = e, state = STATE.state_name(G.STATE)}) end

-- For host-registered commands (P.commands[name] = function(req) ... P.finish(resp) end).
P.finish = finish
P.fail = fail
P.state_opts = state_opts

-- Runs the job's next queued action, or answers with the state when none are left.
local function advance()
  local nxt = table.remove(job.queue, 1)
  if not nxt then return finish({ok = true, state = STATE.full(state_opts(job.req))}) end
  local e = start_action(job, nxt[1], nxt[2])
  if e then return fail(e) end
  -- Validation failures answer synchronously, without running a frame.
  if type(job.response) == 'table' and job.response.message then fail(job.response) end
end

P.commands = {}

-- new_run {seed, deck = "b_red", stake = "stake_white" | 1-8}: menu if needed, then start.
function P.commands.new_run(req)
  local stake = req.stake or 'stake_white'
  if type(stake) == 'number' then
    for k, v in pairs(G.P_STAKES) do if v.order == stake then stake = k end end
  end
  if G.STATE ~= G.STATES.MENU then job.queue[#job.queue+1] = {'menu', {}} end
  job.queue[#job.queue+1] = {'start', {deck = req.deck or 'b_red', stake = stake, seed = req.seed}}
  advance()
end

-- step {action, params}
function P.commands.step(req)
  job.queue[1] = {req.action, req.params or {}}
  advance()
end

function P.commands.state(req)
  finish({ok = true, state = STATE.full(state_opts(req))})
end

function P.commands.legal(req)
  finish({ok = true, state = STATE.state_name(G.STATE), legal = LEGAL.legal()})
end

function P.busy() return job ~= nil end

function P.submit(req, reply)
  if job then
    reply({ok = false, error = A.err('INTERNAL_ERROR', 'busy'), id = req and req.id})
    return
  end
  if type(req) ~= 'table' then
    reply({ok = false, error = A.err('BAD_REQUEST', 'request must be a JSON object')})
    return
  end
  local cmd = P.commands[req.cmd]
  if not cmd then
    reply({ok = false, error = A.err('BAD_REQUEST', 'unknown cmd: '..tostring(req.cmd)), id = req.id})
    return
  end
  job = {req = req, reply = reply, queue = {}}
  local ok, e = pcall(cmd, req)
  if not ok and job then fail(A.err('INTERNAL_ERROR', tostring(e))) end
end

function P.pre_update()
  A.check_game_over()
end

function P.update()
  if not job or not job.action then return end
  local ok, e = pcall(function()
    if job.response == nil then
      job.frames = job.frames + 1
      if job.frames > P.MAX_ACTION_FRAMES then
        return fail(A.err('INTERNAL_ERROR', job.action..' did not complete in '..P.MAX_ACTION_FRAMES..' frames'))
      end
      return
    end
    if type(job.response) == 'table' and job.response.message then
      return fail(job.response)
    end
    if not P.idle() and job.settle_frames < P.MAX_SETTLE_FRAMES then
      job.settle_frames = job.settle_frames + 1
      return
    end
    job.action = nil
    advance()
  end)
  if not ok and job then fail(A.err('INTERNAL_ERROR', tostring(e))) end
end

return P

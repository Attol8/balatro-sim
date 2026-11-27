-- State views. Environment-agnostic; see docs/contracts/state.md.
--   run       the game's own save table (save_run() without its file side effects)
--   public    what a player can see, structured
--   hidden    what a player cannot: draw order, RNG state, face-down identities
--   hash      64-bit hash of the canonical JSON of run
--   hash_norm the same with card counters (sort_id, playing_card, unique_val) replaced
--             by their rank in the run: they are process-global, so live and reference differ
local REF = ...
local json = REF.require('json')
local bit = require 'bit'

local M = {}

local function state_name(st)
  for k, v in pairs(G.STATES) do if v == st then return k end end
  return tostring(st)
end
M.state_name = state_name

function M.run_table()
  local cardAreas = {}
  for k, v in pairs(G) do
    if type(v) == 'table' and v.is and v:is(CardArea) then
      local ser = v:save()
      if ser then
        -- Not in Card:save(): unique_val breaks ties in get_highest / sorts.
        for i, c in ipairs(v.cards) do ser.cards[i].unique_val = c.unique_val end
        cardAreas[k] = ser
      end
    end
  end
  local tags = {}
  for k, v in ipairs(G.GAME.tags or {}) do
    if type(v) == 'table' and v.is and v:is(Tag) then
      local ser = v:save()
      if ser then tags[k] = ser end
    end
  end
  return recursive_table_cull{
    cardAreas = cardAreas,
    tags = tags,
    GAME = G.GAME,
    STATE = G.STATE,
    BLIND = G.GAME.blind and G.GAME.blind:save() or nil,
    BACK = G.GAME.selected_back and G.GAME.selected_back:save() or nil,
  }
end

-- Two 32-bit FNV-1a lanes: a 64-bit hex digest.
local function hash64(s)
  local h1, h2 = 0x811c9dc5, 0x6c62272e
  for i = 1, #s do
    local b = s:byte(i)
    h1 = bit.tobit(bit.bxor(h1, b) * 16777619)
    h2 = bit.rol(bit.tobit(bit.bxor(h2, b + 0x5b) * 16777619), 5)
  end
  return bit.tohex(h1)..bit.tohex(h2)
end
M.hash64 = hash64

-- Counters ranked separately: a card's sort_id, its playing_card index, the
-- playing_card in its creation params (a global counter, unlike the former), and
-- unique_val (1 - ID/1603301, from the global node counter).
local ID_KEYS = {sort_id = true, playing_card = true, unique_val = true}
local function ns(parent, k) return parent == 'params' and 'params.'..k or k end
local function normalize_ids(run)
  local seen = {}
  local function collect(t, parent)
    for k, v in pairs(t) do
      if ID_KEYS[k] and type(v) == 'number' then
        local n = ns(parent, k)
        seen[n] = seen[n] or {}
        seen[n][v] = true
      elseif type(v) == 'table' then collect(v, k) end
    end
  end
  collect(run)
  local rank = {}
  for n, set in pairs(seen) do
    local vals = {}
    for v in pairs(set) do vals[#vals+1] = v end
    table.sort(vals)
    rank[n] = {}
    for i, v in ipairs(vals) do rank[n][v] = i end
  end
  local function copy(t, parent)
    local out = {}
    for k, v in pairs(t) do
      if ID_KEYS[k] and type(v) == 'number' then out[k] = rank[ns(parent, k)][v]
      elseif type(v) == 'table' then out[k] = copy(v, k)
      else out[k] = v end
    end
    return out
  end
  return copy(run)
end

-- Public card view. A face-down card shows only its id (and that it is face down),
-- except in the deck, whose composition is public (listed by id, not draw order).
local function card_view(card, reveal)
  if card.facing == 'back' and not reveal then return {id = card.sort_id, facing = 'back'} end
  local ab = card.ability or {}
  local v = {
    id = card.sort_id,
    key = card.config.center_key,
    card = card.config.card_key,
    set = ab.set,
    rank = card.base and card.base.value or nil,
    suit = card.base and card.base.suit or nil,
    edition = card.edition and card.edition.type or nil,
    seal = card.seal,
    eternal = ab.eternal or nil,
    perishable = ab.perishable and ab.perish_tally or nil,
    rental = ab.rental or nil,
    debuff = card.debuff or nil,
    highlighted = card.highlighted or nil,
    facing = card.facing,
    cost = card.cost,
    sell_cost = card.sell_cost,
    ability = recursive_table_cull(ab),
  }
  return v
end

local function area_view(area, opts)
  if not area or not area.cards then return nil end
  opts = opts or {}
  local cards = {}
  for i, c in ipairs(area.cards) do cards[i] = card_view(c, opts.reveal) end
  if opts.sort then table.sort(cards, function(a, b) return a.id < b.id end) end
  return {
    limit = area.config and area.config.card_limit,
    highlighted_limit = area.config and area.config.highlighted_limit,
    count = #cards,
    cards = cards,
  }
end

function M.public()
  local g = G.GAME
  local p = {
    state = state_name(G.STATE),
    won = g.won or false,
    seed = g.pseudorandom and g.pseudorandom.seed,
    stake = g.stake,
    back = g.selected_back and g.selected_back.effect and g.selected_back.effect.center.key,
    ante = g.round_resets and g.round_resets.ante,
    round = g.round,
    money = g.dollars,
    bankrupt_at = g.bankrupt_at,
    round_chips = g.chips,
    hands_left = g.current_round and g.current_round.hands_left,
    discards_left = g.current_round and g.current_round.discards_left,
    reroll_cost = g.current_round and g.current_round.reroll_cost,
    pack_choices = REF.actions.is_pack_state(G.STATE) and g.pack_choices or nil,
    current_round = g.current_round and recursive_table_cull(g.current_round),
    round_resets = g.round_resets and recursive_table_cull(g.round_resets),
    blind_on_deck = g.blind_on_deck,
    vouchers = {},
    tags = {},
    hands = {},
  }
  if g.blind and G.STATE ~= G.STATES.MENU then
    local b = g.blind
    p.blind = {key = b.config and b.config.blind and b.config.blind.key, chips = b.chips, dollars = b.dollars,
      boss = b.boss, disabled = b.disabled, mult = b.mult}
  end
  -- The next shop voucher is drawn at ante start but only seen in the shop.
  if p.current_round and G.STATE ~= G.STATES.SHOP then p.current_round.voucher = nil end
  for k in pairs(g.used_vouchers or {}) do p.vouchers[#p.vouchers+1] = k end
  table.sort(p.vouchers)
  for i, t in ipairs(g.tags or {}) do p.tags[i] = {key = t.key, ability = recursive_table_cull(t.ability or {})} end
  for name, h in pairs(g.hands or {}) do
    p.hands[name] = {level = h.level, chips = h.chips, mult = h.mult, played = h.played,
      played_this_round = h.played_this_round, visible = h.visible}
  end
  p.areas = {
    jokers = area_view(G.jokers),
    consumables = area_view(G.consumeables),
    hand = area_view(G.hand),
    play = area_view(G.play),
    discard = area_view(G.discard, {reveal = true}),
    deck = area_view(G.deck, {reveal = true, sort = true}),
    shop_jokers = area_view(G.shop_jokers),
    shop_vouchers = area_view(G.shop_vouchers),
    shop_booster = area_view(G.shop_booster),
    pack_cards = area_view(G.pack_cards and not G.pack_cards.REMOVED and G.pack_cards or nil),
  }
  return p
end

function M.hidden()
  local h = {deck_order = {}, pseudorandom = G.GAME and G.GAME.pseudorandom or nil, face_down = {},
    next_voucher = G.GAME and G.GAME.current_round and G.GAME.current_round.voucher}
  if G.deck then
    for i = #G.deck.cards, 1, -1 do h.deck_order[#h.deck_order+1] = G.deck.cards[i].sort_id end
  end
  for _, area in ipairs({G.hand, G.jokers, G.consumeables, G.play, G.shop_jokers, G.pack_cards}) do
    if area and area.cards then
      for _, c in ipairs(area.cards) do
        if c.facing == 'back' then h.face_down[#h.face_down+1] = card_view(c, true) end
      end
    end
  end
  return h
end

-- opts: run/public/hidden (default true) choose the parts included.
function M.full(opts)
  opts = opts or {}
  local run = M.run_table()
  local out = {
    state = state_name(G.STATE),
    hash = hash64(json.encode(run)),
    hash_norm = hash64(json.encode(normalize_ids(run))),
    frame = G.FRAMES and G.FRAMES.MOVE,
    ante = G.GAME and G.GAME.round_resets and G.GAME.round_resets.ante,
    round = G.GAME and G.GAME.round,
    money = G.GAME and G.GAME.dollars,
    won = G.GAME and G.GAME.won or false,
  }
  if opts.run ~= false then out.run = run end
  if opts.public ~= false then out.public = M.public() end
  if opts.hidden ~= false then out.hidden = M.hidden() end
  return out
end

return M

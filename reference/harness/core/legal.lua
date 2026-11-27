-- Legal actions: what BalatroBot would accept in the current state, as domains.
-- Each entry is {action = name, params = {...}} for a fully specified action, or
-- {action = name, ...domain} where params are combinatorial (play/discard subsets,
-- consumable targets, permutations). Checks mirror the endpoint validations in
-- actions.lua; an action listed here can still fail where BalatroBot only finds out by
-- calling into the game (can_use_consumeable with the chosen targets).
local REF = ...
local A = REF.require('actions')
local S = G.STATES

local M = {}

local function n(area) return area and area.cards and #area.cards or 0 end

-- Card:check_use() without its "no space" alert (it is the only case it handles).
local function no_space(c)
  return c.ability.name == 'Ankh' and #G.jokers.cards >= G.jokers.config.card_limit
end

local function forced_indices()
  local out = {}
  for i, c in ipairs(G.hand.cards) do
    if c.ability and c.ability.forced_selection then out[#out+1] = i - 1 end
  end
  return out
end

local function add_common(out, st)
  -- sell, use, rearrange are allowed in SELECTING_HAND, SHOP, packs, ROUND_EVAL, BLIND_SELECT
  for i = 1, n(G.jokers) do out[#out+1] = {action = 'sell', params = {joker = i - 1}} end
  for i = 1, n(G.consumeables) do out[#out+1] = {action = 'sell', params = {consumable = i - 1}} end
  local hand_ok = st == S.SELECTING_HAND or A.is_pack_state(st)
  for i, c in ipairs(G.consumeables and G.consumeables.cards or {}) do
    local cons = c.ability.consumeable
    local aura = c.config.center.key == 'c_aura'
    if cons and (cons.max_highlighted ~= nil or aura) then
      if hand_ok and n(G.hand) > 0 then
        out[#out+1] = {action = 'use', consumable = i - 1, hand_size = n(G.hand),
          targets = aura and {min = 1, max = 1} or {min = cons.min_highlighted or 1, max = cons.max_highlighted}}
      end
    elseif c:can_use_consumeable() and not no_space(c) then
      out[#out+1] = {action = 'use', params = {consumable = i - 1}}
    end
  end
  if n(G.jokers) > 1 then out[#out+1] = {action = 'rearrange', field = 'jokers', size = n(G.jokers)} end
  if n(G.consumeables) > 1 then out[#out+1] = {action = 'rearrange', field = 'consumables', size = n(G.consumeables)} end
  if hand_ok and n(G.hand) > 1 then out[#out+1] = {action = 'rearrange', field = 'hand', size = n(G.hand)} end
end

function M.legal()
  local st = G.STATE
  local out = {}
  if st == S.MENU or st == S.GAME_OVER then
    return out
  elseif st == S.BLIND_SELECT then
    out[#out+1] = {action = 'select', params = {}}
    local on_deck = G.GAME.blind_on_deck
    if on_deck and on_deck ~= 'Boss' then out[#out+1] = {action = 'skip', params = {}} end
    local v = G.GAME.used_vouchers
    if (v.v_retcon or (v.v_directors_cut and not G.GAME.round_resets.boss_rerolled))
      and G.GAME.dollars - G.GAME.bankrupt_at - 10 >= 0 then
      out[#out+1] = {action = 'reroll_boss', params = {}}
    end
    add_common(out, st)
  elseif st == S.SELECTING_HAND then
    local dom = {hand_size = n(G.hand), max = G.hand.config.highlighted_limit, forced = forced_indices()}
    -- Public card faces, for test drivers that want to pick sensible plays.
    local faces = {}
    for i, c in ipairs(G.hand.cards) do
      local stone = c.ability.effect == 'Stone Card'
      faces[i] = {rank = (not stone) and c.base.id or 0, suit = c.base.suit, hidden = c.facing == 'back'}
    end
    dom.faces = faces
    out[#out+1] = {action = 'play', cards = dom}
    if G.GAME.current_round.discards_left > 0 then out[#out+1] = {action = 'discard', cards = dom} end
    out[#out+1] = {action = 'sort', params = {by = 'rank'}}
    out[#out+1] = {action = 'sort', params = {by = 'suit'}}
    add_common(out, st)
  elseif st == S.SHOP then
    out[#out+1] = {action = 'next_round', params = {}}
    local money = G.GAME.dollars - G.GAME.bankrupt_at
    local cost = G.GAME.current_round.reroll_cost or 0
    if not (cost > 0 and money < cost) then out[#out+1] = {action = 'reroll', params = {}} end
    for i, c in ipairs(G.shop_jokers and G.shop_jokers.cards or {}) do
      if not (c.cost > 0 and c.cost > money) then
        local set = c.ability.set
        local ok = true
        if set == 'Joker' then
          ok = n(G.jokers) < G.jokers.config.card_limit + (c.ability.card_limit or 0) - (c.ability.extra_slots_used or 0)
        elseif set == 'Planet' or set == 'Tarot' or set == 'Spectral' then
          ok = n(G.consumeables) < G.consumeables.config.card_limit + (c.ability.card_limit or 0) - (c.ability.extra_slots_used or 0)
        end
        if ok then out[#out+1] = {action = 'buy', params = {card = i - 1}} end
        if c.ability.consumeable ~= nil and c:can_use_consumeable() then
          out[#out+1] = {action = 'buy_and_use', params = {card = i - 1}}
        end
      end
    end
    for i, c in ipairs(G.shop_vouchers and G.shop_vouchers.cards or {}) do
      if not (c.cost > 0 and c.cost > money) then out[#out+1] = {action = 'buy', params = {voucher = i - 1}} end
    end
    for i, c in ipairs(G.shop_booster and G.shop_booster.cards or {}) do
      if not (c.cost > 0 and c.cost > money) then out[#out+1] = {action = 'buy', params = {pack = i - 1}} end
    end
    add_common(out, st)
  elseif A.is_pack_state(st) then
    out[#out+1] = {action = 'pack', params = {skip = true}}
    for i, c in ipairs(G.pack_cards and G.pack_cards.cards or {}) do
      local ok = true
      if c.ability.set == 'Joker' then
        ok = n(G.jokers) < G.jokers.config.card_limit + (c.ability.card_limit or 0) - (c.ability.extra_slots_used or 0)
      end
      local key = c.config.center.key
      local req = A.get_consumable_target_requirements(key)
      if req and req.requires_joker and n(G.jokers) == 0 then ok = false end
      -- Untargeted consumables must be usable now (the game's own pack button rule).
      if ok and not (req and req.min) and c.ability.consumeable and not c:can_use_consumeable() then ok = false end
      if ok and no_space(c) then ok = false end
      if ok then
        if req and req.min then
          out[#out+1] = {action = 'pack', card = i - 1, targets = {min = req.min, max = req.max}, hand_size = n(G.hand)}
        else
          out[#out+1] = {action = 'pack', params = {card = i - 1}}
        end
      end
    end
    add_common(out, st)
  elseif st == S.ROUND_EVAL then
    out[#out+1] = {action = 'cash_out', params = {}}
    add_common(out, st)
  end
  return out
end

return M

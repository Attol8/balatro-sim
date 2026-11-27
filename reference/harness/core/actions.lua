-- BalatroBot's actions on the vanilla game.
--
-- Ported from coder/balatrobot branch dev @ 4b6e586 (src/lua/endpoints/*.lua, MIT).
-- Each action validates exactly as the endpoint does, calls the same G.FUNCS, and
-- queues the same completion Event (same trigger/blocking/blockable flags) whose
-- callback ends the action. Differences from upstream, all forced by vanilla:
--   * Steamodded's single G.STATES.SMODS_BOOSTER_OPENED is vanilla's five pack
--     states (PACK_STATES below).
--   * SMODS.OPENED_BOOSTER.config.center.draw_hand is true exactly for Arcana and
--     Spectral packs, which in vanilla are TAROT_PACK and SPECTRAL_PACK.
-- Log calls are dropped. Upstream answers with its gamestate payload; here an action
-- ends by calling send_response(true), at the moment the endpoint would answer, or
-- send_response(err) on a validation failure. The caller (protocol.lua) builds state.
-- Environment-agnostic: only the game's own globals are used.

local REF = ...
local BB_GAMESTATE = REF.require('vendor/balatrobot/gamestate')

local ERROR_NAMES = {
  INTERNAL_ERROR = 'INTERNAL_ERROR',
  BAD_REQUEST = 'BAD_REQUEST',
  INVALID_STATE = 'INVALID_STATE',
  NOT_ALLOWED = 'NOT_ALLOWED',
}

local A = {}

-- Upstream's gamestate.on_game_over / check_game_over (called before love.update).
A.on_game_over = nil
function A.check_game_over()
  if A.on_game_over and G.STATE == G.STATES.GAME_OVER then
    local cb = A.on_game_over
    A.on_game_over = nil
    cb(true)
  end
end

-- The parts of upstream's get_gamestate() that buy/buy_and_use validate against,
-- computed the same way (extract_area / extract_card) without building card UI text.
local function card_set(card)
  local set = 'DEFAULT'
  if card.ability and card.ability.set then
    local s = card.ability.set
    if s == 'Joker' then set = 'JOKER' elseif s == 'Tarot' then set = 'TAROT'
    elseif s == 'Planet' then set = 'PLANET' elseif s == 'Spectral' then set = 'SPECTRAL'
    elseif s == 'Voucher' then set = 'VOUCHER' elseif s == 'Booster' then set = 'BOOSTER'
    elseif card.ability.effect and card.ability.effect ~= 'Base' then set = 'ENHANCED' end
  end
  return set
end
local function area_view(area)
  if not area then return nil end
  local cards = {}
  for i, card in pairs(area.cards or {}) do
    cards[i] = {set = card_set(card), cost = {buy = card.cost or 0, sell = card.sell_cost or 0},
      label = card.label or '', name = card.name}
  end
  return {count = (area.config and area.config.card_count) or 0, limit = (area.config and area.config.card_limit) or 0, cards = cards}
end
local function shop_view()
  local used = {}
  for k in pairs(G.GAME.used_vouchers or {}) do used[k] = true end
  return {
    money = G.GAME.dollars or 0,
    used_vouchers = used,
    jokers = area_view(G.jokers),
    consumables = area_view(G.consumeables),
    shop = area_view(G.shop_jokers),
    vouchers = area_view(G.shop_vouchers),
    packs = area_view(G.shop_booster),
  }
end

local S = G.STATES
local PACK_STATES = {S.TAROT_PACK, S.PLANET_PACK, S.SPECTRAL_PACK, S.STANDARD_PACK, S.BUFFOON_PACK}
local function is_pack_state(st)
  for _, v in ipairs(PACK_STATES) do if st == v then return true end end
  return false
end
A.is_pack_state = is_pack_state
local function pack_needs_hand() return G.STATE == S.TAROT_PACK or G.STATE == S.SPECTRAL_PACK end

local function with_packs(list)
  local out = {}
  for _, v in ipairs(list) do
    if v == 'PACK' then for _, p in ipairs(PACK_STATES) do out[#out+1] = p end
    else out[#out+1] = v end
  end
  return out
end

local function err(name, message) return {message = message, name = ERROR_NAMES[name]} end

A.defs = {}
local function def(d) A.defs[d.name] = d end

-- start ---------------------------------------------------------------------
def{
  name = 'start',
  schema = {deck = {type = 'string'}, stake = {type = 'string'}, seed = {type = 'string'}},
  requires_state = {S.MENU},
  execute = function(args, send_response)
    if args.deck == nil then return send_response(err('BAD_REQUEST', "Missing required field 'deck'")) end
    if args.stake == nil then return send_response(err('BAD_REQUEST', "Missing required field 'stake'")) end
    local stake_data = G.P_STAKES[args.stake]
    if not stake_data then
      return send_response(err('BAD_REQUEST', 'Expected a stake_* key from G.P_STAKES (e.g. stake_white, stake_red). Got: '..tostring(args.stake)))
    end
    local stake_number = stake_data.order or stake_data.stake_level
    local deck_center = G.P_CENTERS and G.P_CENTERS[args.deck]
    if not deck_center or deck_center.set ~= 'Back' then
      return send_response(err('BAD_REQUEST', 'Expected a b_* deck key from G.P_CENTERS (e.g. b_red, b_blue). Got: '..tostring(args.deck)))
    end

    G.FUNCS.setup_run({config = {}})
    G.FUNCS.exit_overlay_menu()

    local deck_found = false
    for _, deck_data in pairs(G.P_CENTER_POOLS.Back) do
      if deck_data.key == args.deck then
        G.GAME.selected_back:change_to(deck_data)
        G.GAME.viewed_back:change_to(deck_data)
        deck_found = true
        break
      end
    end
    if not deck_found then return send_response(err('INTERNAL_ERROR', 'Deck not found in game data: '..args.deck)) end

    local run_params = {stake = stake_number}
    if args.seed then run_params.seed = args.seed end
    G.FUNCS.start_run(nil, run_params)

    G.E_MANAGER:add_event(Event({
      no_delete = true,
      trigger = 'condition',
      blocking = false,
      func = function()
        local done = (G.GAME.blind_on_deck ~= nil and G.blind_select_opts ~= nil
          and G.blind_select_opts['small']:get_UIE_by_ID('tag_Small') ~= nil)
        if done then send_response(true) end
        return done
      end,
    }))
  end,
}

-- menu ----------------------------------------------------------------------
def{
  name = 'menu',
  requires_state = nil,
  execute = function(_, send_response)
    if G.STATE ~= S.MENU then G.FUNCS.go_to_menu({}) end
    G.E_MANAGER:add_event(Event({
      no_delete = true,
      trigger = 'condition',
      blocking = true,
      func = function()
        local done = G.STATE == S.MENU and G.MAIN_MENU_UI
        if done then send_response(true) end
        return done
      end,
    }))
  end,
}

-- select --------------------------------------------------------------------
def{
  name = 'select',
  requires_state = {S.BLIND_SELECT},
  execute = function(_, send_response)
    local current_blind = G.GAME.blind_on_deck
    assert(current_blind ~= nil, 'select() called with no blind on deck')
    local blind_pane = G.blind_select_opts[string.lower(current_blind)]
    assert(blind_pane ~= nil, 'select() blind pane not found: '..current_blind)
    local select_button = blind_pane:get_UIE_by_ID('select_blind_button')
    assert(select_button ~= nil, 'select() select button not found: '..current_blind)
    G.FUNCS.select_blind(select_button)
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        local done = G.STATE == S.SELECTING_HAND and G.hand ~= nil
        if done then send_response(true) end
        return done
      end,
    }))
  end,
}

-- skip ----------------------------------------------------------------------
def{
  name = 'skip',
  requires_state = {S.BLIND_SELECT},
  execute = function(_, send_response)
    local current_blind = G.GAME.blind_on_deck
    assert(current_blind ~= nil, 'skip() called with no blind on deck')
    local current_blind_key = string.lower(current_blind)
    local blind = BB_GAMESTATE.get_blinds_info()[current_blind_key]
    assert(blind ~= nil, 'skip() blind not found: '..current_blind)
    if blind.type == 'BOSS' then
      return send_response(err('NOT_ALLOWED', 'Cannot skip Boss blind. Use `select` to select and play the boss blind.'))
    end
    local blind_pane = G.blind_select_opts[current_blind_key]
    assert(blind_pane ~= nil, 'skip() blind pane not found: '..current_blind)
    local tag_element = blind_pane:get_UIE_by_ID('tag_'..current_blind)
    assert(tag_element ~= nil, 'skip() tag element not found: '..current_blind)
    local skip_button = tag_element.children[2]
    assert(skip_button ~= nil, 'skip() skip button not found: '..current_blind)
    G.FUNCS.skip_blind(skip_button)
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = true,
      func = function()
        local blinds = BB_GAMESTATE.get_blinds_info()
        local done = (G.STATE == S.BLIND_SELECT and G.GAME.blind_on_deck ~= nil
          and G.blind_select_opts ~= nil and blinds[current_blind_key].status == 'SKIPPED')
        if done then send_response(true) end
        return done
      end,
    }))
  end,
}

-- play / discard shared validation ---------------------------------------------
local function select_cards(args, verb, send_response)
  if #args.cards == 0 then
    send_response(err('BAD_REQUEST', 'Must provide at least one card to '..verb)); return false
  end
  if verb == 'discard' and G.GAME.current_round.discards_left <= 0 then
    send_response(err('BAD_REQUEST', 'No discards left. Play cards using `play` instead.')); return false
  end
  if #args.cards > G.hand.config.highlighted_limit then
    send_response(err('BAD_REQUEST', 'You can only '..verb..' '..G.hand.config.highlighted_limit..' cards. Provide fewer card indices.'))
    return false
  end
  for _, card_index in ipairs(args.cards) do
    if not G.hand.cards[card_index + 1] then
      send_response(err('BAD_REQUEST', 'Invalid card index: '..card_index)); return false
    end
  end
  for i = 1, #G.hand.cards do
    local card = G.hand.cards[i]
    if card.ability and card.ability.forced_selection then
      local included = false
      for _, card_index in ipairs(args.cards) do
        if card_index + 1 == i then included = true; break end
      end
      if not included then
        send_response(err('BAD_REQUEST', 'Card at index '..(i - 1)..' is forced-selected by the boss blind. Include it in your '..verb..'.'))
        return false
      end
    end
  end
  for i = #G.hand.highlighted, 1, -1 do
    if not G.hand.highlighted[i].ability.forced_selection then
      G.hand.highlighted[i]:highlight(false)
      table.remove(G.hand.highlighted, i)
    end
  end
  for _, card_index in ipairs(args.cards) do
    if not G.hand.cards[card_index + 1].highlighted then G.hand.cards[card_index + 1]:click() end
  end
  return true
end

-- play ----------------------------------------------------------------------
def{
  name = 'play',
  schema = {cards = {type = 'array', required = true, items = 'integer'}},
  requires_state = {S.SELECTING_HAND},
  execute = function(args, send_response)
    if not select_cards(args, 'play', send_response) then return end
    local play_button = UIBox:get_UIE_by_ID('play_button', G.buttons.UIRoot)
    assert(play_button ~= nil, 'play() play button not found')
    G.FUNCS.play_cards_from_highlighted(play_button)

    local hand_played, draw_to_hand = false, false
    A.on_game_over = send_response
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      blockable = false,
      pause_force = true,
      func = function()
        if G.STATE == S.HAND_PLAYED then hand_played = true end
        if G.STATE == S.DRAW_TO_HAND then draw_to_hand = true end
        if G.STATE == S.ROUND_EVAL then
          if not G.round_eval or not G.STATE_COMPLETE or G.CONTROLLER.locked then return false end
          if G.GAME.won and G.OVERLAY_MENU then G.FUNCS.exit_overlay_menu() end
          local has_blind1 = G.round_eval:get_UIE_by_ID('dollar_blind1') ~= nil
          local has_cash_out_button = false
          for _, b in ipairs(G.I.UIBOX) do
            if b:get_UIE_by_ID('cash_out_button') then has_cash_out_button = true; break end
          end
          if has_blind1 and has_cash_out_button then
            send_response(true)
            return true
          end
        end
        if draw_to_hand and hand_played and G.buttons and G.STATE == S.SELECTING_HAND then
          send_response(true)
          return true
        end
        return false
      end,
    }))
  end,
}

-- discard -------------------------------------------------------------------
def{
  name = 'discard',
  schema = {cards = {type = 'array', required = true, items = 'integer'}},
  requires_state = {S.SELECTING_HAND},
  execute = function(args, send_response)
    if not select_cards(args, 'discard', send_response) then return end
    local discard_button = UIBox:get_UIE_by_ID('discard_button', G.buttons.UIRoot)
    assert(discard_button ~= nil, 'discard() discard button not found')
    G.FUNCS.discard_cards_from_highlighted(discard_button)
    local draw_to_hand = false
    G.E_MANAGER:add_event(Event({
      trigger = 'immediate',
      blocking = false,
      blockable = false,
      created_on_pause = true,
      func = function()
        if G.STATE == S.DRAW_TO_HAND then draw_to_hand = true end
        if draw_to_hand and G.buttons and G.STATE == S.SELECTING_HAND then
          send_response(true)
          return true
        end
        return false
      end,
    }))
  end,
}

-- cash_out ------------------------------------------------------------------
def{
  name = 'cash_out',
  requires_state = {S.ROUND_EVAL},
  execute = function(_, send_response)
    G.FUNCS.cash_out({config = {}})
    local num_items = function(area)
      local count = 0
      if area and area.cards then
        for _, v in ipairs(area.cards) do
          if v.children.buy_button and v.children.buy_button.definition then count = count + 1 end
        end
      end
      return count
    end
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        local done = false
        if G.STATE == S.SHOP and G.STATE_COMPLETE then
          done = num_items(G.shop_booster) > 0 or num_items(G.shop_jokers) > 0 or num_items(G.shop_vouchers) > 0
          if done then send_response(true); return done end
        end
        return done
      end,
    }))
  end,
}

-- next_round ----------------------------------------------------------------
def{
  name = 'next_round',
  requires_state = {S.SHOP},
  execute = function(_, send_response)
    G.FUNCS.toggle_shop({})
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        if G.STATE ~= S.BLIND_SELECT then return false end
        if not G.blind_select_opts then return false end
        local blind_pane = G.blind_select_opts[string.lower(G.GAME.blind_on_deck)]
        if not blind_pane then return false end
        if not blind_pane:get_UIE_by_ID('select_blind_button') then return false end
        send_response(true)
        return true
      end,
    }))
  end,
}

-- reroll --------------------------------------------------------------------
def{
  name = 'reroll',
  requires_state = {S.SHOP},
  execute = function(_, send_response)
    local reroll_cost = G.GAME.current_round and G.GAME.current_round.reroll_cost or 0
    local available_money = G.GAME.dollars - G.GAME.bankrupt_at
    if reroll_cost > 0 and available_money < reroll_cost then
      return send_response(err('NOT_ALLOWED', 'Not enough dollars to reroll. Available: '..available_money..', Required: '..reroll_cost))
    end
    G.FUNCS.reroll_shop(nil)
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        local done = G.STATE == S.SHOP
        if done then send_response(true) end
        return done
      end,
    }))
  end,
}

-- reroll_boss ---------------------------------------------------------------
def{
  name = 'reroll_boss',
  requires_state = {S.BLIND_SELECT},
  execute = function(_, send_response)
    local has_retcon = G.GAME.used_vouchers['v_retcon']
    local has_directors_cut = G.GAME.used_vouchers['v_directors_cut']
    if not has_retcon and not has_directors_cut then
      return send_response(err('NOT_ALLOWED', "Reroll Boss Blind requires the Director's Cut or Retcon voucher"))
    end
    if not has_retcon and G.GAME.round_resets.boss_rerolled then
      return send_response(err('NOT_ALLOWED', "Director's Cut allows one Reroll Boss Blind per ante; already used"))
    end
    local available_money = G.GAME.dollars - G.GAME.bankrupt_at
    if (available_money - 10) < 0 then
      return send_response(err('NOT_ALLOWED', 'Not enough dollars to reroll boss. Available: '..available_money..', Required: 10'))
    end
    G.FUNCS.reroll_boss({})
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        local done = G.CONTROLLER.locks.boss_reroll == nil
        if done then send_response(true) end
        return done
      end,
    }))
  end,
}

-- buy -----------------------------------------------------------------------
def{
  name = 'buy',
  schema = {card = {type = 'integer'}, voucher = {type = 'integer'}, pack = {type = 'integer'}},
  requires_state = {S.SHOP},
  execute = function(args, send_response)
    local gamestate = shop_view()
    local area, pos
    local set = 0
    if args.card then area = gamestate.shop; pos = args.card + 1; set = set + 1 end
    if args.voucher then area = gamestate.vouchers; pos = args.voucher + 1; set = set + 1 end
    if args.pack then area = gamestate.packs; pos = args.pack + 1; set = set + 1 end
    if not area then
      return send_response(err('BAD_REQUEST', 'Invalid arguments. You must provide one of: card, voucher, pack'))
    end
    if set > 1 then
      return send_response(err('BAD_REQUEST', 'Invalid arguments. Cannot provide more than one of: card, voucher, or pack'))
    end
    if #area.cards == 0 then
      local msg
      if args.card then msg = 'No jokers/consumables/cards in the shop. Use `reroll` to restock the shop.'
      elseif args.voucher then msg = 'No vouchers to redeem. Defeat boss blind to restock.'
      elseif args.pack then msg = 'No packs to open. Use `next_round` to advance to the next blind and restock the shop.' end
      return send_response(err('BAD_REQUEST', msg))
    end
    if not area.cards[pos] then
      local msg
      if args.card then msg = 'Card index out of range. Index: '..args.card..', Available cards: '..area.count
      elseif args.voucher then msg = 'Voucher index out of range. Index: '..args.voucher..', Available: '..area.count
      else msg = 'Pack index out of range. Index: '..args.pack..', Available: '..area.count end
      return send_response(err('BAD_REQUEST', msg))
    end
    local card = area.cards[pos]
    local available_money = G.GAME.dollars - G.GAME.bankrupt_at
    if card.cost.buy > 0 and card.cost.buy > available_money then
      return send_response(err('BAD_REQUEST', 'Card is not affordable. Cost: '..card.cost.buy..', Available money: '..available_money))
    end
    if card.set == 'JOKER' then
      local live_card = G.shop_jokers.cards[pos]
      local card_limit = (live_card and live_card.ability and live_card.ability.card_limit) or 0
      local extra_slots = (live_card and live_card.ability and live_card.ability.extra_slots_used) or 0
      local effective_limit = gamestate.jokers.limit + card_limit - extra_slots
      if gamestate.jokers.count >= effective_limit then
        return send_response(err('BAD_REQUEST', 'Cannot purchase joker card, joker slots are full. Current: '
          ..gamestate.jokers.count..', Limit: '..gamestate.jokers.limit..'. Sell a joker using `sell` to free a slot.'))
      end
    end
    if card.set == 'PLANET' or card.set == 'SPECTRAL' or card.set == 'TAROT' then
      local live_card = G.shop_jokers.cards[pos]
      local card_limit = (live_card and live_card.ability and live_card.ability.card_limit) or 0
      local extra_slots = (live_card and live_card.ability and live_card.ability.extra_slots_used) or 0
      local effective_limit = gamestate.consumables.limit + card_limit - extra_slots
      if gamestate.consumables.count >= effective_limit then
        return send_response(err('BAD_REQUEST', 'Cannot purchase consumable card, consumable slots are full. Current: '
          ..gamestate.consumables.count..', Limit: '..gamestate.consumables.limit..'. Use `use` to activate a consumable or `sell` to remove one.'))
      end
    end

    local initial_shop_count, initial_dest_count = 0, 0
    local initial_money = gamestate.money
    if args.card then
      initial_shop_count = gamestate.shop.count
      initial_dest_count = gamestate.jokers.count + gamestate.consumables.count
        + (G.deck and G.deck.config and G.deck.config.card_count or 0)
    elseif args.voucher then
      initial_shop_count = gamestate.vouchers.count
      for _ in pairs(gamestate.used_vouchers) do initial_dest_count = initial_dest_count + 1 end
    end

    local btn, voucher_key
    if args.card then btn = G.shop_jokers.cards[pos].children.buy_button.definition
    elseif args.voucher then
      btn = G.shop_vouchers.cards[pos].children.buy_button.definition
      voucher_key = G.shop_vouchers.cards[pos].config.center.key
    elseif args.pack then btn = G.shop_booster.cards[pos].children.buy_button.definition end
    if not btn then return send_response(err('NOT_ALLOWED', 'No buy button found for card')) end

    if args.voucher or args.pack then G.FUNCS.use_card(btn) else G.FUNCS.buy_from_shop(btn) end

    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        local done = false
        if args.card then
          local shop_count = (G.shop_jokers and G.shop_jokers.config and G.shop_jokers.config.card_count or 0)
          local dest_count = (G.jokers and G.jokers.config and G.jokers.config.card_count or 0)
            + (G.consumeables and G.consumeables.config and G.consumeables.config.card_count or 0)
            + (G.deck and G.deck.config and G.deck.config.card_count or 0)
          if shop_count == initial_shop_count - 1 and dest_count == initial_dest_count + 1
            and G.GAME.dollars == initial_money - card.cost.buy and G.STATE == S.SHOP then
            done = true
          end
        elseif args.voucher then
          local shop_count = (G.shop_vouchers and G.shop_vouchers.config and G.shop_vouchers.config.card_count or 0)
          -- Not upstream: upstream waits for #used_vouchers to grow by one, which never
          -- happens when every voucher is redeemed and the empty pool falls back to an
          -- already-redeemed v_blank. Wait for this voucher to be marked redeemed instead.
          if shop_count == initial_shop_count - 1 and G.GAME.used_vouchers[voucher_key]
            and G.GAME.dollars == initial_money - card.cost.buy and G.STATE == S.SHOP then
            done = true
          end
        elseif args.pack then
          local money_deducted = (G.GAME.dollars == initial_money - card.cost.buy)
          local pack_ready = (G.pack_cards and not G.pack_cards.REMOVED and G.pack_cards.cards[1]
            and G.STATE_COMPLETE and is_pack_state(G.STATE))
          if money_deducted and pack_ready then
            if pack_needs_hand() then
              local hand_limit = G.hand and G.hand.config and G.hand.config.card_limit or 8
              local deck_size = G.deck and G.deck.config and G.deck.config.card_count or 52
              local expected_hand_size = math.min(deck_size, hand_limit)
              local hand_ready = G.hand and not G.hand.REMOVED and G.hand.cards
                and #G.hand.cards >= expected_hand_size and G.hand.T and G.hand.T.x
              local cards_positioned = hand_ready and G.hand.cards[1] and G.hand.cards[1].T and G.hand.cards[1].T.x
              done = hand_ready and cards_positioned
            else
              done = true
            end
          end
        end
        if done then
          send_response(true)
          return true
        end
        return false
      end,
    }))
  end,
}

-- buy_and_use ---------------------------------------------------------------
def{
  name = 'buy_and_use',
  schema = {card = {type = 'integer'}},
  requires_state = {S.SHOP},
  execute = function(args, send_response)
    local gamestate = shop_view()
    if not args.card then return send_response(err('BAD_REQUEST', 'Invalid arguments. You must provide: card')) end
    local area = gamestate.shop
    local pos = args.card + 1
    if #area.cards == 0 then
      return send_response(err('BAD_REQUEST', 'No consumables in the shop. Use `reroll` to restock the shop.'))
    end
    if not area.cards[pos] then
      return send_response(err('BAD_REQUEST', 'Card index out of range. Index: '..args.card..', Available cards: '..area.count))
    end
    local card = area.cards[pos]
    local live_card = G.shop_jokers.cards[pos]
    local available_money = G.GAME.dollars - G.GAME.bankrupt_at
    if card.cost.buy > 0 and card.cost.buy > available_money then
      return send_response(err('BAD_REQUEST', 'Card is not affordable. Cost: '..card.cost.buy..', Available money: '..available_money))
    end
    local is_consumable = live_card.ability and live_card.ability.consumeable ~= nil
    if not is_consumable or not live_card:can_use_consumeable() then
      return send_response(err('NOT_ALLOWED', "Consumable '"..(live_card.ability.name or card.label or 'Unknown').."' cannot be buy-and-used at this time."))
    end
    local initial_shop_count = (G.shop_jokers and G.shop_jokers.config and G.shop_jokers.config.card_count or 0)
    local initial_money = gamestate.money
    G.FUNCS.buy_from_shop({config = {id = 'buy_and_use', ref_table = live_card}})
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        local shop_count = (G.shop_jokers and G.shop_jokers.config and G.shop_jokers.config.card_count or 0)
        -- Upstream also waits for dollars == initial - cost, which never holds when the
        -- consumable itself moves money (Hermit, Temperance): it hangs. Dropped; the
        -- protocol's settle step waits for the money events anyway.
        if shop_count == initial_shop_count - 1
          and G.STATE == S.SHOP and not G.CONTROLLER.locks.use then
          send_response(true)
          return true
        end
        return false
      end,
    }))
  end,
}

-- pack ----------------------------------------------------------------------
local function get_consumable_target_requirements(card_key)
  if card_key == 'c_aura' then return {min = 1, max = 1} end
  if card_key == 'c_ankh' then return {requires_joker = true} end
  local center = G.P_CENTERS[card_key]
  if not center or not center.config then return nil end
  local config = center.config
  if config.max_highlighted then return {min = config.min_highlighted or 1, max = config.max_highlighted} end
  return nil
end
A.get_consumable_target_requirements = get_consumable_target_requirements

def{
  name = 'pack',
  schema = {card = {type = 'integer'}, targets = {type = 'array', items = 'integer'}, skip = {type = 'boolean'}},
  requires_state = with_packs{'PACK'},
  execute = function(args, send_response)
    local set = 0
    if args.card then set = set + 1 end
    if args.skip then set = set + 1 end
    if set == 0 then return send_response(err('BAD_REQUEST', 'Invalid arguments. You must provide one of: card, skip')) end
    if set > 1 then return send_response(err('BAD_REQUEST', 'Invalid arguments. Cannot provide both card and skip')) end
    if not G.pack_cards or G.pack_cards.REMOVED then
      return send_response(err('INVALID_STATE', 'No pack is currently open. Use `buy` with `pack` parameter to buy and open a pack.'))
    end

    local function select_card()
      local pos = args.card + 1
      if not G.pack_cards.cards[pos] then
        local pack_count = G.pack_cards.config and G.pack_cards.config.card_count or 0
        send_response(err('BAD_REQUEST', 'Card index out of range. Index: '..args.card..', Available cards: '..pack_count))
        return true
      end
      local card = G.pack_cards.cards[pos]
      local card_key = card.config and card.config.center and card.config.center.key
      if card.ability and card.ability.set == 'Joker' then
        local joker_count = G.jokers and G.jokers.config and G.jokers.config.card_count or 0
        local joker_limit = G.jokers and G.jokers.config and G.jokers.config.card_limit or 0
        local card_limit = card.ability.card_limit or 0
        local extra_slots = card.ability.extra_slots_used or 0
        if joker_count >= joker_limit + card_limit - extra_slots then
          send_response(err('NOT_ALLOWED', 'Cannot select joker, joker slots are full. Current: '..joker_count
            ..', Limit: '..joker_limit..'. Sell a joker using `sell` to free a slot.'))
          return true
        end
      end
      if card_key then
        local req = get_consumable_target_requirements(card_key)
        if req then
          if req.requires_joker then
            local joker_count = G.jokers and G.jokers.config and G.jokers.config.card_count or 0
            if joker_count == 0 then
              send_response(err('NOT_ALLOWED', string.format("Card '%s' requires at least 1 joker. Current: %d. Ensure you have enough jokers before selecting this card.", card_key, joker_count)))
              return true
            end
          end
          local target_count = args.targets and #args.targets or 0
          if req.min and req.max and (target_count < req.min or target_count > req.max) then
            local msg
            if req.min == req.max then
              msg = string.format("Card '%s' requires exactly %d target card(s). Provided: %d. Ensure you have the required targets before selecting.", card_key, req.min, target_count)
            else
              msg = string.format("Card '%s' requires %d-%d target card(s). Provided: %d. Ensure you have the required targets before selecting.", card_key, req.min, req.max, target_count)
            end
            send_response(err('BAD_REQUEST', msg))
            return true
          end
          if args.targets and #args.targets > 0 then
            for i = #G.hand.highlighted, 1, -1 do G.hand:remove_from_highlighted(G.hand.highlighted[i], true) end
            for _, target_idx in ipairs(args.targets) do
              local hand_pos = target_idx + 1
              if not G.hand.cards[hand_pos] then
                send_response(err('BAD_REQUEST', 'Target card index out of range. Index: '..target_idx..', Hand size: '..#G.hand.cards))
                return true
              end
              G.hand:add_to_highlighted(G.hand.cards[hand_pos], true)
            end
          end
        end
      end

      -- Not upstream: the game's pack button for a consumable is live only while
      -- can_use_consumeable() holds (G.FUNCS.can_use_consumeable); without this check a
      -- Wheel of Fortune/Hex/Ectoplasm with no eligible Joker crashes the game.
      if card.ability and card.ability.consumeable and not card:can_use_consumeable() then
        send_response(err('NOT_ALLOWED', "Card '"..tostring(card_key).."' cannot be used at this time"))
        return true
      end
      -- Not upstream either: G.FUNCS.use_card silently refuses when check_use() is true
      -- (Ankh with full Joker slots), so upstream waits forever. Same check as `use`.
      if card:check_use() then
        send_response(err('NOT_ALLOWED', "Cannot use card '"..tostring(card_key).."': insufficient space. Use `sell` to free up space."))
        return true
      end

      local pack_choices_before = G.GAME.pack_choices or 0
      G.FUNCS.use_card({config = {ref_table = card}})
      G.E_MANAGER:add_event(Event({
        trigger = 'condition',
        blocking = false,
        func = function()
          if pack_choices_before == 2 and G.GAME.pack_choices and G.GAME.pack_choices == 1 then
            if G.pack_cards and not G.pack_cards.REMOVED and G.STATE_COMPLETE and is_pack_state(G.STATE) then
              send_response(true)
              return true
            end
          else
            local pack_closed = not G.pack_cards or G.pack_cards.REMOVED
            local back_to_shop = G.STATE == S.SHOP or G.STATE == S.BLIND_SELECT
            if pack_closed and back_to_shop then
              send_response(true)
              return true
            end
          end
          return false
        end,
      }))
      return true
    end

    if args.skip then
      G.FUNCS.skip_booster({})
      G.E_MANAGER:add_event(Event({
        trigger = 'condition',
        blocking = false,
        func = function()
          local pack_closed = not G.pack_cards or G.pack_cards.REMOVED
          local back_to_shop = G.STATE == S.SHOP or G.STATE == S.BLIND_SELECT
          if pack_closed and back_to_shop then
            send_response(true)
            return true
          end
          return false
        end,
      }))
      return
    end

    if pack_needs_hand() then
      local selection_executed = false
      G.E_MANAGER:add_event(Event({
        trigger = 'condition',
        blocking = false,
        func = function()
          if not G.STATE_COMPLETE then return false end
          local hand_limit = G.hand.config and G.hand.config.card_limit or 8
          local deck_size = G.deck and G.deck.config and G.deck.config.card_count or 52
          local expected_hand_size = math.min(deck_size, hand_limit)
          local min_required = 1
          if args.targets and #args.targets > 0 then
            for _, target_idx in ipairs(args.targets) do
              if target_idx + 1 > min_required then min_required = target_idx + 1 end
            end
          end
          local hand_ready = G.hand and not G.hand.REMOVED and G.hand.cards
            and (#G.hand.cards >= expected_hand_size or #G.hand.cards >= min_required)
            and G.hand.T and G.hand.T.x
          local cards_positioned = hand_ready and G.hand.cards[1] and G.hand.cards[1].T and G.hand.cards[1].T.x
          if not hand_ready or not cards_positioned then return false end
          if args.targets then
            for _, target_idx in ipairs(args.targets) do
              if not G.hand.cards[target_idx + 1] then
                send_response(err('BAD_REQUEST', 'Target card index out of range. Index: '..target_idx..', Hand size: '..#G.hand.cards))
                return
              end
            end
          end
          local all_targets_exist = true
          if args.targets and #args.targets > 0 then
            for _, target_idx in ipairs(args.targets) do
              if not G.hand.cards[target_idx + 1] then all_targets_exist = false; break end
            end
          end
          if all_targets_exist and not selection_executed then
            selection_executed = true
            return select_card()
          end
          return false
        end,
      }))
      return
    else
      select_card()
    end
  end,
}

-- rearrange -----------------------------------------------------------------
local REARRANGE_STATES = with_packs{S.SELECTING_HAND, S.SHOP, 'PACK', S.ROUND_EVAL, S.BLIND_SELECT}
local function in_states(list) for _, s in ipairs(list) do if G.STATE == s then return true end end return false end

def{
  name = 'rearrange',
  schema = {hand = {type = 'array', items = 'integer'}, jokers = {type = 'array', items = 'integer'}, consumables = {type = 'array', items = 'integer'}},
  requires_state = REARRANGE_STATES,
  execute = function(args, send_response)
    local param_count = (args.hand and 1 or 0) + (args.jokers and 1 or 0) + (args.consumables and 1 or 0)
    if param_count == 0 then return send_response(err('BAD_REQUEST', 'Must provide exactly one of: hand, jokers, or consumables')) end
    if param_count > 1 then return send_response(err('BAD_REQUEST', 'Can only rearrange one type at a time')) end
    local rearrange_type, source_array, indices, type_name
    if args.hand then
      if G.STATE ~= S.SELECTING_HAND and not is_pack_state(G.STATE) then
        return send_response(err('INVALID_STATE', 'Can only rearrange hand during hand selection'))
      end
      if not G.hand or not G.hand.cards then return send_response(err('NOT_ALLOWED', 'No hand available to rearrange')) end
      if is_pack_state(G.STATE) and #G.hand.cards == 0 then
        return send_response(err('NOT_ALLOWED', 'No cards to rearrange. You can only rearrange hand in Arcana and Spectral packs.'))
      end
      rearrange_type, source_array, indices, type_name = 'hand', G.hand.cards, args.hand, 'hand'
    elseif args.jokers then
      if not G.jokers or not G.jokers.cards then return send_response(err('NOT_ALLOWED', 'No jokers available to rearrange')) end
      rearrange_type, source_array, indices, type_name = 'jokers', G.jokers.cards, args.jokers, 'jokers'
    else
      if not G.consumeables or not G.consumeables.cards then return send_response(err('NOT_ALLOWED', 'No consumables available to rearrange')) end
      rearrange_type, source_array, indices, type_name = 'consumables', G.consumeables.cards, args.consumables, 'consumables'
    end
    assert(type(indices) == 'table', 'indices must be a table')
    if #indices ~= #source_array then
      return send_response(err('BAD_REQUEST', 'Must provide exactly '..#source_array..' indices for '..type_name))
    end
    local seen = {}
    for _, idx in ipairs(indices) do
      if idx < 0 or idx >= #source_array then return send_response(err('BAD_REQUEST', 'Index out of range for '..type_name..': '..idx)) end
      if seen[idx] then return send_response(err('BAD_REQUEST', 'Duplicate index in '..type_name..': '..idx)) end
      seen[idx] = true
    end
    local new_array = {}
    for _, old_index in ipairs(indices) do table.insert(new_array, source_array[old_index + 1]) end
    if rearrange_type == 'hand' then G.hand.cards = new_array
    elseif rearrange_type == 'jokers' then G.jokers.cards = new_array
    else G.consumeables.cards = new_array end
    -- Not upstream: upstream also writes `order` into card.config.card / config.center,
    -- which are shared prototypes (G.P_CARDS, G.P_CENTERS). That leaks into every later
    -- card (set_ability copies center.order) and into later runs. A drag in the game
    -- only moves cards; the areas re-sort by position. So only the list is reordered.
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        local done
        if args.hand then done = (G.STATE == S.SELECTING_HAND or is_pack_state(G.STATE)) and G.hand ~= nil
        elseif args.jokers then done = in_states(REARRANGE_STATES) and G.jokers ~= nil
        else done = in_states(REARRANGE_STATES) and G.consumeables ~= nil end
        if done then send_response(true) end
        return done
      end,
    }))
  end,
}

-- sort ----------------------------------------------------------------------
def{
  name = 'sort',
  schema = {by = {type = 'string', required = true}},
  requires_state = {S.SELECTING_HAND},
  execute = function(args, send_response)
    if args.by == nil then return send_response(err('BAD_REQUEST', "Missing required field 'by'")) end
    if args.by ~= 'rank' and args.by ~= 'suit' then
      return send_response(err('BAD_REQUEST', 'Sort \'by\' must be "rank" or "suit", got "'..tostring(args.by)..'"'))
    end
    if args.by == 'rank' then G.FUNCS.sort_hand_value({}) else G.FUNCS.sort_hand_suit({}) end
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        local done = G.STATE == S.SELECTING_HAND and G.hand ~= nil
        if done then send_response(true) end
        return done
      end,
    }))
  end,
}

-- sell ----------------------------------------------------------------------
local SELL_STATES = with_packs{S.SELECTING_HAND, S.SHOP, 'PACK', S.ROUND_EVAL, S.BLIND_SELECT}
def{
  name = 'sell',
  schema = {joker = {type = 'integer'}, consumable = {type = 'integer'}},
  requires_state = SELL_STATES,
  execute = function(args, send_response)
    local param_count = (args.joker and 1 or 0) + (args.consumable and 1 or 0)
    if param_count == 0 then return send_response(err('BAD_REQUEST', 'Must provide exactly one of: joker or consumable')) end
    if param_count > 1 then return send_response(err('BAD_REQUEST', 'Can only sell one item at a time')) end
    local source_array, pos, sell_type
    if args.joker then
      if not G.jokers or not G.jokers.config or G.jokers.config.card_count == 0 then
        return send_response(err('NOT_ALLOWED', 'No jokers available to sell'))
      end
      source_array, pos, sell_type = G.jokers.cards, args.joker + 1, 'joker'
    else
      if not G.consumeables or not G.consumeables.config or G.consumeables.config.card_count == 0 then
        return send_response(err('NOT_ALLOWED', 'No consumables available to sell'))
      end
      source_array, pos, sell_type = G.consumeables.cards, args.consumable + 1, 'consumable'
    end
    if not source_array[pos] then
      return send_response(err('BAD_REQUEST', 'Index out of range for '..sell_type..': '..(pos - 1)))
    end
    local card = source_array[pos]
    local expected_money = G.GAME.dollars + card.sell_cost
    G.FUNCS.sell_card({config = {ref_table = card}})
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        if card.removed == true and G.GAME.dollars == expected_money and G.STATE_COMPLETE == true
          and in_states(SELL_STATES) then
          send_response(true)
          return true
        end
        return false
      end,
    }))
  end,
}

-- use -----------------------------------------------------------------------
local USE_STATES = with_packs{S.SELECTING_HAND, S.SHOP, 'PACK', S.ROUND_EVAL, S.BLIND_SELECT}
def{
  name = 'use',
  schema = {consumable = {type = 'integer', required = true}, cards = {type = 'array', items = 'integer'}},
  requires_state = USE_STATES,
  execute = function(args, send_response)
    if args.consumable == nil then return send_response(err('BAD_REQUEST', "Missing required field 'consumable'")) end
    if args.consumable < 0 or args.consumable >= #G.consumeables.cards then
      return send_response(err('BAD_REQUEST', 'Consumable index out of range: '..args.consumable))
    end
    local consumable_card = G.consumeables.cards[args.consumable + 1]
    -- Not upstream: Aura has no max_highlighted but needs exactly one target (the game's
    -- can_use_consumeable); upstream never highlights for it, so it could not be used.
    local aura = consumable_card.config.center.key == 'c_aura'
    local requires_cards = consumable_card.ability.consumeable.max_highlighted ~= nil or aura
    if requires_cards and G.STATE ~= S.SELECTING_HAND and not is_pack_state(G.STATE) then
      return send_response(err('INVALID_STATE', "Consumable '"..consumable_card.ability.name
        .."' requires card selection and can only be used in SELECTING_HAND or SMODS_BOOSTER_OPENED state."))
    end
    if requires_cards then
      if not args.cards or #args.cards == 0 then
        return send_response(err('BAD_REQUEST', "Consumable '"..consumable_card.ability.name
          .."' requires card selection. Provide target cards via the `cards` parameter."))
      end
      for _, card_idx in ipairs(args.cards) do
        if card_idx < 0 or card_idx >= #G.hand.cards then
          return send_response(err('BAD_REQUEST', 'Card index out of range: '..card_idx))
        end
      end
      local min_cards = consumable_card.ability.consumeable.min_highlighted or 1
      local max_cards = aura and 1 or consumable_card.ability.consumeable.max_highlighted
      local card_count = #args.cards
      if min_cards == max_cards and card_count ~= min_cards then
        return send_response(err('BAD_REQUEST', string.format("Consumable '%s' requires exactly %d card%s (provided: %d). Provide the correct number of cards via the `cards` parameter.",
          consumable_card.ability.name, min_cards, min_cards == 1 and '' or 's', card_count)))
      end
      if card_count < min_cards then
        return send_response(err('BAD_REQUEST', string.format("Consumable '%s' requires at least %d card%s (provided: %d). Provide more cards via the `cards` parameter.",
          consumable_card.ability.name, min_cards, min_cards == 1 and '' or 's', card_count)))
      end
      if card_count > max_cards then
        return send_response(err('BAD_REQUEST', string.format("Consumable '%s' requires at most %d card%s (provided: %d). Provide fewer cards via the `cards` parameter.",
          consumable_card.ability.name, max_cards, max_cards == 1 and '' or 's', card_count)))
      end
      for i = #G.hand.highlighted, 1, -1 do G.hand:remove_from_highlighted(G.hand.highlighted[i], true) end
      for _, card_idx in ipairs(args.cards) do G.hand:add_to_highlighted(G.hand.cards[card_idx + 1], true) end
    end
    if not consumable_card:can_use_consumeable() then
      return send_response(err('NOT_ALLOWED', "Consumable '"..consumable_card.ability.name.."' cannot be used at this time"))
    end
    if consumable_card:check_use() then
      return send_response(err('NOT_ALLOWED', "Cannot use consumable '"..consumable_card.ability.name
        .."': insufficient space. Use `sell` or `use` to free up space."))
    end
    G.FUNCS.use_card({config = {ref_table = consumable_card}}, true, true)
    G.E_MANAGER:add_event(Event({
      trigger = 'condition',
      blocking = false,
      func = function()
        local state_restored = in_states(USE_STATES)
        local controller_unlocked = not G.CONTROLLER.locks.use
        local no_stop_use = not (G.GAME.STOP_USE and G.GAME.STOP_USE > 0)
        if state_restored and controller_unlocked and no_stop_use then
          send_response(true)
          return true
        end
        return false
      end,
    }))
  end,
}

A.PACK_STATES = PACK_STATES
A.pack_needs_hand = pack_needs_hand
A.with_packs = with_packs
A.err = err
return A

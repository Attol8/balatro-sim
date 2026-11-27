-- Small JSON codec for the step API.
-- Encoding: whole doubles print as integers, others with %.17g (exact round trip);
-- inf as 1e999 / -1e999, NaN as NaN. An empty table encodes as [] (as BalatroBot's
-- json does); a table with keys 1..n and nothing else is an array; any other table is
-- an object with keys sorted, so equal states encode to equal bytes.

local json = {}
local fmt, concat, byte, char = string.format, table.concat, string.byte, string.char

local escapes = {['"'] = '\\"', ['\\'] = '\\\\', ['\b'] = '\\b', ['\f'] = '\\f',
  ['\n'] = '\\n', ['\r'] = '\\r', ['\t'] = '\\t'}
local function enc_str(s)
  return '"'..s:gsub('[%c"\\]', function(c) return escapes[c] or fmt('\\u%04x', byte(c)) end)..'"'
end

local function enc_num(x)
  if x ~= x then return 'NaN' end
  if x == math.huge then return '1e999' end
  if x == -math.huge then return '-1e999' end
  if x == math.floor(x) and x > -2^53 and x < 2^53 then return fmt('%d', x) end
  return fmt('%.17g', x)
end

json.null = setmetatable({}, {__tostring = function() return 'null' end})

local function is_array(t)
  local n = #t
  if n == 0 then return next(t) == nil end
  local count = 0
  for k in pairs(t) do
    if type(k) ~= 'number' or k < 1 or k > n or k ~= math.floor(k) then return false end
    count = count + 1
  end
  return count == n
end

local function encode(v, out, seen)
  local t = type(v)
  if t == 'nil' or v == json.null then out[#out+1] = 'null'
  elseif t == 'boolean' then out[#out+1] = v and 'true' or 'false'
  elseif t == 'number' then out[#out+1] = enc_num(v)
  elseif t == 'string' then out[#out+1] = enc_str(v)
  elseif t == 'table' then
    if seen[v] then error('json: cycle') end
    seen[v] = true
    if is_array(v) then
      out[#out+1] = '['
      for i = 1, #v do
        if i > 1 then out[#out+1] = ',' end
        encode(v[i], out, seen)
      end
      out[#out+1] = ']'
    else
      local keys = {}
      for k in pairs(v) do keys[#keys+1] = k end
      table.sort(keys, function(a, b)
        local ta, tb = type(a), type(b)
        if ta ~= tb then return ta < tb end
        return a < b
      end)
      out[#out+1] = '{'
      for i, k in ipairs(keys) do
        if i > 1 then out[#out+1] = ',' end
        out[#out+1] = enc_str(tostring(k))
        out[#out+1] = ':'
        encode(v[k], out, seen)
      end
      out[#out+1] = '}'
    end
    seen[v] = nil
  else
    error('json: cannot encode '..t)
  end
end

function json.encode(v)
  local out = {}
  encode(v, out, {})
  return concat(out)
end

-- Decoder ---------------------------------------------------------------
local function skip_ws(s, i)
  local _, e = s:find('^[ \t\r\n]*', i)
  return e + 1
end

local decode_value
local function decode_string(s, i)
  local out, j = {}, i + 1
  while true do
    local c = s:sub(j, j)
    if c == '' then error('json: unterminated string') end
    if c == '"' then return concat(out), j + 1 end
    if c == '\\' then
      local e = s:sub(j + 1, j + 1)
      local map = {b = '\b', f = '\f', n = '\n', r = '\r', t = '\t', ['"'] = '"', ['\\'] = '\\', ['/'] = '/'}
      if map[e] then out[#out+1] = map[e]; j = j + 2
      elseif e == 'u' then
        local cp = tonumber(s:sub(j + 2, j + 5), 16)
        if cp < 0x80 then out[#out+1] = char(cp)
        elseif cp < 0x800 then out[#out+1] = char(0xC0 + math.floor(cp / 64), 0x80 + cp % 64)
        else out[#out+1] = char(0xE0 + math.floor(cp / 4096), 0x80 + math.floor(cp / 64) % 64, 0x80 + cp % 64) end
        j = j + 6
      else error('json: bad escape') end
    else
      out[#out+1] = c; j = j + 1
    end
  end
end

function decode_value(s, i)
  i = skip_ws(s, i)
  local c = s:sub(i, i)
  if c == '{' then
    local t = {}
    i = skip_ws(s, i + 1)
    if s:sub(i, i) == '}' then return t, i + 1 end
    while true do
      local k
      k, i = decode_string(s, skip_ws(s, i))
      i = skip_ws(s, i)
      assert(s:sub(i, i) == ':', 'json: expected :')
      t[k], i = decode_value(s, i + 1)
      i = skip_ws(s, i)
      local d = s:sub(i, i)
      if d == '}' then return t, i + 1 end
      assert(d == ',', 'json: expected , or }')
      i = i + 1
    end
  elseif c == '[' then
    local t, n = {}, 0
    i = skip_ws(s, i + 1)
    if s:sub(i, i) == ']' then return t, i + 1 end
    while true do
      n = n + 1
      t[n], i = decode_value(s, i)
      i = skip_ws(s, i)
      local d = s:sub(i, i)
      if d == ']' then return t, i + 1 end
      assert(d == ',', 'json: expected , or ]')
      i = i + 1
    end
  elseif c == '"' then return decode_string(s, i)
  elseif s:sub(i, i + 3) == 'true' then return true, i + 4
  elseif s:sub(i, i + 4) == 'false' then return false, i + 5
  elseif s:sub(i, i + 3) == 'null' then return nil, i + 4
  else
    local num = s:match('^-?%d+%.?%d*[eE]?[-+]?%d*', i)
    if not num or num == '' then error('json: unexpected '..c..' at '..i) end
    return tonumber(num), i + #num
  end
end

function json.decode(s)
  local v, i = decode_value(s, 1)
  i = skip_ws(s, i)
  if i <= #s then error('json: trailing data') end
  return v
end

return json

local qLocalization = (function()
	local lib = {}

	local a = function(...)
		return ...
	end

	local state = {
		lang = Menu.Find("SettingsHidden", "", "", "", "Main", "Language"),
		instances = {},
	}

	local setters = {
		ToolTip = "tooltip",
	}

	local helpers
	do
		helpers = {
			resolve = a(function(root, path)
				if type(path) ~= "string" or path == "" or path:sub(1, 1) == "." or path:sub(-1) == "." or path:find("..", 1, true) then
					return nil
				end

				for key in path:gmatch("[^.]+") do
					if type(root) ~= "table" then
						return nil
					end

					root = root[key]
				end

				if type(root) == "string" then return root end
				return nil
			end),

			is_object = a(function(value)
				return type(value) == "table" or type(value) == "userdata"
			end),

			has_method = a(function(object, name)
				return helpers.is_object(object) and type(object[name]) == "function"
			end),

			is_menu_object = a(function(value)
				return helpers.has_method(value, "Name") and helpers.has_method(value, "Type")
			end),

			is_list = a(function(value)
				if type(value) ~= "table" or #value == 0 then
					return false
				end

				for i = 1, #value do
					if type(value[i]) ~= "string" then
						return false
					end
				end

				return true
			end),

			is_indexed_list = a(function(object)
				return helpers.has_method(object, "List") and not helpers.has_method(object, "ListEnabled")
			end),
		}
	end

	function lib.new(translations)
		local languages = {}

		for i, name in ipairs(state.lang and state.lang:List() or {}) do
			local code = name:match("%a+")
			if code then languages[i - 1] = code end
		end

		local localization = {
			translations = translations,
			languages = languages,
			objects = {},
			targets = setmetatable({}, { __mode = "k" }),
		}

		local methods
		do
			methods = {
				get_language = a(function(language_index)
					if language_index == nil and state.lang then
						language_index = state.lang:Get()
					end

					local code = localization.languages[language_index]
					if not code then return "en" end
					if localization.translations[code] then return code end
					code = code:lower()
					if localization.translations[code] then return code end
					code = code:sub(1, 2)
					return localization.translations[code] and code or "en"
				end),

				localize = a(function(path, language_index)
					if type(path) ~= "string" then
						return path
					end

					local language = methods.get_language(language_index)

					return helpers.resolve(localization.translations[language], path)
						or helpers.resolve(localization.translations.en, path)
						or path
				end),

				has = a(function(path)
					if type(path) ~= "string" or path == "" then return false end
					for _, dictionary in pairs(localization.translations) do
						if helpers.resolve(dictionary, path) ~= nil then return true end
					end
					return false
				end),

				localize_items = a(function(items, language_index)
					local result, localized = {}, false

					for i = 1, #items do
						local value = items[i]

						if methods.has(value) then
							result[i] = methods.localize(value, language_index)
							localized = true
						else
							result[i] = value
						end
					end

					return result, localized
				end),

				apply = a(function(object, kind, path, language_index)
					if kind == "label" then
						if methods.has(path) then
							object:ForceLocalization(methods.localize(path, language_index))
						end
					elseif kind == "tooltip" then
						object:ToolTip(methods.localize(path, language_index))
					elseif kind == "items" then
						local value = object:Get()

						object:Update((methods.localize_items(path, language_index)))
						object:Set(value)
					end
				end),

				track = a(function(object, kind, path, apply_now)
					local record = localization.objects[object]

					if path == nil then
						if record then
							record[kind] = nil
							if next(record) == nil then localization.objects[object] = nil end
						end
						return
					end

					if record == nil then
						record = {}
						localization.objects[object] = record
					end

					record[kind] = path

					if apply_now then
						methods.apply(object, kind, path)
					end
				end),

				register = a(function(object, path)
					object = localization.targets[object] or object
					if type(path) ~= "string" or path == "" or not helpers.has_method(object, "ForceLocalization") then
						return
					end

					methods.track(object, "label", path, true)
				end),

				update = a(function(language_index)
					for object, record in pairs(localization.objects) do
						for kind, path in pairs(record) do
							methods.apply(object, kind, path, language_index)
						end
					end
				end),

				wrap = a(function(target, bind_self)
					if not helpers.is_object(target) then
						return target
					end
					target = localization.targets[target] or target

					local proxy

					proxy = setmetatable({}, {
						__index = function(_, key)
							local member = target[key]

							if type(member) ~= "function" then
								return member
							end

							return function(...)
								local args = table.pack(...)

								if bind_self and args[1] == proxy then
									table.move(args, 2, args.n, 1)
									args[args.n] = nil
									args.n = args.n - 1
								end

								if key == "Switch" and args.n < 2 then
									args[2] = false
									args.n = 2
								end

								local name_path, item_paths, setter_path
								local update_items = key == "Update" and helpers.is_indexed_list(target)

								if setters[key] then
									if methods.has(args[1]) then
										setter_path = args[1]
										args[1] = methods.localize(args[1])
									end
								else
									local name_index = bind_self and 1 or args.n

									if methods.has(args[name_index]) then
										name_path = args[name_index]
									end

									local items_index

									if key == "Combo" then
										items_index = 2
									elseif update_items then
										items_index = 1
									end

									if items_index ~= nil and helpers.is_list(args[items_index]) then
										local items, localized = methods.localize_items(args[items_index])

										if localized then
											item_paths = table.move(args[items_index], 1, #items, 1, {})
											args[items_index] = items
										end
									end
								end

								local results

								if bind_self then
									results = table.pack(member(target, table.unpack(args, 1, args.n)))
								else
									results = table.pack(member(table.unpack(args, 1, args.n)))
								end

								if setters[key] and args.n > 0 then
									methods.track(target, setters[key], setter_path, false)
								elseif update_items and args.n > 0 then
									methods.track(target, "items", item_paths, false)
									item_paths = nil
								end

								for i = 1, results.n do
									local result = results[i]

									if helpers.is_menu_object(result) then
										if name_path then
											methods.register(result, name_path)
										end

										if item_paths then
											methods.track(result, "items", item_paths, false)
											item_paths = nil
										end

										results[i] = methods.wrap(result, true)
									end
								end

								if item_paths then
									methods.track(target, "items", item_paths, false)
								end

								return table.unpack(results, 1, results.n)
							end
						end,

						__newindex = function(_, key, value)
							target[key] = value
						end,
					})

					localization.targets[proxy] = target
					return proxy
				end),
			}
		end

		state.instances[methods] = true

		return {
			GetLanguage = methods.get_language,

			Get = methods.localize,
			Localize = methods.localize,

			Update = methods.update,
			Register = methods.register,

			Wrap = methods.wrap,

			WrapLibrary = function(library)
				return methods.wrap(library, false)
			end,
		}
	end

	if state.lang then
		state.lang:SetCallback(function(this)
			local language_index = this:Get()

			for methods in pairs(state.instances) do
				methods.update(language_index)
			end
		end, true)
	end

	return lib
end)()

local localization = qLocalization.new({
	en = {
		of_group_main = "Main",
		of_enable = "Enable",
		of_mode = "Mode",
		of_mode_shadow = "Shadow",
		of_mode_record = "Record",
		of_mode_control = "Control",
		of_gear_extra = "Extra",
		of_debug = "Debug log",
		of_key = "Toggle key",
		of_bind_name = "OpenFive Bridge",
	},
	ru = {
		of_group_main = "Основное",
		of_enable = "Включить",
		of_mode = "Режим",
		of_mode_shadow = "Тень",
		of_mode_record = "Запись",
		of_mode_control = "Управление",
		of_gear_extra = "Дополнительно",
		of_debug = "Отладка",
		of_key = "Клавиша",
		of_bind_name = "OpenFive Bridge",
	},
})

local JSON = require("assets.JSON")
local UI = localization.WrapLibrary(Menu)
local L = localization.Get

local K = {
	STATE_FILE = "openfive_state.ipc",
	ACTION_FILE = "openfive_action.ipc",
	RECORD_FILE = "openfive_record.jsonl",
	STEP_INTERVAL = 0.133,
	NEAR_RADIUS = 1600,
	MODE_SHADOW = 0,
	MODE_RECORD = 1,
	MODE_CONTROL = 2,
	END_MARK = "|END\n",
}

local ui = {}
local state = {
	hero = nil,
	next_step = 0,
	seq = 0,
	last_exec_seq = 0,
	last_action = nil,
	ipc_dir = nil,
}

do
	local tab = UI.Create("Scripts", "Scripts", "OpenFive Bridge")
	tab:Icon("\u{f013}")

	local page = tab:Create("Settings")
	local g_main = page:Create("of_group_main", Enum.GroupSide.Left)

	ui.enable = g_main:Switch("of_enable", false, "\u{f011}")
	ui.mode = g_main:Combo("of_mode", { "of_mode_shadow", "of_mode_record", "of_mode_control" }, K.MODE_SHADOW)
	local g_gear = ui.enable:Gear("of_gear_extra")
	ui.debug = g_gear:Switch("of_debug", false, "\u{f188}")

	ui.key = g_main:Bind("of_key", Enum.ButtonCode.KEY_NONE, "\u{f11c}")
	ui.key:Properties(L("of_bind_name"))
end

local function refresh_disabled()
	local on = ui.enable:Get()
	ui.mode:Disabled(not on)
	ui.key:Disabled(not on)
	ui.debug:Disabled(not on)
end

ui.enable:SetCallback(refresh_disabled, true)

local function log(text)
	if ui.debug:Get() then
		Log.Write("[OpenFive Bridge] " .. text)
	end
end

local function clear_match()
	state.hero = nil
	state.next_step = 0
	state.seq = 0
	state.last_exec_seq = 0
	state.last_action = nil
end

local function ipc_path(filename)
	if not state.ipc_dir then
		local base = Engine.GetCheatDirectory()
		if not base or base == "" then return nil end
		local tail = string.sub(base, -1)
		if tail == "\\" or tail == "/" then
			state.ipc_dir = base
		else
			state.ipc_dir = base .. "\\"
		end
	end
	return state.ipc_dir .. filename
end

local function write_frame(filename, seq, payload_json)
	local path = ipc_path(filename)
	if not path then return false end
	local f = io.open(path, "w")
	if not f then
		log("cannot open " .. filename)
		return false
	end
	f:write(tostring(seq), "|", payload_json, K.END_MARK)
	f:close()
	return true
end

local function append_line(filename, payload_json)
	local path = ipc_path(filename)
	if not path then return false end
	local f = io.open(path, "a")
	if not f then
		log("cannot append " .. filename)
		return false
	end
	f:write(payload_json, "\n")
	f:close()
	return true
end

local function read_action_frame()
	local path = ipc_path(K.ACTION_FILE)
	if not path then return nil, nil end
	local f = io.open(path, "r")
	if not f then return nil, nil end
	local raw = f:read("*a")
	f:close()
	if not raw or string.sub(raw, -4) ~= "|END" and string.sub(raw, -5) ~= "|END\n" then
		return nil, nil
	end
	local sep = string.find(raw, "|", 1, true)
	if not sep then return nil, nil end
	local seq = tonumber(string.sub(raw, 1, sep - 1))
	if not seq then return nil, nil end
	local tail_len = string.sub(raw, -1) == "\n" and 5 or 4
	local body = string.sub(raw, sep + 1, #raw - tail_len)
	local decoded = JSON:decode(body)
	if type(decoded) ~= "table" then return nil, nil end
	return seq, decoded
end

local function vec_to_table(v)
	return { x = v.x, y = v.y, z = v.z }
end

local function encode_abilities(hero)
	local out = {}
	for slot = 0, 7 do
		local ab = NPC.GetAbilityByIndex(hero, slot)
		if ab then
			out[#out + 1] = {
				slot = slot,
				name = Ability.GetName(ab),
				level = Ability.GetLevel(ab),
				cd = Ability.GetCooldown(ab),
				mc = Ability.GetManaCost(ab),
				ready = Ability.IsReady(ab),
			}
		end
	end
	return out
end

local function encode_items(hero)
	local out = {}
	local slots = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16 }
	for _, slot in ipairs(slots) do
		local it = NPC.GetItemByIndex(hero, slot)
		if it then
			out[#out + 1] = {
				slot = slot,
				name = Ability.GetName(it),
				cd = Ability.GetCooldown(it),
				charges = Item.GetCurrentCharges(it),
				ready = Ability.IsReady(it),
			}
		end
	end
	return out
end

local function encode_unit(unit, team, include_kit)
	local pos = Entity.GetAbsOrigin(unit)
	local u = {
		id = Entity.GetIndex(unit),
		name = NPC.GetUnitName(unit),
		team = Entity.GetTeamNum(unit),
		is_ally = Entity.GetTeamNum(unit) == team,
		hp = Entity.GetHealth(unit),
		max_hp = Entity.GetMaxHealth(unit),
		mana = NPC.GetMana(unit),
		max_mana = NPC.GetMaxMana(unit),
		pos = vec_to_table(pos),
		alive = Entity.IsAlive(unit),
		stunned = NPC.IsStunned(unit),
		silenced = NPC.IsSilenced(unit),
		hexed = NPC.HasState(unit, Enum.ModifierState.MODIFIER_STATE_HEXED),
		rooted = NPC.HasState(unit, Enum.ModifierState.MODIFIER_STATE_ROOTED),
		disarmed = NPC.HasState(unit, Enum.ModifierState.MODIFIER_STATE_DISARMED),
		debuff_immune = NPC.HasState(unit, Enum.ModifierState.MODIFIER_STATE_DEBUFF_IMMUNE),
		invisible = NPC.HasState(unit, Enum.ModifierState.MODIFIER_STATE_INVISIBLE),
		invulnerable = NPC.HasState(unit, Enum.ModifierState.MODIFIER_STATE_INVULNERABLE),
	}
	if include_kit then
		u.abilities = encode_abilities(unit)
		u.items = encode_items(unit)
	end
	return u
end

local function build_snapshot(local_hero)
	local team = Entity.GetTeamNum(local_hero)
	local hero_pos = Entity.GetAbsOrigin(local_hero)
	local heroes = {}
	for _, h in ipairs(Heroes.GetAll()) do
		if h and not Entity.IsDormant(h) then
			heroes[#heroes + 1] = encode_unit(h, team, true)
		end
	end
	local nearby = {}
	for _, npc in ipairs(NPCs.InRadius(hero_pos, K.NEAR_RADIUS, team, Enum.TeamType.TEAM_BOTH, false, true)) do
		if npc and not Entity.IsDormant(npc) and Entity.IsAlive(npc) then
			nearby[#nearby + 1] = encode_unit(npc, team, false)
			if #nearby >= 48 then break end
		end
	end
	local p = Players.GetLocal()
	local gold = p and Player.GetTotalGold(p) or 0
	return {
		v = 2,
		tick = state.seq,
		game_time = GameRules.GetGameTime(),
		team = team,
		gold = gold,
		self = encode_unit(local_hero, team, true),
		heroes = heroes,
		nearby = nearby,
	}
end

local function find_entity_by_index(target_id)
	if not target_id then return nil end
	for _, h in ipairs(Heroes.GetAll()) do
		if h and Entity.GetIndex(h) == target_id then return h end
	end
	for _, npc in ipairs(NPCs.GetAll()) do
		if npc and Entity.GetIndex(npc) == target_id then return npc end
	end
	return nil
end

local function execute_action(local_hero, action_tbl)
	local p = Players.GetLocal()
	if not p or not action_tbl then return end
	local kind = action_tbl.action
	local issuer = Enum.PlayerOrderIssuer.DOTA_ORDER_ISSUER_PASSED_UNIT_ONLY
	if kind == "move_pos" and action_tbl.pos then
		local v = Vector(action_tbl.pos.x, action_tbl.pos.y, action_tbl.pos.z or 0)
		Player.PrepareUnitOrders(p, Enum.UnitOrder.DOTA_UNIT_ORDER_MOVE_TO_POSITION, nil, v, nil, issuer, local_hero)
	elseif kind == "attack_move" and action_tbl.pos then
		local v = Vector(action_tbl.pos.x, action_tbl.pos.y, action_tbl.pos.z or 0)
		Player.PrepareUnitOrders(p, Enum.UnitOrder.DOTA_UNIT_ORDER_ATTACK_MOVE, nil, v, nil, issuer, local_hero)
	elseif kind == "attack_unit" and action_tbl.target_id then
		local target = find_entity_by_index(action_tbl.target_id)
		if target then Player.AttackTarget(p, local_hero, target) end
	elseif kind == "cast_ability" and action_tbl.slot ~= nil then
		local ab = NPC.GetAbilityByIndex(local_hero, action_tbl.slot)
		if not ab or not Ability.IsReady(ab) then return end
		if action_tbl.target_id then
			local target = find_entity_by_index(action_tbl.target_id)
			if target then Ability.CastTarget(ab, target) end
		elseif action_tbl.pos then
			Ability.CastPosition(ab, Vector(action_tbl.pos.x, action_tbl.pos.y, action_tbl.pos.z or 0))
		else
			Ability.CastNoTarget(ab)
		end
	elseif kind == "use_item" and action_tbl.slot ~= nil then
		local it = NPC.GetItemByIndex(local_hero, action_tbl.slot)
		if not it or not Ability.IsReady(it) then return end
		if action_tbl.target_id then
			local target = find_entity_by_index(action_tbl.target_id)
			if target then Ability.CastTarget(it, target) end
		elseif action_tbl.pos then
			Ability.CastPosition(it, Vector(action_tbl.pos.x, action_tbl.pos.y, action_tbl.pos.z or 0))
		else
			Ability.CastNoTarget(it)
		end
	elseif kind == "buy_item" and action_tbl.item_id then
		Player.PrepareUnitOrders(p, Enum.UnitOrder.DOTA_UNIT_ORDER_PURCHASE_ITEM, nil, Vector(0, 0, 0), nil, issuer, local_hero)
	elseif kind == "level_ability" and action_tbl.slot ~= nil then
		local ab = NPC.GetAbilityByIndex(local_hero, action_tbl.slot)
		if ab then
			Player.PrepareUnitOrders(p, Enum.UnitOrder.DOTA_UNIT_ORDER_TRAIN_ABILITY, nil, Vector(0, 0, 0), ab, issuer, local_hero)
		end
	elseif kind == "hold" then
		Player.HoldPosition(p, local_hero)
	end
end

local script = {}

function script.OnUpdate()
	if ui.key:IsPressed() and not Input.IsInputCaptured() then
		ui.enable:Set(not ui.enable:Get())
		refresh_disabled()
	end
	if not ui.enable:Get() then return end

	local hero = Heroes.GetLocal()
	if not hero then
		if state.hero then clear_match() end
		return
	end
	if hero ~= state.hero then
		clear_match()
		state.hero = hero
	end
	if ui.mode:Get() == K.MODE_RECORD then return end

	local resp_seq, decoded = read_action_frame()
	if resp_seq and decoded and resp_seq > state.last_exec_seq and resp_seq >= state.seq - 1 then
		state.last_exec_seq = resp_seq
		state.last_action = decoded
		if ui.mode:Get() == K.MODE_CONTROL then
			execute_action(hero, decoded)
		end
	end

	local now = GameRules.GetGameTime()
	if now < state.next_step then return end
	state.next_step = now + K.STEP_INTERVAL
	state.seq = state.seq + 1
	write_frame(K.STATE_FILE, state.seq, JSON:encode(build_snapshot(hero)))
end

function script.OnPrepareUnitOrders(data)
	if not ui.enable:Get() then return true end
	if ui.mode:Get() ~= K.MODE_RECORD then return true end
	local hero = Heroes.GetLocal()
	if not hero then return true end
	local pos = data.position and vec_to_table(data.position) or nil
	local event = {
		game_time = GameRules.GetGameTime(),
		order = data.order,
		pos = pos,
		queue = data.queue,
		ability = data.ability and Ability.GetName(data.ability) or nil,
		target = data.target and Entity.GetClassName(data.target) or nil,
		snapshot = build_snapshot(hero),
	}
	append_line(K.RECORD_FILE, JSON:encode(event))
	return true
end

function script.OnGameEnd()
	clear_match()
end

return script

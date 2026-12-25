// OpenFive schema_v2 Replay Extractor (full OpenAI Five-grade state + exact orders)
//
// Captures everything needed for a universal hero-agnostic Dota 2 agent:
//   - Exactly 10 real heroes via CDOTA_PlayerResource.m_vecPlayerTeamData.*.m_hSelectedHero
//     (zero illusions / MK soldiers / clones!)
//   - Per-hero live state: HP/MP, level, ability points, attack range, pos, yaw,
//     m_nUnitState64 (stun/silence/hex/root/BKB/invis/smoke/invuln/...), networth, gold, buyback CD
//   - Per-hero abilities (m_vecAbilities): [slot, ent_idx, name, level, cd_rem, mana_cost, charges]
//   - Per-hero items (0..8 + 15 TP + 16 neutral): [slot, ent_idx, name, cd_rem, charges]
//   - Map entities: lane creeps, neutral jungle creeps, towers/barracks/fort, wards, runes
//   - Active projectiles (tracking + linear) & team pings inside each 4-tick window
//   - Exact CDotaUserMsgSpectatorPlayerUnitOrders with ability_id = ent_idx (resolves to exact ability/item slot!)
use prost::Message as _;
use serde_json::{json, Value};
use source2_demo::prelude::*;
use source2_demo::proto::{
    CDotaUserMsgLocationPing, CDotaUserMsgSpectatorPlayerUnitOrders, CDotaUserMsgTeProjectile,
};
use std::collections::BTreeMap;

pub const SAMPLE_TICKS: u32 = 4; // 30 TPS / 4 = 7.5 Hz
const CELL_SIZE: f32 = 128.0;
const NO_HANDLE: u32 = 16777215;

fn get_i64(e: &Entity, name: &str) -> Option<i64> {
    match e.get_property(name).ok()? {
        FieldValue::Signed8(x) => Some(*x as i64),
        FieldValue::Signed16(x) => Some(*x as i64),
        FieldValue::Signed32(x) => Some(*x as i64),
        FieldValue::Signed64(x) => Some(*x),
        FieldValue::Unsigned8(x) => Some(*x as i64),
        FieldValue::Unsigned16(x) => Some(*x as i64),
        FieldValue::Unsigned32(x) => Some(*x as i64),
        FieldValue::Unsigned64(x) => Some(*x as i64),
        FieldValue::Boolean(x) => Some(*x as i64),
        FieldValue::Float(x) => Some(*x as i64),
        _ => None,
    }
}

fn get_u64(e: &Entity, name: &str) -> u64 {
    match e.get_property(name) {
        Ok(FieldValue::Unsigned64(x)) => *x,
        Ok(FieldValue::Signed64(x)) => *x as u64,
        Ok(FieldValue::Unsigned32(x)) => *x as u64,
        Ok(FieldValue::Signed32(x)) => *x as u64,
        _ => 0,
    }
}

fn get_f32(e: &Entity, name: &str) -> Option<f32> {
    match e.get_property(name).ok()? {
        FieldValue::Float(x) => Some(*x),
        _ => None,
    }
}

fn round1(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

fn world_pos(e: &Entity) -> Option<[f32; 2]> {
    let cx = get_i64(e, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellX")? as f32;
    let cy = get_i64(e, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellY")? as f32;
    let vx = get_f32(e, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecX")?;
    let vy = get_f32(e, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecY")?;
    Some([
        round1((cx - 128.0) * CELL_SIZE + vx),
        round1((cy - 128.0) * CELL_SIZE + vy),
    ])
}

fn yaw_deg(e: &Entity) -> f32 {
    match e.get_property("CBodyComponent.m_skeletonInstance.m_angRotation") {
        Ok(FieldValue::Vector3D(v)) => round1(v[1]),
        _ => 0.0,
    }
}

fn entity_name(ctx: &Context, e: &Entity) -> Option<String> {
    let idx = get_i64(e, "m_pEntity.m_nameStringTableIndex")?;
    if idx < 0 {
        return None;
    }
    let st = ctx.string_tables().get_by_name("EntityNames").ok()?;
    let row = st.get_row_by_index(idx as usize).ok()?;
    Some(row.key().to_string())
}

fn deref<'a>(ctx: &'a Context, handle: u32) -> Option<&'a Entity> {
    if handle == 0 || handle == NO_HANDLE {
        return None;
    }
    let e = ctx.entities().get_by_handle(handle as usize).ok()?;
    let serial_bits = handle >> 14;
    if e.serial() & ((1 << 17) - 1) != serial_bits {
        return None;
    }
    Some(e)
}

#[derive(Default)]
pub struct ExtractorV2 {
    pending_orders: Vec<Value>,
    pending_pings: Vec<Value>,
    pending_proj: Vec<Value>,
    pub frames: Vec<String>,
    pub order_count: usize,
    pub game_winner: i64,
    pub game_time: f32,
    pub heroes_seen: BTreeMap<u32, String>,
    pub player_to_hero_eid: BTreeMap<u32, u32>,
}

impl Observer for ExtractorV2 {
    fn interests(&self) -> Interests {
        Interests::TICK_END
            | Interests::ENTITY_STATE
            | Interests::STRING_TABLE_STATE
            | Interests::DOTA_USER_MESSAGE
    }

    fn on_dota_user_message(
        &mut self,
        ctx: &Context,
        msg_type: EDotaUserMessages,
        msg: &[u8],
    ) -> ObserverResult {
        match msg_type {
            EDotaUserMessages::DotaUmSpectatorPlayerUnitOrders => {
                if let Ok(ord) = CDotaUserMsgSpectatorPlayerUnitOrders::decode(msg) {
                    let pos = ord.position.as_ref().map(|p| [round1(p.x()), round1(p.y())]);
                    self.order_count += 1;
                    self.pending_orders.push(json!({
                        "t": ctx.tick(),
                        "p": ord.entindex.unwrap_or(-1),
                        "o": ord.order_type.unwrap_or(-1),
                        "u": ord.units,
                        "tg": ord.target_index.unwrap_or(0),
                        "a": ord.ability_id.unwrap_or(-1),
                        "xy": pos,
                        "q": if ord.queue.unwrap_or(false) { 1 } else { 0 },
                    }));
                }
            }
            EDotaUserMessages::DotaUmLocationPing => {
                if let Ok(ping) = CDotaUserMsgLocationPing::decode(msg) {
                    if let Some(lp) = ping.location_ping {
                        self.pending_pings.push(json!([
                            ping.player_id.unwrap_or(-1),
                            lp.x.unwrap_or(0),
                            lp.y.unwrap_or(0),
                            lp.r#type.unwrap_or(0),
                        ]));
                    }
                }
            }
            EDotaUserMessages::DotaUmTeProjectile => {
                if let Ok(pr) = CDotaUserMsgTeProjectile::decode(msg) {
                    if self.pending_proj.len() < 16 {
                        self.pending_proj.push(json!([
                            pr.source.unwrap_or(0),
                            pr.target.unwrap_or(0),
                            pr.move_speed.unwrap_or(0),
                            if pr.is_attack.unwrap_or(false) { 1 } else { 0 },
                        ]));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn on_tick_end(&mut self, ctx: &Context) -> ObserverResult {
        let tick = ctx.tick();
        if tick == 0 || tick % SAMPLE_TICKS != 0 {
            return Ok(());
        }

        let mut game_state = 0i64;
        let mut game_abs_time = tick as f32 / 30.0;
        let mut glyph_rad = 0.0f32;
        let mut glyph_dire = 0.0f32;
        let mut pr_ent: Option<&Entity> = None;
        let mut rad_data: Option<&Entity> = None;
        let mut dire_data: Option<&Entity> = None;

        for e in ctx.entities().iter() {
            match e.class().name() {
                "CDOTAGamerulesProxy" => {
                    game_state = get_i64(e, "m_pGameRules.m_nGameState").unwrap_or(0);
                    game_abs_time = get_f32(e, "m_pGameRules.m_fGameTime")
                        .or_else(|| get_f32(e, "m_pGameRules.m_flGameTime"))
                        .unwrap_or(tick as f32 / 30.0);
                    let start = get_f32(e, "m_pGameRules.m_flGameStartTime").unwrap_or(0.0);
                    self.game_time = (game_abs_time - start).max(0.0);
                    let w = get_i64(e, "m_pGameRules.m_nGameWinner").unwrap_or(0);
                    if w != 0 {
                        self.game_winner = w;
                    }
                    glyph_rad = (get_f32(e, "m_pGameRules.m_fGoodGlyphCooldown").unwrap_or(0.0) - game_abs_time).max(0.0);
                    glyph_dire = (get_f32(e, "m_pGameRules.m_fBadGlyphCooldown").unwrap_or(0.0) - game_abs_time).max(0.0);
                }
                "CDOTA_PlayerResource" => pr_ent = Some(e),
                "CDOTA_DataRadiant" => rad_data = Some(e),
                "CDOTA_DataDire" => dire_data = Some(e),
                _ => {}
            }
        }

        if game_state < 4 && self.pending_orders.is_empty() {
            return Ok(());
        }

        // Only emit ticks with orders OR once per second (30 ticks)
        if self.pending_orders.is_empty() && (tick % 30 != 0) {
            return Ok(());
        }

        let mut heroes: Vec<Value> = Vec::with_capacity(10);
        if let Some(pr) = pr_ent {
            for pid in 0..10u32 {
                let h_key = format!("m_vecPlayerTeamData.{:04}.m_hSelectedHero", pid);
                let Some(handle) = get_i64(pr, &h_key) else { continue };
                let Some(hero) = deref(ctx, handle as u32) else { continue };
                let eid = hero.index();
                let team = get_i64(hero, "m_iTeamNum").unwrap_or(0);
                if team != 2 && team != 3 {
                    continue;
                }
                self.player_to_hero_eid.insert(pid, eid);
                let cls = hero.class().name();
                if !self.heroes_seen.contains_key(&eid) {
                    self.heroes_seen.insert(eid, cls.trim_start_matches("CDOTA_Unit_Hero_").to_string());
                }

                let hp = get_i64(hero, "m_iHealth").unwrap_or(0);
                let max_hp = get_i64(hero, "m_iMaxHealth").unwrap_or(1).max(1);
                let mana = get_f32(hero, "m_flMana").unwrap_or(0.0).round() as i64;
                let max_mana = get_f32(hero, "m_flMaxMana").unwrap_or(0.0).round() as i64;
                let lvl = get_i64(hero, "m_iCurrentLevel").unwrap_or(1);
                let ab_pts = get_i64(hero, "m_iAbilityPoints").unwrap_or(0);
                let atk_r = get_i64(hero, "m_iAttackRange").unwrap_or(150);
                let pos = world_pos(hero).unwrap_or([0.0, 0.0]);
                let yaw = yaw_deg(hero);
                let ustate = get_u64(hero, "m_nUnitState64");
                let respawn = get_f32(pr, &format!("m_vecPlayerTeamData.{:04}.m_flRespawnTime", pid)).unwrap_or(0.0);
                let bb_cd = (get_f32(pr, &format!("m_vecPlayerTeamData.{:04}.m_flBuybackCooldownTime", pid)).unwrap_or(0.0) - game_abs_time).max(0.0);

                let team_idx = if team == 2 { pid } else { pid.saturating_sub(5) };
                let data_ent = if team == 2 { rad_data } else { dire_data };
                let nw = data_ent
                    .and_then(|d| get_i64(d, &format!("m_vecDataTeam.{:04}.m_iNetWorth", team_idx)))
                    .unwrap_or(0);
                let gold = data_ent
                    .and_then(|d| {
                        let r = get_i64(d, &format!("m_vecDataTeam.{:04}.m_iReliableGold", team_idx)).unwrap_or(0);
                        let u = get_i64(d, &format!("m_vecDataTeam.{:04}.m_iUnreliableGold", team_idx)).unwrap_or(0);
                        Some(r + u)
                    })
                    .unwrap_or(0);

                // Active abilities (slots 0..8) with entity index & live cooldown/mana/charges
                let mut abilities: Vec<Value> = Vec::with_capacity(8);
                for slot in 0..8usize {
                    let key = format!("m_vecAbilities.{:04}", slot);
                    let Some(ah) = get_i64(hero, &key) else { continue };
                    let Some(ab) = deref(ctx, ah as u32) else { continue };
                    let Some(name) = entity_name(ctx, ab) else { continue };
                    if name == "generic_hidden" {
                        continue;
                    }
                    let alvl = get_i64(ab, "m_iLevel").unwrap_or(0);
                    let cd_ready = get_f32(ab, "m_fCooldown").unwrap_or(0.0);
                    let cd_rem = round1((cd_ready - game_abs_time).max(0.0));
                    let mc = get_i64(ab, "m_iManaCost").unwrap_or(0);
                    let ch = get_i64(ab, "m_iCurrentCharges").unwrap_or(0);
                    abilities.push(json!([slot, ab.index(), name, alvl, cd_rem, mc, ch]));
                }

                // Items (0..8 main+backpack, 15=TP, 16=neutral) with entity index & live CD/charges
                let mut items: Vec<Value> = Vec::with_capacity(11);
                for slot in [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16] {
                    let key = format!("m_Inventory.m_hItems.{:04}", slot);
                    let Some(ih) = get_i64(hero, &key) else { continue };
                    let Some(it) = deref(ctx, ih as u32) else { continue };
                    let Some(name) = entity_name(ctx, it) else { continue };
                    let cd_ready = get_f32(it, "m_fCooldown").unwrap_or(0.0);
                    let cd_rem = round1((cd_ready - game_abs_time).max(0.0));
                    let ch = get_i64(it, "m_iCurrentCharges").unwrap_or(0);
                    items.push(json!([slot, it.index(), name, cd_rem, ch]));
                }

                heroes.push(json!([
                    eid, pid, team, hp, max_hp, mana, max_mana, lvl, ab_pts, atk_r,
                    pos[0], pos[1], yaw, ustate, nw, gold, round1(respawn), round1(bb_cd),
                    abilities, items
                ]));
            }
        }

        // Map entities: lane creeps, neutral jungle creeps, towers/barracks/fort, wards, runes, roshan
        let mut units: Vec<Value> = Vec::with_capacity(80);
        let mut lane_c = 0usize;
        let mut neut_c = 0usize;
        let mut roshan_alive = 0u8;
        for e in ctx.entities().iter() {
            let cls = e.class().name();
            let kind = match cls {
                "CDOTA_BaseNPC_Creep_Lane" | "CDOTA_BaseNPC_Creep_Siege" => {
                    if lane_c >= 48 { continue; }
                    0
                }
                "CDOTA_BaseNPC_Creep_Neutral" => {
                    if neut_c >= 24 { continue; }
                    1
                }
                "CDOTA_BaseNPC_Tower" => 2,
                "CDOTA_BaseNPC_Barracks" => 3,
                "CDOTA_BaseNPC_Fort" => 4,
                "CDOTA_NPC_Observer_Ward" => 5,
                "CDOTA_NPC_Observer_Ward_TrueSight" => 6,
                "CDOTA_Item_Rune" => 7,
                "CDOTA_Unit_Roshan" => {
                    if get_i64(e, "m_iHealth").unwrap_or(0) > 0 {
                        roshan_alive = 1;
                    }
                    8
                }
                _ => continue,
            };
            let hp = get_i64(e, "m_iHealth").unwrap_or(0);
            if kind != 7 && hp <= 0 {
                continue;
            }
            if kind == 0 { lane_c += 1; }
            if kind == 1 { neut_c += 1; }
            let max_hp = get_i64(e, "m_iMaxHealth").unwrap_or(1).max(1);
            let team = get_i64(e, "m_iTeamNum").unwrap_or(0);
            let pos = world_pos(e).unwrap_or([0.0, 0.0]);
            units.push(json!([e.index(), team, kind, hp, max_hp, pos[0], pos[1]]));
        }

        let orders = std::mem::take(&mut self.pending_orders);
        let pings = std::mem::take(&mut self.pending_pings);
        let proj = std::mem::take(&mut self.pending_proj);
        let row = json!({
            "v": 2,
            "t": tick,
            "gt": round1(self.game_time),
            "g": [roshan_alive, round1(glyph_rad), round1(glyph_dire)],
            "h": heroes,
            "u": units,
            "ord": orders,
            "pg": pings,
            "pr": proj,
        });
        self.frames.push(serde_json::to_string(&row).unwrap());
        Ok(())
    }
}

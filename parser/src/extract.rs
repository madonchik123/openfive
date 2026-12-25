// Extracts compact 7.5 Hz (every 4 ticks) training episodes from a Dota 2 replay:
//   - Game state snapshot per visible hero (pos, hp, max_hp, mana, max_mana, level,
//     team, alive, attack_range, ability_points, items) + visible creeps/towers summary
//   - Exact ground-truth player unit orders (CDotaUserMsgSpectatorPlayerUnitOrders)
//     issued during each 4-tick window!
//   - Match outcome (winning team) for Offline RL / win-weighted Behavioral Cloning
//
// Output: compact NDJSON lines (header line + one line per sampled tick that has
// active game state or orders), meant to be gzipped/converted into Parquet/NPZ shards.
use prost::Message as _;
use serde_json::{json, Value};
use source2_demo::prelude::*;
use source2_demo::proto::CDotaUserMsgSpectatorPlayerUnitOrders;
use std::collections::BTreeMap;

pub const SAMPLE_TICKS: u32 = 4; // 30 TPS / 4 = 7.5 Hz (matches OpenAI Five)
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

fn get_f32(e: &Entity, name: &str) -> Option<f32> {
    match e.get_property(name).ok()? {
        FieldValue::Float(x) => Some(*x),
        _ => None,
    }
}

fn world_pos(e: &Entity) -> Option<[f32; 2]> {
    let cx = get_i64(e, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellX")? as f32;
    let cy = get_i64(e, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_cellY")? as f32;
    let vx = get_f32(e, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecX")?;
    let vy = get_f32(e, "CBodyComponent.m_skeletonInstance.m_vecOrigin.m_vecY")?;
    // Source 2 cell grid origin is offset by 128 cells (16384 units)
    let wx = (cx - 128.0) * CELL_SIZE + vx;
    let wy = (cy - 128.0) * CELL_SIZE + vy;
    Some([(wx * 10.0).round() / 10.0, (wy * 10.0).round() / 10.0])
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
pub struct Extractor {
    pending_orders: Vec<Value>,
    pub frames: Vec<String>,
    pub order_count: usize,
    pub game_winner: i64,
    pub game_time: f32,
    hero_ent_by_class: BTreeMap<u32, String>,
    pub heroes_seen: BTreeMap<u32, String>,
}

impl Observer for Extractor {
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
        if msg_type != EDotaUserMessages::DotaUmSpectatorPlayerUnitOrders {
            return Ok(());
        }
        if let Ok(ord) = CDotaUserMsgSpectatorPlayerUnitOrders::decode(msg) {
            let pos = ord.position.as_ref().map(|p| {
                [
                    (p.x() * 10.0).round() / 10.0,
                    (p.y() * 10.0).round() / 10.0,
                ]
            });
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
        Ok(())
    }

    fn on_tick_end(&mut self, ctx: &Context) -> ObserverResult {
        let tick = ctx.tick();
        if tick == 0 || tick % SAMPLE_TICKS != 0 {
            return Ok(());
        }

        // Track game time & winner from gamerules
        let mut game_state = 0i64;
        for e in ctx.entities().iter() {
            if e.class().name() == "CDOTAGamerulesProxy" {
                game_state = get_i64(e, "m_pGameRules.m_nGameState").unwrap_or(0);
                let gt = get_f32(e, "m_pGameRules.m_fGameTime")
                    .or_else(|| get_f32(e, "m_pGameRules.m_flGameTime"))
                    .unwrap_or(tick as f32 / 30.0);
                let start = get_f32(e, "m_pGameRules.m_flGameStartTime").unwrap_or(0.0);
                self.game_time = (gt - start).max(0.0);
                let w = get_i64(e, "m_pGameRules.m_nGameWinner").unwrap_or(0);
                if w != 0 {
                    self.game_winner = w;
                }
                break;
            }
        }

        // Only emit frames once the match is active (or has orders)
        if game_state < 4 && self.pending_orders.is_empty() {
            return Ok(());
        }

        let mut heroes = Vec::with_capacity(10);
        let mut towers = Vec::with_capacity(24);
        for e in ctx.entities().iter() {
            let cls = e.class().name();
            if cls.starts_with("CDOTA_Unit_Hero_") {
                // Skip illusions, MK soldiers, and clones so only the 10 real heroes are emitted
                if let Some(rep) = get_i64(e, "m_hReplicatingOtherHeroModel") {
                    if rep as u32 != NO_HANDLE && rep != 0 {
                        continue;
                    }
                }
                if let Some(is_ill) = get_i64(e, "m_bIsIllusion") {
                    if is_ill != 0 {
                        continue;
                    }
                }
                let team = get_i64(e, "m_iTeamNum").unwrap_or(0);
                if team != 2 && team != 3 {
                    continue;
                }
                let hp = get_i64(e, "m_iHealth").unwrap_or(0);
                let max_hp = get_i64(e, "m_iMaxHealth").unwrap_or(1).max(1);
                let mana = get_f32(e, "m_flMana").unwrap_or(0.0).round() as i64;
                let max_mana = get_f32(e, "m_flMaxMana").unwrap_or(0.0).round() as i64;
                let lvl = get_i64(e, "m_iCurrentLevel").unwrap_or(1);
                let ab_pts = get_i64(e, "m_iAbilityPoints").unwrap_or(0);
                let atk_r = get_i64(e, "m_iAttackRange").unwrap_or(150);
                let pos = world_pos(e).unwrap_or([0.0, 0.0]);
                let eid = e.index();

                if !self.hero_ent_by_class.contains_key(&eid) {
                    let short = cls.trim_start_matches("CDOTA_Unit_Hero_").to_string();
                    self.hero_ent_by_class.insert(eid, short.clone());
                    self.heroes_seen.insert(eid, short);
                }

                // Compact item names (slots 0..6 main, 6..9 backpack, 15 tp, 16 neutral)
                let mut items: Vec<String> = Vec::new();
                for slot in [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16] {
                    let key = format!("m_Inventory.m_hItems.{:04}", slot);
                    if let Some(h) = get_i64(e, &key) {
                        if let Some(it) = deref(ctx, h as u32) {
                            if let Some(n) = entity_name(ctx, it) {
                                items.push(format!("{}:{}", slot, n));
                            }
                        }
                    }
                }
                heroes.push(json!([
                    eid, team, hp, max_hp, mana, max_mana, lvl, ab_pts, atk_r, pos[0], pos[1], items
                ]));
            } else if cls == "CDOTA_BaseNPC_Tower" || cls == "CDOTA_BaseNPC_Barracks" || cls == "CDOTA_BaseNPC_Fort" {
                let hp = get_i64(e, "m_iHealth").unwrap_or(0);
                if hp <= 0 {
                    continue;
                }
                let team = get_i64(e, "m_iTeamNum").unwrap_or(0);
                let pos = world_pos(e).unwrap_or([0.0, 0.0]);
                let kind = match cls {
                    "CDOTA_BaseNPC_Fort" => 2,
                    "CDOTA_BaseNPC_Barracks" => 1,
                    _ => 0,
                };
                towers.push(json!([e.index(), team, kind, hp, pos[0], pos[1]]));
            }
        }

        if heroes.is_empty() && self.pending_orders.is_empty() {
            return Ok(());
        }

        // Only emit ticks that contain orders OR every 1 second (30 ticks) to keep shards super compact
        let emit_state = !self.pending_orders.is_empty() || (tick % 30 == 0);
        if emit_state {
            let orders = std::mem::take(&mut self.pending_orders);
            let row = json!({
                "t": tick,
                "gt": (self.game_time * 10.0).round() / 10.0,
                "h": heroes,
                "tw": towers,
                "ord": orders,
            });
            self.frames.push(serde_json::to_string(&row).unwrap());
        }
        Ok(())
    }
}

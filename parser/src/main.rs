// openfive_replay inspect <replay.dem[.bz2]>
// Empirically checks what Dota 2 replay streams are populated:
//   - EDotaUserMessages counts (specifically SpectatorPlayerUnitOrders!)
//   - CombatLogEntry counts by type
//   - Hero entities & sample dynamic fields (position, HP, mana, abilities, items, attack target)
//   - Total ticks and elapsed match duration
mod extract;
mod extract_v2;

use prost::Message as _;
use serde_json::json;
use source2_demo::prelude::*;
use source2_demo::proto::CDotaUserMsgSpectatorPlayerUnitOrders;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufWriter, Read, Write};

fn read_replay(path: &str) -> anyhow::Result<Vec<u8>> {
    let raw = std::fs::read(path)?;
    if raw.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        let mut out = Vec::with_capacity(raw.len() * 4);
        let mut dec = zstd::stream::read::Decoder::new(&raw[..])?;
        let mut buf = vec![0u8; 1 << 20];
        loop {
            match dec.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => out.extend_from_slice(&buf[..n]),
                Err(err) => {
                    eprintln!("zstd stopped after {} bytes: {}", out.len(), err);
                    break;
                }
            }
        }
        Ok(out)
    } else if raw.starts_with(b"BZh") {
        let mut out = Vec::with_capacity(raw.len() * 4);
        bzip2::read::BzDecoder::new(&raw[..]).read_to_end(&mut out)?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

#[derive(Default)]
struct Inspector {
    user_msg_counts: BTreeMap<String, usize>,
    combat_log_counts: BTreeMap<String, usize>,
    hero_classes: BTreeSet<String>,
    sample_hero_fields: BTreeMap<String, String>,
    first_tick: Option<u32>,
    last_tick: u32,
    sample_order_len: Vec<usize>,
    total_combat_logs: usize,
    total_user_msgs: usize,
    has_spectator_orders: bool,
    spectator_order_count: usize,
    order_type_counts: BTreeMap<i32, usize>,
    sample_orders: Vec<serde_json::Value>,
    decode_errors: usize,
}

impl Observer for Inspector {
    fn interests(&self) -> Interests {
        Interests::TICK_END
            | Interests::ENTITY_STATE
            | Interests::STRING_TABLE_STATE
            | Interests::DOTA_USER_MESSAGE
            | Interests::COMBAT_LOG_ENTRIES
    }

    fn on_dota_user_message(
        &mut self,
        ctx: &Context,
        msg_type: EDotaUserMessages,
        msg: &[u8],
    ) -> ObserverResult {
        let name = format!("{:?}", msg_type);
        *self.user_msg_counts.entry(name.clone()).or_insert(0) += 1;
        self.total_user_msgs += 1;
        if msg_type == EDotaUserMessages::DotaUmSpectatorPlayerUnitOrders {
            self.has_spectator_orders = true;
            self.spectator_order_count += 1;
            if self.sample_order_len.len() < 10 {
                self.sample_order_len.push(msg.len());
            }
            match CDotaUserMsgSpectatorPlayerUnitOrders::decode(msg) {
                Ok(ord) => {
                    let ot = ord.order_type.unwrap_or(-1);
                    *self.order_type_counts.entry(ot).or_insert(0) += 1;
                    if self.sample_orders.len() < 12 && ctx.tick() > 15000 {
                        let pos = ord.position.as_ref().map(|p| json!([p.x, p.y, p.z]));
                        self.sample_orders.push(json!({
                            "tick": ctx.tick(),
                            "entindex": ord.entindex,
                            "order_type": ot,
                            "units": ord.units,
                            "target_index": ord.target_index,
                            "ability_id": ord.ability_id,
                            "pos": pos,
                            "queue": ord.queue,
                        }));
                    }
                }
                Err(_) => self.decode_errors += 1,
            }
        }
        Ok(())
    }

    fn on_combat_log(&mut self, _ctx: &Context, entry: &CombatLogEntry) -> ObserverResult {
        let kind = format!("{:?}", entry.r#type());
        *self.combat_log_counts.entry(kind).or_insert(0) += 1;
        self.total_combat_logs += 1;
        Ok(())
    }

    fn on_tick_end(&mut self, ctx: &Context) -> ObserverResult {
        let tick = ctx.tick();
        if self.first_tick.is_none() {
            self.first_tick = Some(tick);
        }
        self.last_tick = tick;

        if tick > 0 && tick % 1800 == 0 && self.hero_classes.len() < 10 {
            for e in ctx.entities().iter() {
                let cls = e.class().name();
                if cls.starts_with("CDOTA_Unit_Hero_") {
                    self.hero_classes.insert(cls.to_string());
                    if self.sample_hero_fields.is_empty() {
                        for f in e.fields() {
                            if let Some(v) = f.value {
                                let k = f.name;
                                if k.contains("Health")
                                    || k.contains("Mana")
                                    || k.contains("Cell")
                                    || k.contains("vecOrigin")
                                    || k.contains("Attack")
                                    || k.contains("Ability")
                                    || k.contains("Item")
                                    || k.contains("Dormant")
                                    || k.contains("TeamNum")
                                    || k.contains("Level")
                                    || k.contains("Gold")
                                {
                                    if self.sample_hero_fields.len() < 60 {
                                        self.sample_hero_fields
                                            .insert(k.to_string(), format!("{:?}", v));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn inspect(path: &str) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let bytes = read_replay(path)?;
    let decompressed_mb = bytes.len() as f64 / (1024.0 * 1024.0);
    let mut parser = Parser::new(&bytes)?;
    let obs = parser.register_observer::<Inspector>();
    parser.run_to_end()?;
    let st = obs.borrow();
    let mut top_um: Vec<(&String, &usize)> = st.user_msg_counts.iter().collect();
    top_um.sort_by(|a, b| b.1.cmp(a.1));
    top_um.truncate(25);

    let report = json!({
        "decompressed_mb": (decompressed_mb * 100.0).round() / 100.0,
        "parse_seconds": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        "first_tick": st.first_tick,
        "last_tick": st.last_tick,
        "total_user_msgs": st.total_user_msgs,
        "has_spectator_orders": st.has_spectator_orders,
        "spectator_order_count": st.spectator_order_count,
        "order_decode_errors": st.decode_errors,
        "order_type_counts": st.order_type_counts,
        "sample_orders": st.sample_orders,
        "sample_order_byte_lens": st.sample_order_len,
        "top_user_msgs": top_um,
        "total_combat_logs": st.total_combat_logs,
        "combat_log_counts": st.combat_log_counts,
        "hero_classes": st.hero_classes,
        "sample_hero_fields": st.sample_hero_fields,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn extract_cmd(path: &str, match_id: &str, out_path: &str) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let bytes = read_replay(path)?;
    let mut parser = Parser::new(&bytes)?;
    let obs = parser.register_observer::<extract::Extractor>();
    parser.run_to_end()?;
    let st = obs.borrow();

    let file = std::fs::File::create(out_path)?;
    let mut w = BufWriter::new(file);
    let header = json!({
        "type": "meta",
        "match_id": match_id,
        "winner": st.game_winner,
        "duration_s": (st.game_time * 10.0).round() / 10.0,
        "sample_ticks": extract::SAMPLE_TICKS,
        "frames": st.frames.len(),
        "orders": st.order_count,
        "heroes": st.heroes_seen,
    });
    writeln!(w, "{}", serde_json::to_string(&header)?)?;
    for line in &st.frames {
        writeln!(w, "{}", line)?;
    }
    w.flush()?;
    eprintln!(
        "extracted match={} frames={} orders={} winner={} in {:.2}s -> {}",
        match_id,
        st.frames.len(),
        st.order_count,
        st.game_winner,
        t0.elapsed().as_secs_f64(),
        out_path
    );
    Ok(())
}

fn extract_v2_cmd(path: &str, match_id: &str, out_path: &str) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let bytes = read_replay(path)?;
    let mut parser = Parser::new(&bytes)?;
    let obs = parser.register_observer::<extract_v2::ExtractorV2>();
    parser.run_to_end()?;
    let st = obs.borrow();

    let file = std::fs::File::create(out_path)?;
    let mut w = BufWriter::new(file);
    let header = json!({
        "type": "meta",
        "schema_version": "v2",
        "match_id": match_id,
        "winner": st.game_winner,
        "duration_s": (st.game_time * 10.0).round() / 10.0,
        "sample_ticks": extract_v2::SAMPLE_TICKS,
        "frames": st.frames.len(),
        "orders": st.order_count,
        "heroes": st.heroes_seen,
        "player_to_hero": st.player_to_hero_eid,
    });
    writeln!(w, "{}", serde_json::to_string(&header)?)?;
    for line in &st.frames {
        writeln!(w, "{}", line)?;
    }
    w.flush()?;
    eprintln!(
        "extracted_v2 match={} frames={} orders={} heroes={} winner={} in {:.2}s -> {}",
        match_id,
        st.frames.len(),
        st.order_count,
        st.heroes_seen.len(),
        st.game_winner,
        t0.elapsed().as_secs_f64(),
        out_path
    );
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match (args.get(1).map(String::as_str), args.get(2)) {
        (Some("inspect"), Some(path)) => inspect(path),
        (Some("extract"), Some(path)) => {
            let match_id = args.get(3).map(String::as_str).unwrap_or("0");
            let out_path = args.get(4).map(String::as_str).unwrap_or("out.jsonl");
            extract_cmd(path, match_id, out_path)
        }
        (Some("extract-v2"), Some(path)) => {
            let match_id = args.get(3).map(String::as_str).unwrap_or("0");
            let out_path = args.get(4).map(String::as_str).unwrap_or("out_v2.jsonl");
            extract_v2_cmd(path, match_id, out_path)
        }
        _ => anyhow::bail!("usage: openfive_replay inspect <replay> | extract <replay> <match_id> <out.jsonl> | extract-v2 <replay> <match_id> <out.jsonl>"),
    }
}

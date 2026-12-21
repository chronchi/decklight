//! The row the web screen draws: `docs/briefs/or-contract.md`'s `Room`, exactly.
//!
//! The EDOPro list carries no room title (`roomname` is empty on all measured rooms, §3), so the row's title is
//! the host's name: the `users[]` entry whose `pos == 0`, not the array's first element (§10, B2-13).
//! `roomnotes` is the second line.

use serde::{Deserialize, Serialize};

use crate::join::{BanlistInfo, Fit, Join, JoinKind, RoomList, Seat, Size};
use crate::raw::RawRoom;
use crate::words::{rule_mode, rule_words, RuleMode};
use crate::Msg;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum RoomState {
    Waiting,
    Started,
    Unknown,
}

/// `join` in the contract: the verdict plus its reason.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct RoomJoin {
    pub kind: JoinKind,
    pub why: Option<Msg>,
}

/// One listed room, serialized field-for-field to the contract's `Room`.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Room {
    pub id: u32,
    pub host: Option<String>,
    pub players: Vec<String>,
    pub notes: String,
    pub rules: Vec<Msg>,
    pub best_of: u8,
    pub master_rule: String,
    pub seat: Seat,
    pub size: Size,
    pub list: RoomList,
    pub fit: Fit,
    pub needpass: bool,
    pub state: RoomState,
    pub join: RoomJoin,
    pub banlist: Option<BanlistInfo>,
}

fn state_of(istart: &str) -> RoomState {
    match istart {
        "waiting" => RoomState::Waiting,
        "start" => RoomState::Started,
        _ => RoomState::Unknown,
    }
}

/// Build the contract row from a raw room and its verdict.
pub fn to_summary(raw: &RawRoom, join: Join) -> Room {
    Room {
        id: raw.roomid,
        host: raw
            .users
            .iter()
            .find(|user| user.pos == 0)
            .map(|user| user.name.clone()),
        players: raw.users.iter().map(|user| user.name.clone()).collect(),
        notes: raw.roomnotes.clone(),
        rules: rule_words(raw),
        best_of: raw.best_of,
        master_rule: match rule_mode(raw.duel_flag, raw.forbidden_types) {
            RuleMode::Master(n) => format!("mr{n}"),
            RuleMode::Goat => "goat".into(),
            RuleMode::Rush => "rush".into(),
            RuleMode::Speed => "speed".into(),
            RuleMode::Custom => "custom".into(),
        },
        seat: join.seat,
        size: join.size,
        list: join.list,
        fit: join.fit,
        needpass: raw.needpass,
        state: state_of(&raw.istart),
        join: RoomJoin {
            kind: join.kind,
            why: join.why,
        },
        banlist: join.banlist,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::join::{joinability, Capabilities, KnownBanlists};
    use crate::raw::RawUser;

    fn room() -> RawRoom {
        RawRoom {
            roomid: 12,
            roomname: String::new(),
            roomnotes: "note".into(),
            needpass: true,
            istart: "waiting".into(),
            roommode: 0,
            team1: 1,
            team2: 1,
            best_of: 3,
            duel_flag: crate::words::DUEL_MODE_MR5,
            forbidden_types: 0,
            extra_rules: 0,
            start_lp: 8000,
            start_hand: 5,
            draw_count: 1,
            time_limit: 0,
            rule: 0,
            no_check: false,
            no_shuffle: false,
            banlist_hash: 0,
            main_min: 40,
            main_max: 60,
            extra_min: 0,
            extra_max: 15,
            side_min: 0,
            side_max: 15,
            // The host is pos 0 even though it is not the first array entry.
            users: vec![
                RawUser {
                    pos: 1,
                    name: "guest".into(),
                },
                RawUser {
                    pos: 0,
                    name: "host".into(),
                },
            ],
        }
    }

    #[test]
    fn host_is_the_pos_zero_entry_and_state_maps() {
        let raw = room();
        let join = joinability(&raw, &Capabilities::default(), &KnownBanlists::default(), None);
        let summary = to_summary(&raw, join);
        assert_eq!(summary.host.as_deref(), Some("host"));
        assert_eq!(summary.state, RoomState::Waiting);
        let mut raw = raw;
        raw.istart = "start".into();
        assert_eq!(state_of(&raw.istart), RoomState::Started);
        raw.istart = "Duel:2 Turn:5".into();
        assert_eq!(state_of(&raw.istart), RoomState::Unknown);
    }

    #[test]
    fn serializes_to_the_contract_shape() {
        let mut raw = room();
        raw.users = vec![RawUser {
            pos: 0,
            name: "host".into(),
        }];
        let join = joinability(&raw, &Capabilities::default(), &KnownBanlists::default(), None);
        let value = serde_json::to_value(to_summary(&raw, join)).unwrap();
        let object = value.as_object().unwrap();
        let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "banlist",
                "best_of",
                "fit",
                "host",
                "id",
                "join",
                "list",
                "master_rule",
                "needpass",
                "notes",
                "players",
                "rules",
                "seat",
                "size",
                "state"
            ]
        );
        assert_eq!(object["join"]["kind"], "joinable");
        assert!(object["join"]["why"].is_null());
        assert_eq!(object["state"], "waiting");
        assert!(object["rules"].as_array().unwrap().iter().all(|m| {
            m.get("msg").is_some() && m.get("args").unwrap().is_object()
        }));
    }
}

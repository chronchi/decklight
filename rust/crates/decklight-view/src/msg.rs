//! `{msg, args}` beside every user-visible English string (i18n Phase 0; schema §1, §5).
//!
//! A producer keeps its English `text`/`label` byte for byte and adds the pair the client renders
//! instead: a stable dotted key (`view.*` in this crate) and typed arguments. Card args are
//! passcodes, never names (§1.5); numbers are JSON numbers; enum args drive a `select` inside the
//! message (§1.4). A message-valued argument (§5.2) is a `Text` nested as `{msg, args}`.

use serde_json::{Map, Value, json};

/// One translatable message: the catalog key and its typed arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub msg: &'static str,
    pub args: Map<String, Value>,
}

impl Text {
    pub fn new(msg: &'static str) -> Text {
        Text { msg, args: Map::new() }
    }

    /// Insert a typed argument (a JSON number, string, bool or null).
    pub fn arg(mut self, key: &str, value: Value) -> Text {
        self.args.insert(key.to_string(), value);
        self
    }

    /// A JSON number (`{n}`, `{pp}`, …).
    pub fn int(self, key: &str, n: i64) -> Text {
        self.arg(key, json!(n))
    }

    /// An enum token or raw engine text.
    pub fn string(self, key: &str, s: &str) -> Text {
        self.arg(key, Value::String(s.to_string()))
    }

    /// An explicit JSON null (a slot that does not apply to this zone kind).
    pub fn null(self, key: &str) -> Text {
        self.arg(key, Value::Null)
    }

    /// A card passcode (§1.5); `0` is an unknown/hidden card.
    pub fn card(self, code: i64) -> Text {
        self.int("card", code)
    }

    /// A message-valued argument (§5.2): the renderer resolves it and passes the sentence.
    pub fn message(mut self, key: &str, inner: &Text) -> Text {
        self.args.insert(key.to_string(), inner.to_json());
        self
    }

    /// The bare `{msg, args}` object (no English), e.g. as a nested argument.
    pub fn to_json(&self) -> Value {
        json!({"msg": self.msg, "args": Value::Object(self.args.clone())})
    }
}

/// The English a producer still writes, plus the message that renders it.
///
/// `msg` is `None` only where no catalog entry can reproduce this English today (the unnamed
/// card's "a face-down card" / "this card" fallback: a card arg is a passcode, and the frozen
/// `en` entry assumes a named card). Such a frame keeps its English and carries no `msg`.
#[derive(Clone, Debug)]
pub struct English {
    pub text: String,
    pub msg: Option<Text>,
}

impl English {
    /// English with no message.
    pub fn plain(text: impl Into<String>) -> English {
        English { text: text.into(), msg: None }
    }

    /// English with the message that renders it.
    pub fn new(text: impl Into<String>, msg: Text) -> English {
        English { text: text.into(), msg: Some(msg) }
    }

    /// English with an optional message.
    pub fn maybe(text: impl Into<String>, msg: Option<Text>) -> English {
        English { text: text.into(), msg }
    }

    /// The `msg`/`args` frame fields (empty when there is no message).
    pub fn fields(&self) -> Map<String, Value> {
        let mut out = Map::new();
        if let Some(msg) = &self.msg {
            out.insert("msg".into(), Value::String(msg.msg.to_string()));
            out.insert("args".into(), Value::Object(msg.args.clone()));
        }
        out
    }
}

/// Add `msg` + `args` beside the English field of a frame object (a no-op without a message).
pub fn attach(mut value: Value, english: &English) -> Value {
    if let Some(o) = value.as_object_mut() {
        o.extend(english.fields());
    }
    value
}

/// Every key this crate renders on a frame, in schema order (the P0-2/P0-3 interface).
///
/// Not listed: `view.loc.*` and the long `view.phase.*` words (they are `select` branches inside
/// `view.prompt.effectyn_in` and `view.prompt.idle`, never a frame's own `msg`), `view.say.place_in`
/// (the place event has its own sentence) and `view.label.kind_upper` (only an empty label would use
/// it, and the uppercase of an empty kind is empty).
pub const KEYS: &[&str] = &[
    // 2.1 prompt titles
    "view.prompt.idle",
    "view.prompt.battle",
    "view.prompt.chain",
    "view.prompt.chain_plain",
    "view.prompt.effectyn",
    "view.prompt.effectyn_in",
    "view.prompt.effectyn_text",
    "view.prompt.yesno_text",
    "view.prompt.yesno",
    "view.prompt.option",
    "view.prompt.card",
    "view.prompt.card_hint",
    "view.prompt.card_pick_range",
    "view.prompt.card_pick_one",
    "view.prompt.place",
    "view.prompt.place_card",
    "view.prompt.position",
    "view.prompt.position_card",
    "view.prompt.announce_card",
    "view.prompt.announce",
    "view.prompt.sort",
    "view.prompt.choose",
    // 2.2 option labels
    "view.label.option_fallback",
    "view.label.pass",
    "view.label.dont_chain",
    "view.label.yes",
    "view.label.yes_card",
    "view.label.no",
    "view.label.decline",
    "view.label.done",
    "view.label.cancel",
    "view.label.to_battle",
    "view.label.to_main2",
    "view.label.end_turn",
    "view.label.attack",
    "view.label.direct_attack",
    "view.label.normal_summon",
    "view.label.special_summon",
    "view.label.set_monster",
    "view.label.set_spell",
    "view.label.activate",
    "view.label.activate_effect",
    "view.label.change_position",
    "view.label.pos_attack",
    "view.label.pos_fd_attack",
    "view.label.pos_defense",
    "view.label.pos_fd_defense",
    "view.label.pos_choose",
    "view.label.declare_number",
    "view.label.declare_code",
    "view.label.put_next",
    "view.label.option_effect",
    "view.label.option",
    "view.label.select_face_down",
    "view.label.card_zone",
    "view.label.unselect",
    "view.label.unselect_card",
    "view.label.remove_counter",
    "view.label.remove_from",
    "view.label.kind",
    // 2.2 zones
    "view.zone.mzone",
    "view.zone.szone",
    "view.zone.field",
    "view.zone.pendulum",
    "view.zone.emz",
    // 2.4 duel-log verbs (V81-V83 included; place_in is unreachable, see below)
    "view.say.summon",
    "view.say.spsummon",
    "view.say.repos",
    "view.say.mset",
    "view.say.sset",
    "view.say.activate",
    "view.say.attack",
    "view.say.to_battle",
    "view.say.to_main2",
    "view.say.end_turn",
    "view.say.effect_yes",
    "view.say.effect_no",
    "view.say.choose",
    "view.say.select",
    "view.say.unselect",
    "view.say.finish",
    "view.say.cancel",
    "view.say.position_for",
    "view.say.declare_number",
    "view.say.declare_attribute",
    "view.say.declare_type",
    "view.say.declare_card",
    "view.say.order",
    "view.say.remove_counters",
    "view.say.rock_paper_scissors",
    "view.say.pass",
    "view.say.place",
    "view.say.place_anonymous",
    "view.say.plays",
    "view.hidden.activate",
    "view.hidden.select",
    "view.hidden.summon",
    "view.hidden.spsummon",
    "view.hidden.mset",
    "view.hidden.sset",
    "view.hidden.repos",
    "view.hidden.position",
    "view.hidden.effect_yes",
    "view.hidden.effect_no",
    "view.hidden.option",
    "view.hidden.attack",
    "view.hidden.place",
    "view.hidden.other",
    // 2.5 short phase words (the cues; the long forms are branches of view.prompt.idle)
    "view.phase.short.draw",
    "view.phase.short.standby",
    "view.phase.short.main1",
    "view.phase.short.battle",
    "view.phase.short.main2",
    "view.phase.short.end",
    // 2.6 recap lines
    "view.stats.negated_you",
    "view.stats.negated_you_anon",
    "view.stats.negated_bot",
    "view.stats.negated_bot_anon",
    "view.stats.negated",
    "view.stats.negated_anon",
    "view.stats.by",
    "view.stats.negated_effect",
    "view.stats.negated_activation",
    "view.stats.your_attack",
    "view.stats.bot_attack",
    "view.stats.damage_taken",
    "view.stats.damage_bot",
    "view.stats.damage_sub",
    "view.stats.wipe_you",
    "view.stats.wipe_bot",
    "view.stats.winchance_span",
    "view.stats.join",
    "view.stats.chart_turn",
    "view.stats.chart_now",
];

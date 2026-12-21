//! The frozen English and the `{msg, args}` pair for every user-visible sentence this crate puts on the wire
//! (i18n Phase 0, `docs/plans/i18n-phase0-schema.md` §3).
//!
//! Each function here is the *one* source for both halves of a message: the producer calls it for the frame and the
//! `dump_server_cases` test calls it for `config/i18n/server_cases.tsv`, so the TSV can never drift from the English
//! the code sends. The English is byte-identical to what the server sent before Phase 0 (§1.7); the key and the typed
//! arguments are what the client renders instead (§1.1, §1.5, §1.6).
//!
//! `decklight_view::msg` owns the `Text`/`English` types (P0-1); this module only names keys and builds arguments.

use decklight_view::{English, Text};
use serde_json::{Value, json};

/// A whole sentence with no arguments.
pub(crate) fn plain(key: &'static str, text: &'static str) -> English {
    English::new(text, Text::new(key))
}

const STORAGE_TEXT: &[(&str, &str)] = &[
    ("server.storage.analysis_unlinked", "This analysis is not linked to a saved game."),
    ("server.storage.asset_locked", "Art and models are managed by another running copy of the app. Close it and try again."),
    ("server.storage.backup", "Storage settings were restored from a backup; recent stars or limit changes may be missing. Review the size limit to turn it back on."),
    ("server.storage.busy", "Busy"),
    ("server.storage.cap_effect", "When the limit is exceeded, Decklight removes the oldest unstarred games after an ordinary match save. The same match-log effects apply"),
    ("server.storage.empty_trash", "Empty Trash permanently"),
    ("server.storage.expired", "This preview expired. Review again."),
    ("server.storage.external", "Managed outside the app"),
    ("server.storage.file_changed", "The file changed. Review deletion again."),
    ("server.storage.full_effect_many", "The full match logs keep these games' messages"),
    ("server.storage.full_effect_one", "The full match log keeps this game's messages"),
    ("server.storage.full_unknown", "Kept full: reason not recorded"),
    ("server.storage.game_missing", "Saved game file is missing"),
    ("server.storage.hosted_review", "Review needs a game you played in"),
    ("server.storage.interrupted", "A deletion was interrupted and may not have finished. Review your saved games."),
    ("server.storage.last_effect_many", "Deleting the last saved game of a match also removes its slim match log"),
    ("server.storage.last_effect_one", "Deleting the last saved game also removes its slim match log"),
    ("server.storage.log_changed", "The match log changed. Review deletion again."),
    ("server.storage.log_effect", "Saved games keep their existing capabilities. Games stored only in these logs can no longer be recovered"),
    ("server.storage.orphan", "Match log without saved games"),
    ("server.storage.payload_missing", "Saved game payload is unavailable."),
    ("server.storage.permanent", "Delete permanently"),
    ("server.storage.protected", "This item is protected and was kept."),
    ("server.storage.rebuild_effect", "This can bring back games you deleted"),
    ("server.storage.receipts_missing", "Save receipts are unavailable"),
    ("server.storage.reset", "Storage settings were reset."),
    ("server.storage.select_assets", "Select fewer files."),
    ("server.storage.select_fewer", "Select fewer games."),
    ("server.storage.slim_effect_many", "These games' messages will no longer be available in their match logs"),
    ("server.storage.slim_effect_one", "This game's messages will no longer be available in its match log"),
    ("server.storage.slim_sync", "Could not confirm the match log copy was written; it is checked again at next start"),
    ("server.storage.starred", "This game is starred and was kept."),
    ("server.storage.state_unavailable", "Storage settings are unavailable. Try again after checking file access."),
    ("server.storage.too_many", "Too many reviews open. Close one and try again."),
    ("server.storage.unclean", "Match did not finish cleanly"),
    ("server.storage.verify_failed", "Verification failed"),
];

pub(crate) fn storage_text(key: &'static str) -> English {
    let text = STORAGE_TEXT.iter().find_map(|(msg, text)| (*msg == key).then_some(*text))
        .expect("storage message is registered");
    plain(key, text)
}

/// A whole sentence whose argument is the untranslated upstream part (§1.2 `detail`).
pub(crate) fn with_detail(key: &'static str, text: String, detail: &str) -> English {
    English::new(text, Text::new(key).string("detail", detail))
}

/// An upstream failure's own sentence: the frame keeps it as `text`, and `server.err.detail` renders exactly it, so
/// the structure is uniform without inventing a key for text no catalog can translate.
pub(crate) fn upstream(text: String) -> English {
    English::new(text.clone(), Text::new("server.err.detail").string("detail", &text))
}

// ---------------------------------------------------------------- connection / protocol

pub fn not_json() -> English {
    plain("server.err.not_json", "not JSON")
}

pub fn unknown_message(which: &str) -> English {
    English::new(format!("unknown message {which}"), Text::new("server.err.unknown_message").string("which", which))
}

pub fn no_active_game() -> English {
    plain("server.err.no_active_game", "no active game (send new_game first)")
}

pub fn no_prompt() -> English {
    plain("server.err.no_prompt", "no prompt is waiting for you right now")
}

pub fn stale_prompt() -> English {
    plain("server.err.stale_prompt", "stale prompt (a newer one is waiting)")
}

pub fn wait_bot() -> English {
    plain("server.err.wait_bot", "Wait for the bot to finish")
}

pub fn pass_turn_bool() -> English {
    plain("server.err.pass_turn_bool", "pass_turn.on must be true|false")
}

pub fn chain_setting() -> English {
    plain("server.err.chain_setting", "settings.chain must be auto|all")
}

pub fn winchance_setting() -> English {
    plain("server.err.winchance_setting", "settings.winchance must be true|false")
}

pub fn practice_bool() -> English {
    plain("server.err.practice_bool", "practice must be true|false")
}

pub fn room_ready_bool() -> English {
    plain("server.err.room_ready_bool", "room_ready.ready must be true|false")
}

pub fn room_rps_hand() -> English {
    plain("server.err.room_rps_hand", "room_rps.hand must be 1 (scissors), 2 (rock) or 3 (paper)")
}

pub fn room_first_bool() -> English {
    plain("server.err.room_first_bool", "room_first.first must be true|false")
}

pub fn rematch_bool() -> English {
    plain("server.err.rematch_bool", "rematch.yes must be true|false")
}

pub fn option_index() -> English {
    plain("server.err.option_index", "index must be an option number")
}

pub fn illegal_option(index: i64, n: usize) -> English {
    English::new(
        format!("illegal option: option {index} of {n}"),
        Text::new("server.err.illegal_option").int("index", index).int("n", n as i64),
    )
}

pub fn illegal_option_detail(detail_text: &str) -> English {
    with_detail("server.err.illegal_option_detail", format!("illegal option: {detail_text}"), detail_text)
}

pub fn no_client() -> English {
    plain("server.err.no_client", "no client connection")
}

pub fn not_in_room() -> English {
    plain("server.err.not_in_room", "not in a room")
}

pub fn unknown_mode(which: &str) -> English {
    English::new(
        format!("unknown mode {which} (product|fast|random)"),
        Text::new("server.err.unknown_mode").string("which", which),
    )
}

pub fn unknown_first(which: &str) -> English {
    English::new(
        format!("unknown first {which} (rps|me|bot)"),
        Text::new("server.err.unknown_first").string("which", which),
    )
}

pub fn unknown_model(which: &str) -> English {
    English::new(format!("unknown model {which}"), Text::new("server.err.unknown_model").string("which", which))
}

pub fn unknown_deck(which: &str) -> English {
    English::new(format!("unknown deck {which}"), Text::new("server.err.unknown_deck").string("which", which))
}

pub fn unknown_deck_plain() -> English {
    plain("server.err.unknown_deck_plain", "unknown deck")
}

pub fn leave_room_first() -> English {
    plain("server.err.leave_room_first", "leave the room first")
}

pub fn off_in_rooms() -> English {
    plain("server.err.off_in_rooms", "Off in rooms")
}

pub fn scan_failed(detail_text: &str) -> English {
    with_detail("server.err.scan_failed", format!("could not scan: {detail_text}"), detail_text)
}

pub fn product_worker_gone() -> English {
    plain("server.err.product_worker_gone", "the product worker is gone")
}

pub fn product_nets(detail: &str, dir: &str) -> English {
    English::new(
        format!(
            "could not start the product opponent: {detail}. The product's nets live in {dir} (export them \
             with scripts/release/export_onnx.py, or pass --onnx <dir>)"
        ),
        Text::new("server.err.product_nets").string("detail", detail).string("dir", dir),
    )
}

pub fn no_client_study() -> English {
    plain("server.err.no_client_study", "no client connection to run the study")
}

pub fn no_client_product() -> English {
    plain("server.err.no_client_product", "no client connection to run the product duel")
}

pub fn opponent_start(mode: &str, detail: &str) -> English {
    English::new(
        format!("could not start the {mode} opponent: {detail}"),
        Text::new("server.err.opponent_start").string("mode", mode).string("detail", detail),
    )
}

pub fn bot_loading() -> English {
    plain("server.err.bot_loading", "the bot is still loading")
}

pub fn bot_loading_undo() -> English {
    plain("server.err.bot_loading_undo", "the bot is still loading (undo needs it)")
}

pub fn bot_loading_fast() -> English {
    plain("server.err.bot_loading_fast", "the bot is still loading (the fast opponent's model)")
}

pub fn bot_loading_belief() -> English {
    plain("server.err.bot_loading_belief", "the bot is still loading (the product's belief search)")
}

pub fn bot_loading_models() -> English {
    plain("server.err.bot_loading_models", "the bot is still loading (the product's models)")
}

pub fn preparing_cards() -> English {
    plain("server.err.preparing_cards", "Card search is still preparing…")
}

// ---------------------------------------------------------------- hints, review, undo

pub fn hints_practice_only() -> English {
    plain("server.err.hints_practice_only", "Hints are only in practice mode")
}

pub fn hints_need_bot() -> English {
    plain("server.err.hints_need_bot", "Hints need the full bot")
}

pub fn undo_practice_only() -> English {
    plain("server.err.undo_practice_only", "Undo is only in practice mode")
}

pub fn undo_needs_bot() -> English {
    plain("server.err.undo_needs_bot", "Undo needs the full bot")
}

pub fn cancel_needs_bot() -> English {
    plain("server.err.cancel_needs_bot", "Cancel needs the full bot")
}

pub fn review_needs_bot() -> English {
    plain("server.err.review_needs_bot", "Review needs the full bot")
}

pub fn seat_needs_full() -> English {
    plain(
        "server.err.seat_needs_full",
        "this online room game is saved as one seat's stream: Watch, the game page and the text export open it; replay, \
         bot_view and Review need a full record",
    )
}

pub fn no_finished_game() -> English {
    plain("server.err.no_finished_game", "no finished game to review (finish a game first)")
}

pub fn hint_failed(detail: &str) -> English {
    with_detail("server.err.hint_failed", format!("hint failed: {detail} (see server log)"), detail)
}

pub fn review_frame_failed(detail: &str) -> English {
    with_detail("server.err.review_frame_failed", format!("review_frame failed: {detail}"), detail)
}

pub fn review_failed(detail: &str) -> English {
    with_detail("server.err.review_failed", format!("review failed: {detail} (see server log)"), detail)
}

pub fn review_unavailable() -> English {
    plain("server.err.review_unavailable", "review is unavailable (calibration missing)")
}

pub fn review_frame_k() -> English {
    plain("server.err.review_frame_k", "review_frame.k must be a decision number")
}

pub fn no_review() -> English {
    plain("server.err.no_review", "no review yet (send review first)")
}

pub fn unknown_decision(k: i64) -> English {
    English::new(format!("unknown decision {k}"), Text::new("server.err.unknown_decision").int("k", k))
}

// ---------------------------------------------------------------- puzzles, primer, study

pub fn puzzle_unknown(which: &str) -> English {
    English::new(format!("unknown puzzle {which}"), Text::new("server.err.puzzle_unknown").string("which", which))
}

pub fn puzzle_bad(which: &str, field: &str) -> English {
    English::new(
        format!("bad puzzle {which}: '{field}'"),
        Text::new("server.err.puzzle_bad").string("which", which).string("field", field),
    )
}

pub fn puzzle_no_decks() -> English {
    plain("server.err.puzzle_no_decks", "puzzle decks unavailable: 'decks'")
}

pub fn puzzle_decks(detail: &str) -> English {
    with_detail("server.err.puzzle_decks", format!("puzzle decks unavailable: {detail}"), detail)
}

pub fn puzzle_over() -> English {
    plain("server.err.puzzle_over", "the puzzle position is already game over")
}

pub fn puzzle_duel(detail: &str) -> English {
    with_detail("server.err.puzzle_duel", format!("could not start the puzzle duel: {detail}"), detail)
}

pub fn fast_opponent(detail: &str) -> English {
    with_detail("server.err.fast_opponent", format!("could not start the fast opponent: {detail}"), detail)
}

pub fn replay_failed(detail: &str) -> English {
    with_detail("server.err.replay_failed", format!("replay failed: {detail}"), detail)
}

pub fn puzzle_solution_decks() -> English {
    plain("server.err.puzzle_solution_decks", "puzzle solution failed: 'decks'")
}

pub fn puzzle_solution(detail: &str) -> English {
    with_detail("server.err.puzzle_solution", format!("puzzle solution failed: {detail}"), detail)
}

pub fn puzzle_solution_log(detail: &str) -> English {
    with_detail("server.err.puzzle_solution_log", format!("puzzle solution failed: {detail} (see server log)"), detail)
}

pub fn primer_needs_deck() -> English {
    plain("server.err.primer_needs_deck", "primer needs my_deck")
}

pub fn already_studied(which: &str, games: i64) -> English {
    English::new(
        format!("already studied ({which} primer with {games} games)"),
        Text::new("server.err.already_studied").string("which", which).int("games", games),
    )
}

pub fn study_start(detail: &str) -> English {
    with_detail("server.err.study_start", format!("could not start the study: {detail}"), detail)
}

// ---------------------------------------------------------------- card search, live import, decks

pub fn describe_not_installed() -> English {
    plain("server.err.describe_not_installed", "describe mode not installed")
}

pub fn search_mode(which: &str) -> English {
    English::new(format!("unknown search mode {which}"), Text::new("server.err.search_mode").string("which", which))
}

pub fn semantic_search(detail: &str) -> English {
    with_detail("server.err.semantic_search", format!("could not start the semantic search: {detail}"), detail)
}

pub fn embeddings_load(detail: &str) -> English {
    with_detail("server.err.embeddings_load", format!("card embeddings could not be loaded: {detail}"), detail)
}

pub fn card_get_code() -> English {
    plain("server.err.card_get_code", "card_get.code must be a positive card code")
}

pub fn unknown_card(code: i64) -> English {
    English::new(format!("unknown card {code}"), Text::new("server.err.unknown_card").int("code", code))
}

pub fn deck_save_id() -> English {
    plain("server.err.deck_save_id", "deck_save.id must be a deck id")
}

pub fn deck_save_cover() -> English {
    plain("server.err.deck_save_cover", "deck_save.cover must be a positive card code")
}

pub fn deck_state() -> English {
    plain("server.err.deck_state", "deck_state.state must be \"draft\" or \"ready\"")
}

pub fn deck_import_ydk() -> English {
    plain("server.err.deck_import_ydk", "deck_import.ydk must be the .ydk text")
}

pub fn live_search_q() -> English {
    plain("server.err.live_search_q", "deck_import_live_search.q must be a deck name or archetype")
}

pub fn live_show_id() -> English {
    plain("server.err.live_show_id", "deck_import_live_show.id must be a tournament list id")
}

pub fn live_id() -> English {
    plain("server.err.live_id", "deck_import_live.id must be a tournament list id")
}

pub fn tournament_id_long() -> English {
    plain("server.err.tournament_id_long", "the tournament list id is too long")
}

pub fn search_text_long(max: i64) -> English {
    English::new(
        format!("the search text is longer than {max} characters; use a shorter deck name"),
        Text::new("server.err.search_text_long").int("max", max),
    )
}

pub fn live_hash() -> English {
    plain("server.err.live_hash", "deck_import_live.list_sha256 must be the 64-character hash the list showed")
}

pub fn live_op() -> English {
    plain("server.err.live_op", "deck_import_live.op must be 1-120 letters, digits, ':' '-' '_'")
}

pub fn live_list_changed() -> English {
    plain("server.err.live_list_changed", "the live list changed upstream: search again and pick the current list")
}

pub fn live_search_start(detail: &str) -> English {
    with_detail("server.err.live_search_start", format!("could not start the live search: {detail}"), detail)
}

pub fn live_lookup_start(detail: &str) -> English {
    with_detail("server.err.live_lookup_start", format!("could not start the live lookup: {detail}"), detail)
}

pub fn live_import_start(detail: &str) -> English {
    with_detail("server.err.live_import_start", format!("could not start the live import: {detail}"), detail)
}

pub fn stale_deck(rev: i64, state: &str) -> English {
    English::new(
        format!("this deck changed (now revision {rev} · {state}); reload it and try again"),
        Text::new("server.err.stale_deck").int("rev", rev).string("state", state),
    )
}

pub fn deck_not_ready(problems: &str) -> English {
    with_detail("server.err.deck_not_ready", format!("the deck cannot be marked ready: {problems}"), problems)
}

// ---------------------------------------------------------------- card packs

pub fn pack_no_source() -> English {
    plain(
        "server.err.pack_no_source",
        "New cards come with Decklight updates. Get the newest release at github.com/chronchi/decklight/releases \
         and install it over this one; your decks and saved games stay.",
    )
}

pub fn pack_duel_running() -> English {
    plain(
        "server.err.pack_duel_running",
        "finish the duel first: a card-pack update only runs while no duel is running",
    )
}

pub fn pack_running() -> English {
    plain("server.err.pack_running", "a card-pack update is already running")
}

pub fn pack_start() -> English {
    plain("server.err.pack_start", "could not start the card-pack update")
}

// ---------------------------------------------------------------- room (schema §3.4)

pub fn rooms_scanning() -> English {
    plain("server.rooms.scanning", "Another app on this device is scanning. Try again in a moment.")
}

pub fn rooms_scan_failed(detail: &str) -> English {
    with_detail("server.rooms.scan_failed", format!("Could not scan this network ({detail})"), detail)
}

/// S47: the puzzle goal, `kind` an enum and `lp` the opponent's life points as the English groups them.
pub fn puzzle_goal(kind: &str, lp: &str) -> English {
    English::new(
        format!("Win this turn · opponent has {lp} LP"),
        Text::new("server.puzzle.goal").string("kind", kind).string("lp", lp),
    )
}

pub fn room_no_port() -> English {
    plain("server.room.no_port", "could not open a port for the room (7911-7920 are all taken)")
}

pub fn room_start_failed(detail: &str) -> English {
    with_detail("server.room.start_failed", format!("could not start the room: {detail}"), detail)
}

pub fn room_closed() -> English {
    plain("server.room.closed", "the room has closed")
}

pub fn room_note_shared() -> English {
    plain("server.room.note_shared", "Games may be shared anonymously for research")
}

/// The journal hit its per-session cap (plan §8.4): recording stopped, the finished duels keep their records.
pub fn room_journal_capped(cap_bytes: u64) -> English {
    let mb = (cap_bytes / (1024 * 1024)).max(1);
    English::plain(format!(
        "This match's journal reached its {mb} MB limit, so recording stopped. Duels that already finished keep \
         their records; leave this match and start a new one to record again."
    ))
}

/// The journal file cannot be written: the match continues, but nothing from it will be saved.
pub fn room_journal_failed(detail: &str) -> English {
    English::plain(format!(
        "This match is not being recorded: the journal could not be written ({detail}). You can keep playing, \
         but nothing from this match will be saved."
    ))
}

/// A derived duel record failed its v2 gate; the duel is still in the journal for the next rebuild.
pub fn room_record_failed(detail: &str) -> English {
    English::plain(format!(
        "This duel's record could not be saved ({detail}). The match journal still has it; it is rebuilt on the \
         next start."
    ))
}

pub fn room_connection_lost(who: &str) -> English {
    English::new(
        format!("The connection to {who} was lost"),
        Text::new("server.room.connection_lost").string("who", who),
    )
}

pub fn room_closed_by(who: &str) -> English {
    English::new(format!("{who} closed the room"), Text::new("server.room.closed_by").string("who", who))
}

pub fn room_unreachable(host: &str, port: u16) -> English {
    English::new(
        format!("Could not reach {host}:{port}"),
        Text::new("server.room.unreachable").string("host", host).int("port", port as i64),
    )
}

pub fn room_bad_option(n: i64) -> English {
    English::new(
        format!("index must be an option number (0..{n})"),
        Text::new("server.room.bad_option").int("n", n),
    )
}

pub fn room_answer_failed(detail: &str) -> English {
    with_detail("server.room.answer_failed", format!("Could not answer the duel ({detail})"), detail)
}

pub fn room_host_name(name: &str) -> English {
    English::new(format!("{name}'s room"), Text::new("server.room.host_name").string("name", name))
}

pub fn room_bad_address() -> English {
    plain("server.room.bad_address", "Use an address like 192.0.2.20 or name:7911")
}

pub fn room_not_lobby() -> English {
    plain("server.room.not_lobby", "not in a room lobby")
}

pub fn room_host_starts() -> English {
    plain("server.room.host_starts", "the host starts the duel with room_start")
}

pub fn room_only_host() -> English {
    plain("server.room.only_host", "only the host starts the duel")
}

pub fn room_wait_ready() -> English {
    plain("server.room.wait_ready", "wait until the other player is ready")
}

pub fn room_no_rps() -> English {
    plain("server.room.no_rps", "no rock-paper-scissors to answer")
}

pub fn room_bad_hand() -> English {
    plain("server.room.bad_hand", "hand must be 1 (scissors), 2 (rock) or 3 (paper)")
}

pub fn room_no_turn_order() -> English {
    plain("server.room.no_turn_order", "no turn order to choose")
}

pub fn room_no_rematch() -> English {
    plain("server.room.no_rematch", "no rematch was offered")
}

pub fn room_no_duel() -> English {
    plain("server.room.no_duel", "no duel to surrender")
}

pub fn room_no_active_duel() -> English {
    plain("server.room.no_active_duel", "no active duel")
}

pub fn room_not_your_turn() -> English {
    plain("server.room.not_your_turn", "it is not your turn to choose")
}

pub fn room_not_connected() -> English {
    plain("server.room.not_connected", "not connected")
}

pub fn room_send_failed(detail: &str) -> English {
    with_detail("server.room.send_failed", format!("send failed: {detail}"), detail)
}

pub fn room_broken_packet(detail: &str) -> English {
    with_detail("server.room.broken_packet", format!("The room sent a broken packet ({detail})"), detail)
}

pub fn room_msgs_disagree() -> English {
    plain(
        "server.room.msgs_disagree",
        "The room rejected our move (the app and the room disagree about the duel)",
    )
}

pub fn room_connection_lost_short() -> English {
    plain("server.room.connection_lost_short", "Connection lost")
}

pub fn online_deck_selection() -> English {
    plain("server.online.deck_selection", "Choose a saved deck and refresh the room list.")
}

pub fn deck_list_invalid() -> English {
    plain("server.deck.list_invalid", "Choose one of the deck builder's lists.")
}

pub fn deck_list_missing(list: &str) -> English {
    English::new(
        format!("The {list} list asset is missing. Update the app assets to check this deck."),
        Text::new("server.deck.list_missing").string("list", list),
    )
}

pub fn deck_keep_invalid() -> English {
    plain("server.deck.keep_invalid", "Choose a saved deck, a card and how many printed copies to keep.")
}

pub fn room_no_player_seat() -> English {
    plain("server.room.no_player_seat", "No player seat was free; the room had filled or the duel had started.")
}

pub fn room_join_timeout() -> English {
    plain("server.room.join_timeout", "The room did not confirm a player seat in time.")
}

pub fn room_join_closed() -> English {
    plain("server.room.join_closed", "The room closed the connection before confirming a player seat.")
}

pub fn room_seat_cannot_resume() -> English {
    plain("server.room.seat_cannot_resume", "Disconnected. EDOPro servers do not let you rejoin your seat.")
}

pub fn room_deck_size(section: &str, current: usize, min: u16, max: u16) -> English {
    English::new(
        format!("The room requires {min}–{max} cards in {section}. Your deck has {current}."),
        Text::new("server.room.deck_size").string("section", section)
            .int("current", current as i64).int("min", i64::from(min)).int("max", i64::from(max)),
    )
}

pub fn room_err_password() -> English {
    plain("server.room.err.password", "Wrong password")
}

pub fn room_err_refused() -> English {
    plain("server.room.err.refused", "The room refused to let you join")
}

pub fn room_err_full() -> English {
    plain("server.room.err.full", "That room is full or has closed")
}

pub fn room_deck_refused(detail: &str) -> English {
    with_detail("server.room.deck_refused", format!("Your deck was refused: {detail}"), detail)
}

/// `ERR_SIDEERROR` (plan §7.2): the server refused the side deck and the sheet reopens; the invariant is repeated
/// because the message carries no reason (`STOCMsgFactory.cpp:217-220`).
pub fn room_side_refused() -> English {
    plain(
        "server.room.side_refused",
        "The server refused this side deck. Check the pile sizes, Skill and Legend limits, and registered cards.",
    )
}

/// The sheet's deck failed Multirole's rule before it was sent (plan §7.2); `why` names the broken part.
pub fn room_side_invalid(why: &str) -> English {
    with_detail("server.room.side_invalid", format!("This side deck was not sent: {why}"), why)
}

pub fn room_not_siding() -> English {
    plain("server.room.not_siding", "the siding step is not open")
}

pub fn room_side_locked() -> English {
    plain("server.room.side_locked", "the unchanged deck was already sent for this duel")
}

pub fn room_side_bad() -> English {
    plain("server.room.side_bad", "a side deck needs main, extra and side card lists")
}

pub fn room_match_live() -> English {
    plain("server.room.match_live", "the match is still going; finish it or leave the room")
}

// ---------------------------------------------------------------- create room (plan 2026-12-13 R1/R11/R5)

pub fn room_create_name() -> English {
    plain(
        "server.room.create.name",
        "Enter a duelist name of at most 19 characters, with no line breaks.",
    )
}

pub fn room_create_password() -> English {
    plain(
        "server.room.create.password",
        "Use a password of at most 19 characters, with no line breaks (leave it empty for an open room).",
    )
}

pub fn room_create_notes() -> English {
    plain(
        "server.room.create.notes",
        "Notes may use at most 199 bytes and cannot contain NUL characters.",
    )
}

pub fn room_create_lp() -> English {
    plain("server.room.create.lp", "Life points must be between 1 and 99999.")
}

pub fn room_create_hand() -> English {
    plain("server.room.create.hand", "The starting hand must be between 1 and 20 cards.")
}

pub fn room_create_draw() -> English {
    plain("server.room.create.draw", "Cards drawn each turn must be between 0 and 10.")
}

pub fn room_create_time() -> English {
    plain("server.room.create.time", "The time limit must be 0 (none) or up to 3600 seconds.")
}

pub fn room_create_best_of() -> English {
    plain("server.room.create.best_of", "Choose one duel (Bo1) or best of three (Bo3).")
}

pub fn room_create_mode() -> English {
    plain("server.room.create.mode", "Choose one of the offered rule sets.")
}

pub fn room_create_pool() -> English {
    plain("server.room.create.pool", "Choose OCG, TCG, both or any cards.")
}

pub fn room_create_lflist() -> English {
    plain("server.room.create.lflist", "Choose a banlist from the list, or no banlist.")
}

pub fn room_create_server() -> English {
    plain("server.room.create.server", "Choose a server from the list.")
}

/// R6: the server acknowledged rules other than the ones asked for; `detail` names the first difference.
pub fn room_create_rules_changed(detail: &str) -> English {
    with_detail(
        "server.room.create.rules_changed",
        format!("The server did not accept {detail}; the room was closed."),
        detail,
    )
}

/// The owner room's note (R9): where the room is listed, and that the notes are public.
pub fn room_created_note(server: &str) -> English {
    English::new(
        format!("Listed on {server}. Anyone there can read these notes."),
        Text::new("server.room.created_note").string("server", server),
    )
}

/// R3: the remote room is gone; the only way back is to create it again.
pub fn room_create_closed() -> English {
    plain(
        "server.room.create.closed",
        "The room closed. Create it again to keep playing with the same rules.",
    )
}

/// R4: a Start went out but no duel began.
pub fn room_start_timeout() -> English {
    plain(
        "server.room.start_timeout",
        "The duel did not start. Check that the other player is ready, then press Start duel again.",
    )
}

/// R4: the server did not give the owner the host seat (no host bit), so Start has no authority.
pub fn room_create_not_host() -> English {
    plain(
        "server.room.create.not_host",
        "The server did not seat you as the room's host. Leave and create the room again.",
    )
}

pub fn room_version_mismatch(room: &str, app: &str) -> English {
    English::new(
        format!(
            "Your app and the room use different EDOPro versions (room {room}, app {app}). Update the card pack."
        ),
        Text::new("server.room.version_mismatch").string("room", room).string("app", app),
    )
}

/// A LAN room's rule line (S27): `TCG · 8000 LP · Master Rule 5`.
/// `mode` is `1`..`5` (a master rule) or an enum token `goat|rush|speed|custom`.
pub fn room_rules(region: &str, lp: u32, mode: &str) -> English {
    let lp = lp as i64;
    let word = match region {
        "ocg" => "OCG",
        "tcg" => "TCG",
        _ => "OCG/TCG",
    };
    let rule = match mode {
        "goat" => "GOAT".to_string(),
        "rush" => "Rush Duel".to_string(),
        "speed" => "Speed Duel".to_string(),
        "custom" => "Custom rules".to_string(),
        n => format!("Master Rule {n}"),
    };
    English::new(
        format!("{word} · {lp} LP · {rule}"),
        Text::new("server.room.rules")
            .string("region", region)
            .int("lp", lp)
            .string("mode", mode),
    )
}

// ---------------------------------------------------------------- decks (§3.5)

pub fn deck_pasted(n: usize) -> English {
    English::new(format!("Pasted deck {n}"), Text::new("server.decks.pasted").int("n", n as i64))
}

pub fn deck_bad_spec() -> English {
    plain("server.decks.bad_spec", "deck must be a deck id, {\"ydk\": \"...\"} or {\"user\": \"<id>\"}")
}

pub fn deck_bad_spec_short() -> English {
    plain("server.decks.bad_spec_short", "deck must be a deck id or {\"ydk\": \"...\"}")
}

pub fn deck_unknown(id: &str) -> English {
    English::new(format!("unknown deck '{id}'"), Text::new("server.decks.unknown").string("id", id))
}

pub fn deck_unknown_detail(id: &str, detail: &str) -> English {
    English::new(
        format!("unknown deck '{id}': {detail}"),
        Text::new("server.decks.unknown_detail").string("id", id).string("detail", detail),
    )
}

/// S42: `what` is the enum token the catalog's `select` reads (`main_count|extra_count|unknown_card`); the English
/// label is derived here for the frozen `text`.
pub fn deck_illegal(what: &str, cur: usize, min: usize, max: usize, code: u32, card: &str) -> English {
    let label = match what {
        "main_count" => "main-deck count",
        "extra_count" => "extra-deck count",
        _ => "unknown card",
    };
    let mut text = format!("illegal deck ({label}: have {cur}, allowed {min}-{max})");
    let mut msg = Text::new("server.decks.illegal")
        .string("what", what)
        .int("cur", cur as i64)
        .int("min", min as i64)
        .int("max", max as i64)
        .int("code", code as i64);
    if code != 0 {
        text += &format!(": {code} ({card})");
        msg = msg.string("card", card);
    }
    English::new(text, msg)
}

pub fn deck_live_source(provider: &str, id: &str) -> English {
    English::new(
        format!("Live tournament list · {provider} · {id}"),
        Text::new("server.decks.live_source").string("provider", provider).string("id", id),
    )
}

pub fn deck_builtin() -> English {
    plain("server.decks.builtin", "Built in Decks")
}

pub fn deck_import_array(key: &str) -> English {
    English::new(
        format!("{key} must be an array of card codes"),
        Text::new("server.decks.import_array").string("key", key),
    )
}

pub fn deck_import_positive(key: &str) -> English {
    English::new(
        format!("{key} must contain positive card codes"),
        Text::new("server.decks.import_positive").string("key", key),
    )
}

pub fn deck_other_decks_note() -> English {
    plain("server.decks.other_decks_note", "used against other decks")
}

/// `server.deck_size.*` (S46) — built by `decklight-deck` itself, which has no `Text` type; the server registers the
/// same key/args shapes so the dump covers them. See `Problem::msg`/`Problem::args`.
pub fn deck_size_more(label: &str, n: usize, min: usize, k: usize) -> English {
    English::new(
        format!("{label} {n}/{min} · {k} more"),
        Text::new("server.deck_size.more")
            .string("label", label)
            .int("n", n as i64)
            .int("min", min as i64)
            .int("k", k as i64),
    )
}

pub fn deck_size_over(label: &str, n: usize, max: usize, k: usize) -> English {
    English::new(
        format!("{label} {n}/{max} · {k} too many"),
        Text::new("server.deck_size.over")
            .string("label", label)
            .int("n", n as i64)
            .int("max", max as i64)
            .int("k", k as i64),
    )
}

pub fn deck_size_copies_max(copies: usize, card: &str, code: u32, n: usize) -> English {
    English::new(
        format!("{copies} copies max: {card} ×{n}"),
        Text::new("server.deck_size.copies_max")
            .int("copies", copies as i64)
            .card(code as i64)
            .int("n", n as i64),
    )
}

pub fn deck_size_forbidden(card: &str, code: u32) -> English {
    English::new(format!("Forbidden: {card}"), Text::new("server.deck_size.forbidden").card(code as i64))
}

pub fn deck_size_limited(card: &str, code: u32, n: usize) -> English {
    English::new(
        format!("Limited (1): {card} ×{n}"),
        Text::new("server.deck_size.limited").card(code as i64).int("n", n as i64),
    )
}

pub fn deck_size_semi_limited(card: &str, code: u32, n: usize) -> English {
    English::new(
        format!("Semi-limited (2): {card} ×{n}"),
        Text::new("server.deck_size.semi_limited").card(code as i64).int("n", n as i64),
    )
}

// ---------------------------------------------------------------- startup, model, cards

pub fn model_base() -> English {
    plain("server.model.base", "Base model")
}

pub fn start_loading_cards() -> English {
    plain("server.start.loading_cards", "Loading the card search…")
}

pub fn start_loading_bot() -> English {
    plain("server.start.loading_bot", "Loading the bot…")
}

pub fn start_cards_panicked(detail: &str) -> English {
    with_detail("server.start.cards_panicked", format!("the card search index panicked: {detail}"), detail)
}

pub fn start_bot_panicked(detail: &str) -> English {
    with_detail("server.start.bot_panicked", format!("the bot's loader panicked: {detail}"), detail)
}

/// S13: `{"t":"error","code":"loading","stage":…,"text":"Loading the …"}`
pub fn loading_stage(stage: &str) -> English {
    let text = match stage {
        "cards" => "Loading the card search…".to_string(),
        "bot" => "Loading the bot…".to_string(),
        other => format!("Loading {other}…"),
    };
    English::new(text, Text::new("server.err.loading").string("stage", stage))
}

/// S14: the one save-failure sentence (play screen and room sink).
pub fn save_failed<E: std::fmt::Display>(e: &E) -> English {
    with_detail(
        "server.err.save_failed",
        format!(
            "this game could not be saved, so it will not appear in Games: {e}. Copy this message into a bug report \
             so the record format can be fixed"
        ),
        &e.to_string(),
    )
}

/// S15: no pack published yet (HTTP 404).
pub fn pack_not_published() -> English {
    plain(
        "server.packs.not_published",
        "No card pack is published at the pack address yet (HTTP 404). The built-in cards stay in use; try again later.",
    )
}

/// S16: a pack update failed.
pub fn pack_update_failed(detail: &str) -> English {
    with_detail(
        "server.packs.update_failed",
        format!("Card pack update failed: {detail}. The cards already on this device stay in use; try again later."),
        detail,
    )
}

/// S15/§6: the three sentences a pack status can carry (`decklight-cards` owns the words; the server keys them).
pub fn pack_rejected() -> English {
    plain("server.packs.rejected", "The newest card pack was rejected; using the previous pack.")
}

pub fn pack_installed() -> English {
    plain("server.packs.installed", "Card pack installed. Restart the server to use it.")
}

pub fn pack_rolled_back() -> English {
    plain("server.packs.rolled_back", "Rolled back to the previous card pack. Restart the server to use it.")
}

/// A `PackStatus.message` as English + key (an unknown sentence travels as its own `text`).
pub fn pack_message(text: &str) -> English {
    for english in [pack_rejected(), pack_installed(), pack_rolled_back()] {
        if english.text == text {
            return english;
        }
    }
    upstream(text.to_string())
}

/// S17: a pack rollback failed.
pub fn pack_rollback_failed(detail: &str) -> English {
    with_detail("server.packs.rollback_failed", format!("card pack rollback failed: {detail}"), detail)
}

// ---------------------------------------------------------------- play-surface titles (S8-S11, A23)

pub fn event_auto_passed() -> English {
    plain("view.event.auto_passed", "(auto-passed)")
}

pub fn caption_win() -> English {
    plain("view.caption.win", "Wins the duel")
}

pub fn title_replay(you: &str, them: &str, seed: i64) -> English {
    English::new(
        format!("{you} vs {them} · seed {seed} · decklight"),
        Text::new("view.title.replay").string("you", you).string("them", them).int("seed", seed),
    )
}

pub fn title_turn(turn: i64, who: &str) -> English {
    English::new(
        format!("Turn {turn}: {who} turn"),
        Text::new("view.title.turn").int("turn", turn).string("who", who),
    )
}

// ---------------------------------------------------------------- review (S1-S7)

/// The review mark enum (§3.1 S1/S2): the client picks the word (`view.mark.*`).
pub(crate) fn mark_of(win_pts_lost: f64, missed: bool) -> &'static str {
    if missed {
        "missed"
    } else if win_pts_lost >= -3.0 {
        "good"
    } else if win_pts_lost >= -7.0 {
        "inaccuracy"
    } else if win_pts_lost >= -15.0 {
        "mistake"
    } else {
        "blunder"
    }
}

/// S3: the note on a missed response. The agent's label is a message-valued argument (§5.2, passed as the
/// `{msg,args}` object the option already carries); `pp` is a number and `agent_label` that message's own English,
/// which the frozen sentence embeds.
pub fn review_missed_note(agent: Value, agent_label: &str, pp: f64) -> English {
    English::new(
        format!("You passed; the agent would activate {agent_label} ({pp:+.1} pp)"),
        Text::new("server.review.missed_note").arg("agent", agent).arg("pp", json!(pp)),
    )
}

/// The English word of a review mark, for the model-facing Ask `review` tool (the wire carries the enum, §3.1).
pub(crate) fn mark_word(mark: &str) -> &'static str {
    match mark {
        "good" => "Good",
        "inaccuracy" => "Inaccuracy",
        "mistake" => "Mistake",
        "blunder" => "Blunder",
        "missed" => "Missed response",
        _ => "",
    }
}

// ---------------------------------------------------------------- ask (§3.6)

pub fn ask_stopped() -> English {
    plain("ask.err.stopped", "Stopped.")
}

pub fn ask_limit_wait(provider: &str, wait: &str, detail: &str) -> English {
    English::new(
        format!("{provider} limit reached: try again in {wait}, or switch to another provider or model ({detail})"),
        Text::new("ask.err.limit_wait").string("provider", provider).string("wait", wait).string("detail", detail),
    )
}

pub fn ask_offline(provider: &str, detail: &str) -> English {
    English::new(
        format!("Could not reach {provider}: no internet connection. Check Wi-Fi or mobile data, then try again ({detail})"),
        Text::new("ask.err.offline").string("provider", provider).string("detail", detail),
    )
}

pub fn ask_retry(provider: &str, detail: &str) -> English {
    English::new(
        format!("{provider} did not answer after several tries ({detail}); try again"),
        Text::new("ask.err.retry").string("provider", provider).string("detail", detail),
    )
}

pub fn ask_rejected_key(provider: &str, detail: &str) -> English {
    English::new(
        format!("{provider} rejected the key: replace it in Settings ({detail})"),
        Text::new("ask.err.rejected_key").string("provider", provider).string("detail", detail),
    )
}

pub fn ask_unknown_model(provider: &str, detail: &str) -> English {
    English::new(
        format!("{provider} does not know this model: pick another one ({detail})"),
        Text::new("ask.err.unknown_model").string("provider", provider).string("detail", detail),
    )
}

pub fn ask_too_long(detail: &str) -> English {
    with_detail(
        "ask.err.too_long",
        format!("This chat is too long for the model: start a new chat or pick a model with a longer context ({detail})"),
        detail,
    )
}

pub fn ask_no_images(provider: &str, detail: &str) -> English {
    English::new(
        format!("{provider}'s model cannot read photos: pick a model that accepts images, or ask without the photo ({detail})"),
        Text::new("ask.err.no_images").string("provider", provider).string("detail", detail),
    )
}

pub fn ask_refused_model(provider: &str, detail: &str) -> English {
    English::new(
        format!("{provider} refused the model: pick another one ({detail})"),
        Text::new("ask.err.refused_model").string("provider", provider).string("detail", detail),
    )
}

pub fn ask_refused(provider: &str, detail: &str) -> English {
    English::new(
        format!("{provider} refused the request: check the provider settings ({detail})"),
        Text::new("ask.err.refused").string("provider", provider).string("detail", detail),
    )
}

pub fn ask_fatal(detail: &str) -> English {
    English::new(format!("{detail}; try again"), Text::new("ask.err.fatal").string("detail", detail))
}

pub fn ask_internal() -> English {
    plain(
        "ask.err.internal",
        "The answer stopped on an internal error (a bug): try again, and report it if it repeats",
    )
}

pub fn ask_no_games() -> English {
    plain("ask.replay.no_games", "no saved games yet: play a game first")
}

/// The same refusal when the app ships sample games to try.
pub fn ask_no_games_samples(list: &str) -> English {
    English::new(
        format!("no saved games yet: play a game first (sample games show how it works: {list})"),
        Text::new("ask.replay.no_games_samples").string("list", list),
    )
}

pub fn ask_photo() -> English {
    plain("ask.attach.photo", "Photo")
}

pub fn ask_unofficial() -> English {
    plain("ask.text.unofficial", "* The above text is unofficial")
}

pub fn ask_analysis_no_game(seat: i64) -> English {
    English::new(
        format!("seat {seat} has no decisions in this game"),
        Text::new("ask.analysis.err.no_game").int("seat", seat),
    )
}

pub fn ask_analysis_no_turn(seat: i64, turn: i64) -> English {
    English::new(
        format!("seat {seat} has no decisions on turn {turn}"),
        Text::new("ask.analysis.err.no_turn").int("seat", seat).int("turn", turn),
    )
}

pub fn ask_analysis_no_step(seat: i64, k: i64) -> English {
    English::new(
        format!("seat {seat} has no decision at step {k}; use one of its step IDs from key_turns or decisions"),
        Text::new("ask.analysis.err.no_step").int("seat", seat).int("k", k),
    )
}

// ---------------------------------------------------------------- Ask: the text export (A13-A18)

pub fn export_title(you: &str, them: &str) -> English {
    English::new(format!("{you} vs {them}"), Text::new("server.export.title").string("you", you).string("them", them))
}

/// A16: the words the export falls back to when a record carries no deck name.
pub fn export_fallbacks(which: &str) -> English {
    let word = match which {
        "you" => "Your deck",
        "them" => "opponent",
        "duelist" => "Duelist",
        other => other,
    };
    English::new(word.to_string(), Text::new("server.export.fallbacks").string("which", which))
}

/// A16: `(you)` / `(opp)` when both seats play the same deck.
pub fn export_seat_tag(seat: &str) -> English {
    let tag = if seat == "you" { "(you)" } else { "(opp)" };
    English::new(tag.to_string(), Text::new("server.export.seat_tag").string("seat", seat))
}

pub fn export_header(you: &str, them: &str, result: &str, turns: Value, went: &str, day: &str) -> English {
    let title = export_title(you, them);
    English::new(
        format!("{} · {result} · {turns} turns · you went {went} · {day}", title.text),
        Text::new("server.export.header")
            .string("you", you)
            .string("them", them)
            .string("result", result)
            .arg("turns", turns)
            .string("went", went)
            .string("day", day),
    )
}

pub fn export_turn(n: i64, mine: bool, lp_you: i64, lp_opp: i64) -> English {
    English::new(
        format!(
            "Turn {n} · {} · LP you {lp_you} · opponent {lp_opp}",
            if mine { "your turn" } else { "opponent's turn" }
        ),
        Text::new("server.export.turn")
            .int("n", n)
            .arg("mine", json!(mine))
            .int("lp_you", lp_you)
            .int("lp_opp", lp_opp),
    )
}

pub fn export_end(result: &str, lp_you: i64, lp_opp: i64) -> English {
    English::new(
        format!("End: {result} · LP you {lp_you} · opponent {lp_opp}"),
        Text::new("server.export.end")
            .string("result", result)
            .int("lp_you", lp_you)
            .int("lp_opp", lp_opp),
    )
}

pub fn export_no_game() -> English {
    plain("server.export.err.no_game", "no game to export: open a game or tick some in Select")
}

pub fn export_too_many(n: usize, max: usize) -> English {
    English::new(
        format!("{n} games ticked: export at most {max} at a time"),
        Text::new("server.export.err.too_many").int("n", n as i64).int("max", max as i64),
    )
}

pub fn export_turn_order(from: i32, to: i32) -> English {
    English::new(
        format!("from turn {from} is after to turn {to}: pick the turns again"),
        Text::new("server.export.err.turn_order").int("from", from as i64).int("to", to as i64),
    )
}

pub fn export_stopped() -> English {
    plain("server.export.err.stopped", "stopped")
}

pub fn export_seat_replay() -> English {
    plain(
        "server.export.err.seat_replay",
        "an online room game is saved as one seat's stream: the EDOPro replay file needs a full record; export the text \
         or a video instead",
    )
}

pub fn export_bad_format(format: &str) -> English {
    English::new(
        format!("cannot export as \"{format}\": pick EDOPro replay or Text (video, GIF and image are made on the phone)"),
        Text::new("server.export.err.bad_format").string("format", format),
    )
}

pub fn export_replay_failed(title: &str, detail: &str) -> English {
    English::new(
        format!("could not make the EDOPro replay of {title}: {detail}"),
        Text::new("server.export.err.replay").string("title", title).string("detail", detail),
    )
}

pub fn export_game(id: &str, detail: &str) -> English {
    English::new(
        format!("game {id}: {detail}"),
        Text::new("server.export.err.game").string("id", id).string("detail", detail),
    )
}

// ---------------------------------------------------------------- keys whose sentence the crate already sends elsewhere

pub fn live_stopped(action: &str) -> English {
    English::new(
        format!("the live {action} was stopped; try again"),
        Text::new("server.err.live_stopped").string("action", action),
    )
}

pub fn live_timeout(action: &str) -> English {
    English::new(
        format!("the live provider took too long during the {action}; try again"),
        Text::new("server.err.live_timeout").string("action", action),
    )
}

pub fn live_failed(action: &str, detail: &str) -> English {
    English::new(
        format!("the live provider could not finish the {action}: {detail}; try again"),
        Text::new("server.err.live_failed").string("action", action).string("detail", detail),
    )
}

// The notes the analysis tools put beside their JSON (A27). Model-facing and drawn by the Ask block: keys, because
// the block shows them.
pub fn note_criteria() -> English {
    plain(
        "ask.analysis.note.criteria",
        "criteria: 1 answered board, 2 activation spent early, 3 first own-turn LP loss, 4 plays left, 5 not judgeable",
    )
}

pub fn note_step_ids() -> English {
    plain("ask.analysis.note.step_ids", "step ids are (turn, seat, k); a row with valid false is shown, never judged")
}

pub fn note_hidden_card() -> English {
    plain("ask.analysis.note.hidden_card", "read from your seat: a hidden card carries no code or name")
}

pub fn note_selected_game() -> English {
    plain(
        "ask.analysis.note.selected_game",
        "The user selected this exact game. Use its record ID and the preloaded key turns. Call replay with record history to look up other games.",
    )
}

/// `ask.attach.selected_game` is the same sentence as `ask.analysis.note.selected_game`, under its own key.
pub fn attach_selected_game() -> English {
    English::new(note_selected_game().text, Text::new("ask.attach.selected_game"))
}

pub fn attach_cut() -> English {
    plain("ask.attach.cut", "the attachment was cut to fit; use focused tool calls and state what was unavailable")
}

pub fn attach_photo_note() -> English {
    plain("ask.attach.photo_note", "The attached photo:")
}

pub fn replay_bot_prob_note() -> English {
    plain(
        "ask.replay.bot_prob_note",
        "bot_prob is the bot's policy; win_chance (percent) plays one step ahead with the bot on both sides and \
         reads the value net, calibrated on bot games: an estimate, not a solved line",
    )
}

/// S25: one kind word of a monster's type line (the joined sentence is `card_type_monster`).
pub fn card_kind(kind: &str) -> English {
    let (key, word) = match kind {
        "fusion" => ("server.card.kind.fusion", "Fusion"),
        "synchro" => ("server.card.kind.synchro", "Synchro"),
        "xyz" => ("server.card.kind.xyz", "Xyz"),
        "link" => ("server.card.kind.link", "Link"),
        "ritual" => ("server.card.kind.ritual", "Ritual"),
        "pendulum" => ("server.card.kind.pendulum", "Pendulum"),
        "tuner" => ("server.card.kind.tuner", "Tuner"),
        "effect" => ("server.card.kind.effect", "Effect"),
        _ => ("server.card.kind.normal", "Normal"),
    };
    plain(key, word)
}

pub fn card_type_monster(kinds: &str) -> English {
    English::new(
        format!("{kinds} Monster"),
        Text::new("server.card.type_monster").string("kinds", kinds),
    )
}

pub fn card_spell() -> English {
    plain("server.card.spell", "Spell")
}

pub fn card_trap() -> English {
    plain("server.card.trap", "Trap")
}

pub fn card_unknown(code: &str) -> English {
    English::new(format!("type {code}"), Text::new("server.card.unknown").string("code", code))
}

pub fn puzzle_difficulty(d: &str) -> English {
    match d {
        "easy" => plain("server.puzzle.difficulty.easy", "Easy"),
        "hard" => plain("server.puzzle.difficulty.hard", "Hard"),
        _ => plain("server.puzzle.difficulty.medium", "Medium"),
    }
}

pub fn room_region(region: &str) -> English {
    match region {
        "ocg" => plain("server.room.region.ocg", "OCG"),
        "tcg" => plain("server.room.region.tcg", "TCG"),
        _ => plain("server.room.region.both", "OCG/TCG"),
    }
}

// ---------------------------------------------------------------- the dump registry

/// Every message this crate (or `decklight-deck`, mirrored above) puts on the wire, one representative case per key.
///
/// `dump_server_cases` writes it as `config/i18n/server_cases.tsv` and `tests/js/i18n_parity.test.mjs` renders each
/// key from the catalog and compares it with the English here (§1.7). A new message must be added here: the test
/// fails while a catalog key has no case or a case has no key.
pub(crate) fn cases() -> Vec<English> {
    let mut cases = vec![
        not_json(),
        upstream("upstream driver error".to_string()),
        unknown_message("'nope'"),
        no_active_game(),
        no_prompt(),
        stale_prompt(),
        wait_bot(),
        pass_turn_bool(),
        chain_setting(),
        winchance_setting(),
        practice_bool(),
        room_ready_bool(),
        room_rps_hand(),
        room_first_bool(),
        rematch_bool(),
        option_index(),
        illegal_option(7, 3),
        illegal_option_detail("bad response"),
        no_client(),
        not_in_room(),
        unknown_mode("'x'"),
        unknown_first("'x'"),
        unknown_model("'m'"),
        unknown_deck("'d'"),
        unknown_deck_plain(),
        leave_room_first(),
        off_in_rooms(),
        scan_failed("timeout"),
        product_worker_gone(),
        product_nets("missing", "/tmp/onnx"),
        no_client_study(),
        no_client_product(),
        opponent_start("fast", "boom"),
        bot_loading(),
        bot_loading_undo(),
        bot_loading_fast(),
        bot_loading_belief(),
        bot_loading_models(),
        preparing_cards(),
        hints_practice_only(),
        hints_need_bot(),
        undo_practice_only(),
        undo_needs_bot(),
        cancel_needs_bot(),
        review_needs_bot(),
        seat_needs_full(),
        no_finished_game(),
        hint_failed("boom"),
        review_frame_failed("boom"),
        review_failed("boom"),
        review_unavailable(),
        review_frame_k(),
        no_review(),
        unknown_decision(3),
        puzzle_unknown("'p1'"),
        puzzle_bad("'p1'", "seat"),
        puzzle_no_decks(),
        puzzle_decks("boom"),
        puzzle_over(),
        puzzle_duel("boom"),
        fast_opponent("boom"),
        replay_failed("boom"),
        puzzle_solution_decks(),
        puzzle_solution("boom"),
        puzzle_solution_log("boom"),
        primer_needs_deck(),
        already_studied("easy", 10),
        study_start("boom"),
        describe_not_installed(),
        search_mode("\"x\""),
        semantic_search("boom"),
        embeddings_load("boom"),
        card_get_code(),
        unknown_card(89631139),
        deck_save_id(),
        deck_save_cover(),
        deck_state(),
        deck_import_ydk(),
        live_search_q(),
        live_show_id(),
        live_id(),
        tournament_id_long(),
        search_text_long(80),
        live_hash(),
        live_op(),
        live_list_changed(),
        live_search_start("boom"),
        live_lookup_start("boom"),
        live_import_start("boom"),
        stale_deck(4, "ready"),
        deck_not_ready("Main 39/40 · 1 more"),
        pack_no_source(),
        pack_rejected(),
        pack_installed(),
        pack_rolled_back(),
        pack_duel_running(),
        pack_running(),
        pack_start(),
        rooms_scanning(),
        rooms_scan_failed("in use"),
        puzzle_goal("win", "8,000"),
        room_no_port(),
        room_start_failed("boom"),
        room_closed(),
        room_note_shared(),
        room_connection_lost("Kai"),
        room_closed_by("Kai"),
        room_unreachable("192.0.2.20", 7911),
        room_bad_option(3),
        room_answer_failed("bad response"),
        room_host_name("Kai"),
        room_bad_address(),
        room_not_lobby(),
        room_host_starts(),
        room_only_host(),
        room_wait_ready(),
        room_no_rps(),
        room_bad_hand(),
        room_no_turn_order(),
        room_no_rematch(),
        room_no_duel(),
        room_no_active_duel(),
        room_not_your_turn(),
        room_not_connected(),
        room_send_failed("broken pipe"),
        room_broken_packet("eof"),
        room_msgs_disagree(),
        room_connection_lost_short(),
        online_deck_selection(),
        deck_list_invalid(),
        deck_list_missing("tcg"),
        deck_keep_invalid(),
        room_no_player_seat(),
        room_join_timeout(),
        room_join_closed(),
        room_seat_cannot_resume(),
        room_deck_size("main", 39, 40, 60),
        room_err_password(),
        room_err_refused(),
        room_err_full(),
        room_deck_refused("bad card 1234"),
        room_side_refused(),
        room_side_invalid("main must stay 40 cards, not 39"),
        room_not_siding(),
        room_side_locked(),
        room_side_bad(),
        room_match_live(),
        room_create_name(),
        room_create_password(),
        room_create_notes(),
        room_create_lp(),
        room_create_hand(),
        room_create_draw(),
        room_create_time(),
        room_create_best_of(),
        room_create_mode(),
        room_create_pool(),
        room_create_lflist(),
        room_create_server(),
        room_create_rules_changed("the banlist TCG 2026.10"),
        room_created_note("EU Central · Casual"),
        room_create_closed(),
        room_start_timeout(),
        room_create_not_host(),
        room_version_mismatch("41.1", "42.0"),
        room_rules("tcg", 8000, "5"),
        room_rules("ocg", 8000, "4"),
        room_rules("both", 8000, "goat"),
        room_rules("both", 8000, "rush"),
        room_rules("both", 8000, "speed"),
        room_rules("both", 8000, "custom"),
        deck_pasted(2),
        deck_bad_spec(),
        deck_bad_spec_short(),
        deck_unknown("blue-eyes"),
        deck_unknown_detail("blue-eyes", "boom"),
        deck_illegal("main_count", 39, 40, 60, 0, ""),
        deck_illegal("unknown_card", 0, 0, 0, 1234, "#1234"),
        deck_live_source("YGOPRODeck", "abc"),
        deck_builtin(),
        deck_import_array("main"),
        deck_import_positive("main"),
        deck_other_decks_note(),
        deck_size_more("Main", 39, 40, 1),
        deck_size_over("Extra", 16, 15, 1),
        deck_size_copies_max(3, "#1234", 1234, 4),
        deck_size_forbidden("#1234", 1234),
        deck_size_limited("#1234", 1234, 2),
        deck_size_semi_limited("#1234", 1234, 3),
        model_base(),
        start_loading_cards(),
        start_loading_bot(),
        start_cards_panicked("boom"),
        start_bot_panicked("boom"),
        loading_stage("cards"),
        save_failed(&"disk full"),
        pack_not_published(),
        pack_update_failed("offline"),
        pack_rollback_failed("offline"),
        event_auto_passed(),
        caption_win(),
        title_replay("Blue Eyes", "Branded", 4711),
        title_turn(4, "Kai"),
        review_missed_note(json!({"msg": "view.label.activate", "args": {"card": 14558127}}), "Activate #14558127", -4.2),
        ask_stopped(),
        ask_limit_wait("OpenCode Go", "6 h", "429"),
        ask_offline("OpenCode Go", "dns"),
        ask_retry("OpenCode Go", "500"),
        ask_rejected_key("OpenCode Go", "401"),
        ask_unknown_model("OpenCode Go", "404"),
        ask_too_long("context length"),
        ask_no_images("OpenCode Go", "vision"),
        ask_refused_model("OpenCode Go", "model"),
        ask_refused("OpenCode Go", "400"),
        ask_fatal("boom"),
        ask_internal(),
        ask_no_games(),
        ask_no_games_samples("sample-1, sample-2"),
        ask_photo(),
        ask_unofficial(),
        live_stopped("search"),
        live_timeout("lookup"),
        live_failed("import", "timeout"),
        note_criteria(),
        note_step_ids(),
        note_hidden_card(),
        note_selected_game(),
        attach_selected_game(),
        attach_cut(),
        attach_photo_note(),
        replay_bot_prob_note(),
        card_kind("fusion"),
        card_kind("synchro"),
        card_kind("xyz"),
        card_kind("link"),
        card_kind("ritual"),
        card_kind("pendulum"),
        card_kind("tuner"),
        card_kind("effect"),
        card_kind("normal"),
        card_type_monster("Fusion"),
        card_spell(),
        card_trap(),
        card_unknown("0x1f"),
        puzzle_difficulty("easy"),
        puzzle_difficulty("medium"),
        puzzle_difficulty("hard"),
        room_region("ocg"),
        room_region("tcg"),
        room_region("both"),
        export_title("Blue Eyes", "Branded"),
        export_title("Your deck", "opponent"),
        export_fallbacks("you"),
        export_fallbacks("them"),
        export_fallbacks("duelist"),
        export_seat_tag("you"),
        export_seat_tag("opp"),
        export_header("Your deck", "opponent", "Win", json!(3), "second", "2026-11-15"),
        export_turn(2, true, 8000, 6100),
        export_end("Win", 8000, 0),
        export_no_game(),
        export_too_many(60, 50),
        export_turn_order(3, 2),
        export_stopped(),
        export_seat_replay(),
        export_bad_format("mp4"),
        export_replay_failed("Blue Eyes vs Branded", "boom"),
        export_game("abc", "boom"),
        ask_analysis_no_game(0),
        ask_analysis_no_turn(0, 3),
        ask_analysis_no_step(0, 7),
    ];
    cases.extend(STORAGE_TEXT.iter().map(|(key, _)| storage_text(key)));
    cases.extend(crate::storage::message_cases());
    cases.push(crate::storage_assets::kept_message(3));
    cases
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn repo() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
    }

    /// Every key of `web/i18n/en/{server,ask,view}.json` (server-emitted `view.*` captions live in view.json).
    fn catalog() -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for name in ["server.json", "ask.json", "view.json"] {
            let path = repo().join("web/i18n/en").join(name);
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let map: BTreeMap<String, String> = serde_json::from_str(&text).unwrap();
            out.extend(map);
        }
        out
    }

    /// `config/i18n/keys.tsv` rows this brief owns (owner P0-2), except the client-only mark enum words.
    fn owned_keys() -> Vec<String> {
        let path = repo().join("config/i18n/keys.tsv");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut out = Vec::new();
        for (i, line) in text.lines().enumerate() {
            if i == 0 {
                continue;
            }
            let mut cols = line.split('\t');
            let key = cols.next().unwrap_or("");
            let _namespace = cols.next();
            let owner = cols.next().unwrap_or("");
            if owner != "P0-2" {
                continue;
            }
            // The mark words are rendered from the enum by the client (`MARK_META`), never sent as a `msg`.
            if key.starts_with("view.mark.") {
                continue;
            }
            out.push(key.to_string());
        }
        out
    }

    /// Dumps every message this crate can put on the wire (schema §1.7, §9 P0-2) and checks it against the catalog.
    ///
    /// The TSV (`key<TAB>args-json<TAB>en`) is what `tests/js/i18n_parity.test.mjs` renders back through the `en`
    /// catalog: an English sentence here and its catalog message must agree byte for byte.
    #[test]
    fn dump_server_cases() {
        let cases = cases();
        let mut rows: Vec<(String, String, String)> = Vec::with_capacity(cases.len());
        for case in &cases {
            let Some(text) = &case.msg else { panic!("{}: a case with no key", case.text) };
            let args = serde_json::Value::Object(text.args.clone()).to_string();
            rows.push((text.msg.to_string(), args, case.text.clone()));
        }
        rows.sort();
        let mut out = String::from("key\targs\ten\n");
        for (key, args, en) in &rows {
            assert!(!en.contains('\n') && !en.contains('\t'), "{key}: a case must be one TSV line");
            out.push_str(&format!("{key}\t{args}\t{en}\n"));
        }
        let path = repo().join("config/i18n/server_cases.tsv");
        std::fs::write(&path, out).unwrap_or_else(|e| panic!("{}: {e}", path.display()));

        let catalog = catalog();
        // A key may appear twice only with different arguments: that is how a `select`/optional-argument variant is
        // covered. The same key with the same arguments twice hides a missing variant.
        let mut seen: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
        for (key, args, _) in &rows {
            if let Some(previous) = seen.get(key) {
                assert_ne!(previous, args, "{key}: the same case twice");
            } else {
                seen.insert(key.clone(), args.clone());
            }
            if !catalog.contains_key(key) {
                panic!("{key} is sent but missing from web/i18n/en/{{server,ask,view}}.json");
            }
        }
        let owned = owned_keys();
        let mut missing: Vec<&String> = owned.iter().filter(|k| !seen.contains_key(*k)).collect();
        missing.sort();
        assert!(missing.is_empty(), "keys with no case in `i18n::cases()`: {missing:?}");
        assert!(rows.len() >= 200, "only {} cases", rows.len());
    }
}

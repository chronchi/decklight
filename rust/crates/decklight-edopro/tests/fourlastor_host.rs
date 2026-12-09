//! The head-to-head room (docs/plans/2026-12-06-fourlastor-h2h.md, vehicle items 2-3): a forced seat read after the
//! client's hand, and a lobby that announces the exact rules the duel runs (MR1 = 0xD0700, rule 1, 8000/5/1).
//!
//! No ML: the bot is the scripted `StreamBot`, the client is a `LocalPeer`, and the duel is stopped right after the
//! seat is realised (the peer drops), so this is a laptop smoke, not a game.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use decklight_cards::{CardData, Deck, build_engine, default_cdbs, index_scripts, load_cards, parse_ydk};
use decklight_edopro::agent::StreamBot;
use decklight_edopro::host::{DuelHost, HostConfig, Seat, SeatChoice};
use decklight_edopro::protocol as P;
use ygoenv_sys::Engine;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn engine_and_cards() -> (Engine, BTreeMap<u32, CardData>) {
    let root = repo_root();
    let cards = load_cards(&default_cdbs(&root.join("third_party/BabelCDB"), &[])).unwrap();
    let scripts = index_scripts(&root.join("third_party/CardScripts"), &[]).unwrap();
    let engine = build_engine(&cards, &scripts);
    (engine, cards)
}

fn snake_eye() -> Deck {
    parse_ydk(&std::fs::read_to_string(repo_root().join("decks/pool/snake-eye.ydk")).unwrap())
}

fn temp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("decklight-fourlastor-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn recv_until(peer: &decklight_edopro::host::LocalPeer, mut pred: impl FnMut(&P::Frame) -> bool) -> P::Frame {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(f) = peer.out.recv_timeout(Duration::from_millis(100)) {
            if pred(&f) {
                return f;
            }
        }
        assert!(Instant::now() < deadline, "timed out waiting for a host packet");
    }
}

fn join(peer: &decklight_edopro::host::LocalPeer, deck: &Deck) -> P::HostInfo {
    peer.send(P::CTOS_PLAYER_INFO, &P::pack_player_info("fourlastor")).unwrap();
    peer.send(
        P::CTOS_JOIN_GAME,
        &P::pack_join_game(
            P::PRO_VERSION,
            0,
            P::client_version_bytes(
                P::CLIENT_VERSION.0,
                P::CLIENT_VERSION.1,
                P::CLIENT_VERSION.2,
                P::CLIENT_VERSION.3,
            ),
            "",
        ),
    )
    .unwrap();
    let info = recv_until(peer, |f| f.proto == P::STOC_JOIN_GAME);
    peer.send(P::CTOS_UPDATE_DECK, &P::pack_update_deck(&deck.main, &deck.extra, &deck.side))
        .unwrap();
    recv_until(peer, |f| f.proto == P::STOC_TYPE_CHANGE);
    peer.send(P::CTOS_HS_READY, &[]).unwrap();
    P::HostInfo::unpack(&info.payload).expect("the lobby's HostInfo")
}

#[test]
fn mr1_room_announces_its_rules_and_honours_the_forced_second_seat() {
    let (engine, cards) = engine_and_cards();
    let deck = snake_eye();
    let root = temp_dir("mr1");
    let record_out = root.join("match.jsonl");
    let cfg = HostConfig {
        send_replay: false,
        discovery: false,
        record_root: root.join("records"),
        accept_timeout: Duration::from_secs(10),
        read_timeout: Duration::from_millis(1),
        duel_timeout: Duration::from_secs(20),
        flags: 0xD0700,
        lp: 8000,
        hand: 5,
        draw: 1,
        seat: Some(SeatChoice::Second),
        record_out: Some(record_out.clone()),
        agent_seed: 7,
        ..HostConfig::default()
    };
    let mut host = DuelHost::new(&engine, &cards, None, cfg, None, "bot".into());
    let (local, peer) = Seat::local(0, "fourlastor".into());
    let bot = Seat::bot(1, deck.clone(), "product".into(), Box::new(StreamBot::new(7)));
    let d2 = deck.clone();
    let peer_thread = std::thread::spawn(move || {
        let info = join(&peer, &d2);
        // Vehicle item 2: the client sees exactly the room it plays.
        assert_eq!(info.duel_flag_low, 0xD0700, "HostInfo flags");
        assert_eq!(info.duel_flag_high, 0);
        assert_eq!(info.duel_rule, 1, "MR1 room");
        assert_eq!((info.start_lp, info.start_hand, info.draw_count), (8000, 5, 1));
        // The host reads this hand first, then throws to lose so the client takes first.
        recv_until(&peer, |f| f.proto == P::STOC_SELECT_HAND);
        peer.send(P::CTOS_HAND_RESULT, &[2]).unwrap();
        let hand = recv_until(&peer, |f| f.proto == P::STOC_HAND_RESULT);
        assert!(P::rps_beats(hand.payload[0], hand.payload[1]), "the bot must lose this throw");
        // The client won: it takes the first turn, so our bot realises the second seat.
        recv_until(&peer, |f| f.proto == P::STOC_SELECT_TP);
        peer.send(P::CTOS_TP_RESULT, &[1]).unwrap();
        // The duel starts; stop it here (nothing is played) and let the host record the realised seat.
        recv_until(&peer, |f| f.proto == P::STOC_GAME_MSG);
        std::thread::sleep(Duration::from_millis(200)); // let the host enter the duel loop, then drop
        drop(peer);
    });
    host.run_duel_with_seats(vec![local, bot]).expect("the host must not fail on a peer drop");
    peer_thread.join().unwrap();

    let text = std::fs::read_to_string(&record_out).expect("one match line");
    let line: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!(line["flags"], "0xD0700");
    assert_eq!(line["duel_rule"], 1);
    assert_eq!(line["bot_seat"], 1, "the bot realised the second seat");
    assert_eq!(line["human_seat"], 0);
    assert_eq!(line["result"], "disconnect");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn forced_first_seat_wins_the_throw_and_takes_the_first_turn() {
    let (engine, cards) = engine_and_cards();
    let deck = snake_eye();
    let root = temp_dir("first");
    let record_out = root.join("match.jsonl");
    let cfg = HostConfig {
        send_replay: false,
        discovery: false,
        record_root: root.join("records"),
        accept_timeout: Duration::from_secs(10),
        read_timeout: Duration::from_millis(1),
        duel_timeout: Duration::from_secs(20),
        flags: 0xD0700,
        seat: Some(SeatChoice::First),
        record_out: Some(record_out.clone()),
        agent_seed: 9,
        ..HostConfig::default()
    };
    let mut host = DuelHost::new(&engine, &cards, None, cfg, None, "bot".into());
    let (local, peer) = Seat::local(0, "fourlastor".into());
    let bot = Seat::bot(1, deck.clone(), "product".into(), Box::new(StreamBot::new(9)));
    let peer_thread = std::thread::spawn(move || {
        join(&peer, &deck);
        recv_until(&peer, |f| f.proto == P::STOC_SELECT_HAND);
        peer.send(P::CTOS_HAND_RESULT, &[1]).unwrap();
        let hand = recv_until(&peer, |f| f.proto == P::STOC_HAND_RESULT);
        // payload = (the client's throw, the bot's): the bot threw the winner.
        assert!(P::rps_beats(hand.payload[1], hand.payload[0]), "the bot must win this throw");
        // The bot won and took the first turn: the client is never asked for TP. Wait for MSG_START, then stop.
        recv_until(&peer, |f| f.proto == P::STOC_GAME_MSG);
        std::thread::sleep(Duration::from_millis(200));
        drop(peer);
    });
    host.run_duel_with_seats(vec![local, bot]).expect("the host must not fail on a peer drop");
    peer_thread.join().unwrap();
    let text = std::fs::read_to_string(&record_out).expect("one match line");
    let line: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!(line["bot_seat"], 0);
    assert_eq!(line["human_seat"], 1);
    let _ = std::fs::remove_dir_all(&root);
}

use std::io::Read;
use std::sync::{Arc, atomic::AtomicBool};

use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async, tungstenite::Message};

use super::*;
use crate::{Config, build_library, build_state, server};
use crate::journal::{HeadInfo, Journal};
use decklight_core::constants as C;
use decklight_edopro::protocol::STOC_GAME_MSG;

pub(crate) struct Fixture {
    config: Config,
    _dir: tempfile::TempDir,
}

impl Fixture {
    pub(crate) fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap();
        #[cfg(unix)]
        for name in ["third_party", "config", "decks", "src"] {
            std::os::unix::fs::symlink(repo.join(name), root.join(name)).unwrap();
        }
        let mut config = Config::defaults(root);
        config.token = "storage-gate".into();
        config.secrets = Some(Arc::new(crate::ask::keys::SessionOnly::default()));
        Self { config, _dir: dir }
    }

    pub(crate) fn app(&self) -> Arc<App> { build_state(&self.config).unwrap() }
    fn records(&self) -> &Path { &self.config.records_dir }
    fn pics(&self) -> &Path { &self.config.pics_dir }
    fn path(&self, id: &str) -> PathBuf { record_path(self.records(), id).unwrap() }

    pub(crate) fn stage(&self) -> Arc<App> {
        build_library(&self.config, Arc::new(crate::Startup::new(true))).unwrap()
    }

    fn mock_record(&self, id: &str, created: &str, hosted: bool) -> Value {
        let seats = if hosted { json!([{"type": "remote", "client": "unknown"},{"type": "remote", "client": "unknown"}]) }
            else { json!([{"type": "human"},{"type": "bot"}]) };
        json!({
            "format": decklight_analysis::record::FORMAT, "id": id, "created": created, "kind": "full",
            "mode": if hosted { "lan" } else { "random" }, "seats": seats,
            "result": {"winner": 0, "turns": 1}, "first": 0,
            "decks": [{"name": "Duel one"}, {"name": "Duel two"}],
        })
    }

    fn seed(&self, app: &App, id: &str, created: &str, ordinary: bool) {
        app.storage.lock().save(app, &self.mock_record(id, created, false), &self.path(id), ordinary).unwrap();
    }

    fn drop_index(&self) { fs::remove_file(self.records().join("index.sqlite")).unwrap(); }

    fn ids(&self) -> BTreeSet<String> {
        let db = rusqlite::Connection::open(self.records().join("index.sqlite")).unwrap();
        let mut q = db.prepare("SELECT id FROM matches").unwrap();
        q.query_map([], |r| r.get(0)).unwrap().collect::<Result<_, _>>().unwrap()
    }
}

pub(crate) fn synthetic_journal(app: &App, winners: &[u8]) -> Journal {
    synthetic_journal_at(app, winners, "2026-11-01T10:00:00Z")
}

fn synthetic_journal_at(app: &App, winners: &[u8], started_at: &str) -> Journal {
    let mut journal = Journal::create(&app.records.root, &HeadInfo {
        role: "guest".into(), server: "local".into(), gameid: 1, pro_version: 0x1354,
        client_version: [41, 0, 11, 0], name: "Fixture".into(), main: vec![89631139; 40],
        extra: vec![], side: vec![], deck_name: "Synthetic deck".into(),
        backend: json!({"id": "edopro", "server": "local", "as_of": "2026-12-11"}),
        started_at: started_at.into(),
    }).unwrap();
    for &winner in winners {
        let mut start = [0u8; 18];
        start[0] = C::MSG_START as u8;
        start[2..6].copy_from_slice(&8000u32.to_le_bytes());
        start[6..10].copy_from_slice(&8000u32.to_le_bytes());
        start[10] = 40;
        start[14] = 40;
        // A minimal completed seat stream with distinct duel segment hashes.
        assert!(journal.frame("in", STOC_GAME_MSG, &start).is_none());
        assert!(journal.frame("in", STOC_GAME_MSG, &[C::MSG_WIN as u8, winner, 1]).is_none());
    }
    journal
}

fn game_ids(values: &Value) -> Vec<&str> {
    values.as_array().unwrap().iter().map(|value| value.as_str().unwrap()).collect()
}

fn storage(app: &App, command: &str, args: Value) -> Value { dispatch(app, command, &args).unwrap() }

fn preview(app: &App, ids: &[&str], kind: &str) -> Value {
    storage(app, "storage_delete_preview", json!({"ids": ids, "kind": kind}))
}

fn row_ids(items: &Value) -> BTreeSet<String> {
    items["items"].as_array().unwrap().iter().map(|item| item["id"].as_str().unwrap().to_owned()).collect()
}

fn settled_full(app: &App, winners: &[u8]) -> (PathBuf, String, Vec<String>) {
    let mut capture = synthetic_journal(app, winners);
    capture.finish().unwrap();
    let path = capture.path().to_owned();
    let session = capture.session().to_owned();
    drop(capture);
    let data = read_journal(&path).unwrap();
    let ids = expected(app, &path, &data).unwrap().into_iter().map(|r| r["id"].as_str().unwrap().to_owned()).collect();
    (path, session, ids)
}

pub(crate) fn recovery_cases() {
    retry_recovery_cases();
    let f = Fixture::new();
    let app = f.app();
    let (log, session, ids) = settled_full(&app, &[0, 1, 2]);
    let data = read_journal(&log).unwrap();
    let recs = expected(&app, &log, &data).unwrap();
    let trash = f.records().join("trash");
    create_dir(&trash).unwrap();
    for (slot, dir) in [(0, f.records()), (1, trash.as_path())] {
        let mut record = recs[slot].clone();
        decklight_analysis::complete_v2(&mut record, app.analysis_ctx()).unwrap();
        decklight_record::save_gz(&record, &record_path(dir, &ids[slot]).unwrap()).unwrap();
    }
    let local = f.mock_record("local-trash", "2026-10-01T00:00:00Z", false);
    decklight_record::save_gz(&local, &record_path(&trash, "local-trash").unwrap()).unwrap();
    // This journal expects the same deterministic IDs, but a different session is different provenance.
    let (disputed, disputed_id, _) = settled_full(&app, &[0]);
    let mut trash_evidence = synthetic_journal_at(&app, &[0], "2026-10-01T00:00:00Z");
    trash_evidence.finish().unwrap();
    let evidence = trash_evidence.path().to_owned();
    let evidence_id = trash_evidence.session().to_owned();
    drop(trash_evidence);
    let bad = journal::expected_ids(&read_journal(&evidence).unwrap()).remove(0);
    let bad_path = record_path(&trash, &bad).unwrap();
    decklight_record::save_gz(&f.mock_record(&bad, "2026-10-01T00:00:00Z", false), &bad_path).unwrap();
    drop(app);
    let app = f.stage();
    let marker = Marker::read(&State::marker_path(&log, &session), &session).unwrap().unwrap();
    assert_eq!(marker.reason, Settlement::Recovered);
    assert_eq!(marker.ids, ids);
    assert_eq!(f.ids(), [ids[0].clone(), ids[2].clone()].into());
    assert!(!State::marker_path(&disputed, &disputed_id).exists());
    let protected = preview(&app, &[&evidence_id], "logs");
    assert_eq!(protected["count"], 0);
    assert_eq!(protected["protected_count"], 1);
    let blocked = storage(&app, "storage_items", json!({"kind":"trash"}));
    let blocked = blocked["items"].as_array().unwrap().iter().find(|item| item["id"] == bad).unwrap();
    assert_eq!(blocked["reason"], "disputed_trash");
    let review = preview(&app, &[], "trash");
    assert_eq!(row_ids(&storage(&app, "storage_items", review.clone())), ["local-trash".into(), ids[1].clone()].into());
    let remove = preview(&app, &[&session], "logs");
    assert_eq!(game_ids(&storage(&app, "storage_delete_confirm", remove)["removed"]), [&session[..]]);
    let emptied = storage(&app, "storage_delete_confirm", review);
    let expected = ["local-trash", ids[1].as_str()].into_iter().collect::<BTreeSet<_>>();
    assert_eq!(game_ids(&emptied["removed"]).into_iter().collect::<BTreeSet<_>>(), expected);
    // The disputed journal's evidence survives.
    assert!(disputed.is_file() && evidence.is_file() && bad_path.is_file());
    let remove = preview(&app, &[&ids[2]], "games");
    assert_eq!(storage(&app, "storage_delete_confirm", remove)["removed"][0], ids[2]);
    f.drop_index();
    drop(app);
    for _ in 0..2 {
        let app = f.app();
        assert_eq!(f.ids(), [ids[0].clone()].into());
        assert!(!f.path(&ids[2]).exists());
        let no = AtomicBool::new(false);
        assert!(crate::ask::replay::watch(&app, &json!({"record": ids[2]}), &no).unwrap_err().contains("Saved game file is missing"));
        assert_eq!(crate::ask::stats::my_stats(&json!({}), &f.records().join("index.sqlite")).unwrap()["summary"]["games"], 1);
    }
}

#[test]
fn storage_owner_and_durability() {
    unlink_and_interruption_cases();
    publication_cases();
    retention_cases();
    lan_move_failures();
    state_io_case();
    let f = Fixture::new();
    let app = f.app();
    assert!(app.assets.writes_art() && app.assets.model_writes());
    let mut competing = f.config.clone();
    competing.records_dir = f.records().join("rooms");
    assert!(build_state(&competing).err().unwrap().contains("Saved games are already open in another Decklight process"));
    let other = f.config.root.join("other-records");
    competing.records_dir = other;
    let borrower = build_state(&competing).unwrap();
    assert!(borrower.assets.owns_art() && !borrower.assets.writes_art());
    assert!(!borrower.assets.model_writes());
    assert!(dispatch(&borrower, "storage_delete_preview", &json!({"kind":"art"})).unwrap_err().contains("another running copy"));
    drop(borrower);

    let rooms = f.records().join("rooms");
    create_dir(&rooms).unwrap();
    let hosted = crate::ask::replay::tests::hosted_game(&app, 7);
    let record = |id: &str, created: &str| {
        let mut record = app.records.build(&hosted, id, created);
        decklight_analysis::complete_v2(&mut record, app.analysis_ctx()).unwrap();
        record
    };
    let upgrade = record("upgrade", "2026-11-03T00:00:00Z");
    let listed = record_path(&rooms, "upgrade").unwrap();
    app.records.save(&upgrade, &listed).unwrap();
    fs::write(rooms.join("upgrade.review.json"), b"old review").unwrap();
    let found = record_path(&rooms, "found").unwrap();
    let unlisted = record_path(&rooms, "unlisted").unwrap();
    let nested = crate::record::RecordEnv::new(&f.config.root, &rooms);
    nested.save(&record("found", "2026-11-02T00:00:00Z"), &found).unwrap();
    decklight_record::save_gz(&f.mock_record("unlisted", "", true), &unlisted).unwrap();
    fs::write(rooms.join("found.review.json"), b"found review").unwrap();
    drop(app);
    let app = f.stage();
    assert!(f.path("upgrade").exists());
    assert_eq!(fs::read(f.records().join("upgrade.review.json")).unwrap(), b"old review");
    assert_eq!(row_ids(&storage(&app, "storage_items", json!({"kind":"lan"}))), ["found".into(), "unlisted".into()].into());
    assert_eq!(f.ids(), ["upgrade".into()].into());
    assert_eq!(storage(&app, "storage_usage", json!({}))["analysis"]["bytes"], 22);
    let no = AtomicBool::new(false);
    assert!(crate::ask::replay::watch(&app, &json!({"record":"found"}), &no).is_err());
    let cap = storage(&app, "storage_cap_preview", json!({"limit_mib":1}));
    storage(&app, "storage_cap_confirm", cap);
    let restore = storage(&app, "storage_lan_restore_preview", json!({"ids":["found"]}));
    let restored = storage(&app, "storage_lan_restore_confirm", restore);
    assert_eq!(restored["moves"][0]["record"], "moved");
    assert_eq!(restored["moves"][0]["review"], "moved");
    assert!(!found.exists());
    let deletion = preview(&app, &["unlisted"], "lan");
    assert_eq!(storage(&app, "storage_delete_confirm", deletion)["removed"], json!(["unlisted"]));
    storage(&app, "game_keep", json!({"id":"found", "keep":true}));
    f.drop_index();
    drop(app);
    let app = f.app();
    assert_eq!(f.ids(), ["found".into(), "upgrade".into()].into());
    let no = AtomicBool::new(false);
    let list = crate::ask::games::list(&app, &json!({"filter":"hosted"}), &no).unwrap();
    assert_eq!(list["total"], 2);
    assert_eq!(list["games"][0]["you_went"], "hosted");
    assert_eq!(list["games"][1]["starred"], true);
    let error = crate::ask::games::review(&app, &json!({"record":"found"}), &no, &|_, _| {}).unwrap_err();
    assert_eq!(error.text(), "Review needs a game you played in");
    let watch = crate::ask::replay::watch(&app, &json!({"record":"found", "to_turn":1, "reveal":false}), &no).unwrap();
    assert_eq!(watch["seat"], 0);
    assert_eq!(watch["starred"], true);
    let frames = watch["frames"].as_array().unwrap();
    for player in ["you", "bot"] {
        assert!(frames.iter().any(|frame| frame["view"][player]["hand"].as_array()
            .is_some_and(|hand| !hand.is_empty() && hand.iter().all(|card| !card.is_null()))));
    }
    let export = crate::ask::export::export(&app, &json!({"ids":["found"], "as":"yrp"}), &no).unwrap();
    assert!(!export["files"][0]["data"].as_str().unwrap().is_empty());
    let fresh = app.save_record(&hosted).unwrap();
    assert_eq!(fresh.parent(), Some(f.records()));
    assert_eq!(crate::ask::games::list(&app, &json!({"filter":"hosted"}), &no).unwrap()["total"], 3);
    assert_eq!(crate::ask::stats::my_stats(&json!({}), &f.records().join("index.sqlite")).unwrap()["summary"]["games"], 0);

    let state_file = f.records().join("state.json");
    let backup = f.records().join("state.json.bak");
    let live = f.path("found");
    let original = fs::read(&live).unwrap();
    let desired = Settings { deleting: true, limit_mib: Some(1), ..Settings::default() };
    drop(app);
    write_settings(f.records(), "state.json.bak", &desired).unwrap();
    fs::remove_file(state_file).unwrap();
    let app = f.app();
    let usage = storage(&app, "storage_usage", json!({}));
    assert_eq!(usage["suspended"], true);
    assert!(usage["notices"].as_array().unwrap().iter().any(|entry| entry["msg"] == "server.storage.interrupted"));
    assert!(!read_settings(&backup).unwrap().unwrap().deleting);
    assert_eq!(fs::read(&live).unwrap(), original);
    drop(app);
    let app = f.app();
    let usage = storage(&app, "storage_usage", json!({}));
    assert_eq!(usage["suspended"], true);
    assert!(usage["notices"].as_array().unwrap().iter().all(|entry| entry["msg"] != "server.storage.interrupted"));
    f.seed(&app, "after-backup", "2026-12-01T00:00:00Z", true);
    assert!(f.ids().contains("after-backup") && live.is_file());
}

type Socket = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

async fn send(sock: &mut Socket, command: &str, args: Value) -> Value {
    sock.send(Message::Text(json!({"t": command, "req": 17, "args": args}).to_string().into())).await.unwrap();
    let message = tokio::time::timeout(std::time::Duration::from_secs(30), sock.next()).await.unwrap().unwrap().unwrap();
    let answer: Value = serde_json::from_str(message.to_text().unwrap()).unwrap();
    assert_eq!(answer["req"], 17);
    assert_eq!(answer["t"], command);
    answer
}

async fn request(sock: &mut Socket, command: &str, args: Value) -> Value {
    let answer = send(sock, command, args).await;
    assert!(answer["error"].is_null(), "{command}: {answer}");
    answer["result"].clone()
}

async fn sockets(app: &Arc<App>) -> (Socket, Socket, tokio::task::JoinHandle<io::Result<()>>) {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let address = listener.local_addr().unwrap();
    let router = server::shared_router(app);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    assert!(connect_async(format!("ws://{address}/ws?storage=1&t=wrong")).await.is_err());
    let endpoint = format!("ws://{address}/ws?storage=1&t={}", app.token);
    let (a, _) = connect_async(&endpoint).await.unwrap();
    let (b, _) = connect_async(&endpoint).await.unwrap();
    (a, b, server)
}

#[tokio::test]
async fn app_socket_takeover_closes_the_old_socket_and_keeps_the_new_art_sink() {
    let f = Fixture::new();
    let app = f.app();
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let endpoint = format!("ws://{}/ws?t={}", listener.local_addr().unwrap(), app.token);
    let router = server::shared_router(&app);
    let task = tokio::spawn(async move { axum::serve(listener, router).await });

    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let (mut old, _) = connect_async(&endpoint).await.unwrap();
        assert!(old.next().await.unwrap().unwrap().is_text());
        let (mut new, _) = connect_async(&endpoint).await.unwrap();
        let code = loop {
            if let Message::Close(Some(frame)) = old.next().await.unwrap().unwrap() {
                break u16::from(frame.code);
            }
        };
        assert_eq!(code, 4400);
        let req = json!({"t":"storage_cap_preview", "req":17, "args":{"limit_mib":500}});
        new.send(Message::Text(req.to_string().into())).await.unwrap();
        let mut art = false;
        let mut cap = false;
        while !(art && cap) {
            let message = new.next().await.unwrap().unwrap();
            let frame: Value = serde_json::from_str(message.to_text().unwrap()).unwrap();
            art |= frame["t"] == "art_sync";
            if frame["t"] == "storage_cap_preview" {
                assert_eq!(frame["req"], 17);
                assert_eq!(frame["result"]["limit_mib"], 500);
                cap = true;
            }
        }
    }).await.expect("the new socket should remain usable after takeover");
    task.abort();
}

#[tokio::test]
async fn storage_preview_confirm_restart() {
    changed_file_and_log().await;
    cap_remeasure_case(false).await;
    cap_remeasure_case(true).await;
    bounded_asset_manifests().await;
    deferred_eviction().await;
    let f = Fixture::new();
    let app = f.app();
    let (full, session, ids) = settled_full(&app, &[0]);
    drop(app);
    let app = f.app();
    assert_eq!(f.ids(), [ids[0].clone()].into());
    let original = fs::read(f.path(&ids[0])).unwrap();
    let (mut a, mut b, server) = sockets(&app).await;
    let game = json!({"ids": ids});
    let journal = json!({"ids": [session]});
    let first = request(&mut a, "storage_delete_preview", game.clone()).await;
    request(&mut b, "game_keep", json!({"ids":ids, "keep":true})).await;
    let skipped = request(&mut a, "storage_delete_confirm", first).await;
    assert_eq!(skipped["skipped"][0]["reason"]["msg"], "server.storage.starred");
    assert_eq!(skipped["reclaimed_bytes"], 0);
    request(&mut b, "game_keep", json!({"ids":ids, "keep":false})).await;

    let generation = app.storage.lock().generation();
    let cache = crate::server::review_cache_path(&f.path(&ids[0]));
    let first = request(&mut a, "storage_delete_preview", game.clone()).await;
    let second = request(&mut b, "storage_delete_preview", game.clone()).await;
    let deleted = request(&mut a, "storage_delete_confirm", first.clone()).await;
    assert_eq!(deleted["removed"], json!(ids));
    assert_eq!(deleted["reclaimed_bytes"], original.len());
    assert!(crate::ask::games::publish_review(&app, &ids[0], generation, &f.path(&ids[0]), &cache, &json!({})).is_err());
    assert!(!cache.exists());
    let rebuild = request(&mut b, "storage_rebuild_preview", journal.clone()).await;
    let rebuilt = request(&mut b, "storage_rebuild_confirm", rebuild.clone()).await;
    assert_eq!(rebuilt["rebuilt"], json!(ids));
    assert_eq!(fs::read(f.path(&ids[0])).unwrap(), original);
    assert_eq!(send(&mut b, "storage_delete_confirm", second).await["error"]["msg"], "server.storage.expired");
    assert_eq!(request(&mut a, "storage_delete_confirm", first.clone()).await, deleted);
    assert_eq!(f.ids(), [ids[0].clone()].into());

    let remove = request(&mut b, "storage_delete_preview", game.clone()).await;
    request(&mut b, "storage_delete_confirm", remove).await;
    assert_eq!(request(&mut a, "storage_rebuild_confirm", rebuild).await, rebuilt);
    let first_rebuild = request(&mut a, "storage_rebuild_preview", journal.clone()).await;
    let second_rebuild = request(&mut b, "storage_rebuild_preview", journal).await;
    request(&mut a, "storage_rebuild_confirm", first_rebuild).await;
    let remove = request(&mut a, "storage_delete_preview", game).await;
    request(&mut a, "storage_delete_confirm", remove).await;
    assert_eq!(send(&mut b, "storage_rebuild_confirm", second_rebuild).await["error"]["msg"], "server.storage.expired");
    assert!(f.ids().is_empty());
    assert!(full.exists());

    let enabled = request(&mut a, "storage_cap_preview", json!({"limit_mib":2})).await;
    let enabled_report = request(&mut a, "storage_cap_confirm", enabled.clone()).await;
    let stale_cap = request(&mut a, "storage_cap_preview", json!({"limit_mib":1})).await;
    let off = request(&mut b, "storage_cap_preview", json!({"limit_mib":null})).await;
    let off_report = request(&mut b, "storage_cap_confirm", off.clone()).await;
    assert_eq!(send(&mut a, "storage_cap_confirm", stale_cap).await["error"]["msg"], "server.storage.expired");
    assert_eq!(request(&mut b, "storage_cap_confirm", off).await, off_report);
    assert_eq!(request(&mut a, "storage_cap_confirm", enabled).await, enabled_report);
    assert!(request(&mut b, "storage_usage", json!({})).await["limit_mib"].is_null());

    // Seed report history before filling the outstanding preview window.
    let first_report = request(&mut a, "storage_delete_preview", json!({"ids":["missing"]})).await;
    request(&mut a, "storage_delete_confirm", first_report.clone()).await;
    let preview_generation = app.storage.lock().generation();
    let mut open = Vec::new();
    for _ in 0..33 { open.push(request(&mut a, "storage_delete_preview", json!({"ids":["missing"]})).await); }
    assert_eq!(send(&mut b, "storage_delete_confirm", open[0].clone()).await["error"]["msg"], "server.storage.expired");
    for (index, token) in open.iter().enumerate().skip(1) {
        let (current_generation, preview_count) = {
            let state = app.storage.lock();
            let count = open.iter().filter(|preview| {
                let id = preview["preview_id"].as_str().unwrap();
                state.previews.get(id).is_some()
            }).count();
            (state.generation(), count)
        };
        let answer = send(&mut a, "storage_delete_confirm", token.clone()).await;
        assert!(answer["error"].is_null(),
            "storage_delete_confirm for batch preview {} (preview_generation={preview_generation}, current_generation={current_generation}, batch_preview_count={preview_count} before confirm): {answer}",
            index + 1);
    }
    assert_eq!(send(&mut a, "storage_delete_confirm", first_report).await["error"]["msg"], "server.storage.expired");
    assert_eq!(request(&mut a, "storage_delete_confirm", open.last().unwrap().clone()).await["removed"], json!([]));

    let stale = request(&mut a, "storage_cap_preview", json!({"limit_mib":1})).await;
    f.seed(&app, "ordinary", "2026-12-01T00:00:00Z", true);
    assert_eq!(send(&mut b, "storage_cap_confirm", stale).await["error"]["msg"], "server.storage.expired");

    a.close(None).await.unwrap();
    b.close(None).await.unwrap();
    drop((a, b));
    server.abort();
    let _ = server.await;
    drop(app);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if decklight_record::lock_root(f.records()).is_ok() { break; }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }).await.unwrap();
    let scratch = f.config.root.join(".storage-previews/interrupted.manifest");
    fs::write(&scratch, b"abandoned").unwrap();
    let app = f.stage();
    assert!(!scratch.exists());
    let (mut a, _, server) = sockets(&app).await;
    assert_eq!(send(&mut a, "storage_delete_confirm", first).await["error"]["msg"], "server.storage.expired");
    assert_eq!(f.ids(), ["ordinary".into()].into());
    assert!(request(&mut a, "storage_usage", json!({})).await["limit_mib"].is_null());
    server.abort();
}

fn injected(operation: &'static str, path: &Path, run: impl FnOnce()) {
    struct Reset(&'static str, PathBuf);
    impl Drop for Reset {
        fn drop(&mut self) {
            STORAGE_FAULTS.with(|faults| faults.borrow_mut().remove(&(self.0, self.1.clone())));
        }
    }
    let reset = Reset(operation, path.to_owned());
    STORAGE_FAULTS.with(|faults| faults.borrow_mut().insert((operation, path.to_owned())));
    run();
    drop(reset);
}

fn gzip_plain(path: &Path, bytes: &[u8]) {
    use std::io::Write;
    let mut gzip = flate2::write::GzEncoder::new(File::create(path).unwrap(), flate2::Compression::none());
    gzip.write_all(bytes).unwrap();
    gzip.finish().unwrap();
}

fn make_slim(app: &App, path: &Path, ids: &[String], padding: usize) {
    use std::io::Read;
    let name = path.file_name().unwrap().to_str().unwrap();
    let pins = ids.iter().enumerate().map(|(duel, id)| {
        let location = record_path(&app.records.root, id).unwrap();
        let record = load_owned(&location, id).unwrap().unwrap();
        format::RecordPin { id: id.clone(), sha256: sha256(&location).unwrap(), duel,
            messages: record["messages"].as_array().unwrap().len() }
    }).collect::<Vec<_>>();
    let records = format::Records::load(&app.records.root, name, &pins).unwrap();
    let tmp = temp(path.parent().unwrap());
    format::build(path, &tmp, &records).unwrap();
    format::verify_trace(&tmp, path, &records).unwrap();
    if padding > 0 {
        let mut plain = Vec::new();
        decklight_storage::ClosedGzip::open(&tmp).unwrap().read_to_end(&mut plain).unwrap();
        plain.extend(serde_json::to_vec(&json!({"ev": "test_padding", "data": "x".repeat(padding)})).unwrap());
        plain.push(b'\n');
        gzip_plain(&tmp, &plain);
    }
    durable_rename(&tmp, path).unwrap();
}

fn loaded_full(app: &App, path: &Path, session: &str, ids: &[String]) {
    let records = expected(app, path, &read_journal(path).unwrap()).unwrap();
    assert_eq!(records.len(), ids.len());
    for (mut record, id) in records.into_iter().zip(ids) {
        decklight_analysis::complete_v2(&mut record, app.analysis_ctx()).unwrap();
        let location = record_path(&app.records.root, id).unwrap();
        app.storage.lock().save(app, &record, &location, false).unwrap();
    }
    app.storage.lock().write_marker(path, session, Settlement::Recovered, ids.to_vec()).unwrap();
}

fn retry_recovery_cases() {
    let f = Fixture::new();
    let app = f.app();
    let (full, session, ids) = settled_full(&app, &[0]);
    drop(app);
    let marker = State::marker_path(&full, &session);
    let expect_missing = || {
        let app = f.app();
        assert!(f.ids().is_empty());
        assert!(!marker.exists());
        assert!(storage(&app, "storage_usage", json!({}))["notices"].as_array().unwrap().iter()
            .any(|notice| notice["msg"] == "server.storage.check_log"));
    };
    injected("marker_read", &marker, expect_missing);
    injected("trash_list", &f.records().join("trash"), expect_missing);
    injected("save", &f.path(&ids[0]), expect_missing);
    injected("index", f.records(), || {
        let app = f.app();
        assert!(dispatch(&app, "storage_usage", &json!({})).is_err());
        assert!(!marker.exists());
    });

    let wrong = f.mock_record(&ids[0], "2026-11-09T10:00:00Z", false);
    decklight_record::save_gz(&wrong, &f.path(&ids[0])).unwrap();
    let app = f.app();
    assert!(!marker.exists());
    assert_eq!(load_owned(&f.path(&ids[0]), &ids[0]).unwrap(), Some(wrong));
    let protected = preview(&app, &[&session], "logs");
    assert_eq!(protected["count"], 0);
    drop(app);
    fs::remove_file(f.path(&ids[0])).unwrap();
    let app = f.stage();
    assert_eq!(f.ids(), [ids[0].clone()].into());
    assert!(marker.is_file());

    // A full log whose marker was lost can restore the one deleted duel once.
    let removal = preview(&app, &[&ids[0]], "games");
    assert_eq!(storage(&app, "storage_delete_confirm", removal)["removed"], json!(ids));
    drop(app);
    f.drop_index();
    for _ in 0..2 {
        let app = f.app();
        let no = AtomicBool::new(false);
        let games = crate::ask::games::list(&app, &json!({}), &no).unwrap();
        assert_eq!(games["total"], 0);
        assert!(f.ids().is_empty());
        assert!(crate::ask::replay::replay(&app, &json!({"record":ids[0]}), &no).is_err());
        assert!(marker.is_file() && full.is_file());
    }
    fs::remove_file(&marker).unwrap();
    let app = f.app();
    assert_eq!(f.ids(), [ids[0].clone()].into());
    assert!(storage(&app, "storage_usage", json!({}))["notices"].as_array().unwrap().iter()
        .any(|notice| notice["msg"] == "server.storage.recovered" && notice["ids"] == json!(ids)));
    drop(app);
    let app = f.app();
    assert!(storage(&app, "storage_usage", json!({}))["notices"].as_array().unwrap().iter()
        .all(|notice| notice["msg"] != "server.storage.recovered"));

    make_slim(&app, &full, &ids, 0);
    fs::remove_file(&marker).unwrap();
    fs::remove_file(f.path(&ids[0])).unwrap();
    drop(app);
    let app = f.app();
    assert!(!marker.exists());
    let detail = storage(&app, "storage_journal", json!({"id": session}));
    assert_eq!(detail["slim"], true);
    assert_eq!(detail["settled"], false);
    assert_eq!(detail["duels"][0]["notice"]["msg"], "server.storage.payload_missing");
    assert!(!f.path(&ids[0]).exists());
}

fn unlink_and_interruption_cases() {
    let f = Fixture::new();
    let app = f.app();
    let (path, session, ids) = settled_full(&app, &[0]);
    loaded_full(&app, &path, &session, &ids);
    make_slim(&app, &path, &ids, 0);
    let saved = f.path(&ids[0]);

    injected("unlink", &saved, || {
        let p = preview(&app, &[&ids[0]], "games");
        let report = storage(&app, "storage_delete_confirm", p);
        assert_eq!(report["reclaimed_bytes"], 0);
        assert_eq!(report["skipped"][0]["id"], ids[0]);
        assert!(saved.exists() && f.ids().contains(&ids[0]));
    });
    injected("index_remove", &saved, || {
        let p = preview(&app, &[&ids[0]], "games");
        let report = storage(&app, "storage_delete_confirm", p);
        assert_eq!(report["removed"], json!(ids));
        assert!(!saved.exists() && f.ids().is_empty());
        assert_eq!(report["skipped"][0]["id"], ids[0]);
    });
    let replacement = f.path("replacement");
    f.seed(&app, "replacement", "", false);
    let mut record = f.mock_record("replacement", "", false);
    gzip_plain(&replacement, &serde_json::to_vec(&record).unwrap());
    let metadata = fs::metadata(&replacement).unwrap();
    let review = preview(&app, &["replacement"], "games");
    record["result"]["winner"] = json!(1);
    gzip_plain(&replacement, &serde_json::to_vec(&record).unwrap());
    File::options().write(true).open(&replacement).unwrap()
        .set_times(fs::FileTimes::new().set_modified(metadata.modified().unwrap())).unwrap();
    let replacement_bytes = fs::read(&replacement).unwrap();
    assert_eq!(replacement_bytes.len() as u64, metadata.len());
    assert_eq!(fs::metadata(&replacement).unwrap().modified().unwrap(), metadata.modified().unwrap());
    let log_bytes = fs::read(&path).unwrap();
    let marker = State::marker_path(&path, &session);
    let flagged = Settings { deleting: true, ..Settings::default() };
    let state_name = f.records().join("state.json");
    drop(app);
    write_settings(f.records(), "state.json", &flagged).unwrap();
    let app = f.app();
    let usage = storage(&app, "storage_usage", json!({}));
    assert!(usage["notices"].as_array().unwrap().iter().any(|v| v["msg"] == "server.storage.interrupted"));
    assert_eq!(fs::read(&path).unwrap(), log_bytes);
    assert_eq!(fs::read(&replacement).unwrap(), replacement_bytes);
    assert!(dispatch(&app, "storage_delete_confirm", &review).unwrap_err().contains("expired"));
    assert!(marker.exists());
    assert!(!read_settings(&state_name).unwrap().unwrap().deleting);
    assert_eq!(storage(&app, "storage_journal", json!({"id": session}))["retention"]["msg"], "server.storage.orphan");
    let p = preview(&app, &[&session], "logs");
    injected("unlink", &marker, || {
        let report = storage(&app, "storage_delete_confirm", p);
        assert_eq!(report["journal_removals"], json!([session]));
        assert_eq!(report["reclaimed_bytes"], log_bytes.len());
        assert!(!path.exists() && marker.exists());
    });
    drop(app);
    let app = f.app();
    assert!(storage(&app, "storage_usage", json!({}))["notices"].as_array().unwrap().iter()
        .all(|notice| notice["msg"] != "server.storage.interrupted"));
    assert_eq!(f.ids(), ["replacement".into()].into());
    assert_eq!(fs::read(&replacement).unwrap(), replacement_bytes);
    assert!(!path.exists() && marker.exists());
}

fn retention_cases() {
    let f = Fixture::new();
    let app = f.app();
    let (full, full_session, full_ids) = settled_full(&app, &[0]);
    loaded_full(&app, &full, &full_session, &full_ids);
    let (slim, slim_session, slim_ids) = settled_full(&app, &[1]);
    loaded_full(&app, &slim, &slim_session, &slim_ids);
    make_slim(&app, &slim, &slim_ids, 0);
    retain(&full, &full_session, "verification_failed").unwrap();
    drop(app);
    for _ in 0..2 {
        injected("journal_sync", &f.records().join("journals"), || {
            let app = f.app();
            let usage = storage(&app, "storage_usage", json!({}));
            assert_eq!(usage["notices"].as_array().unwrap().iter().filter(|n| n["msg"] == "server.storage.check_log").count(), 2);
            assert_eq!(preview(&app, &[&full_session, &slim_session], "logs")["count"], 0);
            assert_eq!(preview(&app, &[&full_ids[0], &slim_ids[0]], "games")["count"], 0);
        });
    }
    let app = f.app();
    assert_eq!(preview(&app, &[&full_session, &slim_session], "logs")["count"], 2);
    let get_reason = || storage(&app, "storage_journal", json!({"id": full_session}))["retention"]["msg"].clone();
    assert_eq!(get_reason(), "server.storage.verify_failed");
    fs::remove_file(full.with_file_name(format!("{full_session}.retention"))).unwrap();
    assert_eq!(get_reason(), "server.storage.full_unknown");
}

async fn changed_file_and_log() {
    let f = Fixture::new();
    let app = f.app();
    let (path, session, ids) = settled_full(&app, &[0]);
    loaded_full(&app, &path, &session, &ids);
    let (mut a, mut b, server) = sockets(&app).await;
    let reviewed = request(&mut a, "storage_delete_preview", json!({"ids":ids})).await;
    make_slim(&app, &path, &ids, 0);
    let report = request(&mut b, "storage_delete_confirm", reviewed).await;
    assert_eq!(report["skipped"][0]["reason"]["msg"], "server.storage.log_changed");
    assert_eq!(report["reclaimed_bytes"], 0);
    assert_eq!(f.ids(), [ids[0].clone()].into());

    let name = "replacement";
    f.seed(&app, name, "2026-10-01T00:00:00Z", false);
    let p = f.path(name);
    let record = f.mock_record(name, "2026-10-01T00:00:00Z", false);
    let serial = serde_json::to_vec(&record).unwrap();
    gzip_plain(&p, &serial);
    let meta = fs::metadata(&p).unwrap();
    let reviewed = request(&mut a, "storage_delete_preview", json!({"ids":[name]})).await;
    let mut changed = record;
    changed["result"]["winner"] = json!(1);
    gzip_plain(&p, &serde_json::to_vec(&changed).unwrap());
    File::options().write(true).open(&p).unwrap().set_times(fs::FileTimes::new().set_modified(meta.modified().unwrap())).unwrap();
    assert_eq!(fs::metadata(&p).unwrap().len(), meta.len());
    assert_eq!(fs::metadata(&p).unwrap().modified().unwrap(), meta.modified().unwrap());
    let report = request(&mut b, "storage_delete_confirm", reviewed).await;
    assert_eq!(report["skipped"][0]["reason"]["msg"], "server.storage.file_changed");
    assert_eq!(report["reclaimed_bytes"], 0);
    assert!(p.exists() && f.ids().contains(name));
    server.abort();
}

async fn cap_remeasure_case(first_needed: bool) {
    let f = Fixture::new();
    let app = f.app();
    let (path, session, ids) = settled_full(&app, &[0]);
    loaded_full(&app, &path, &session, &ids);
    make_slim(&app, &path, &ids, 800_000);
    let amount = if first_needed { 590_000 } else { 390_000 };
    for (id, date) in [("older", "2026-10-01T00:00:00Z"), ("newer", "2026-10-02T00:00:00Z")] {
        f.seed(&app, id, date, false);
        let mut record = f.mock_record(id, date, false);
        record["test_padding"] = json!("x".repeat(amount));
        gzip_plain(&f.path(id), &serde_json::to_vec(&record).unwrap());
    }
    let (mut a, mut b, server) = sockets(&app).await;
    if first_needed {
        let initial = request(&mut a, "storage_cap_preview", json!({"limit_mib": 3})).await;
        request(&mut a, "storage_cap_confirm", initial).await;
    }
    let cap = request(&mut a, "storage_cap_preview", json!({"limit_mib":1})).await;
    assert_eq!(cap["count"], 2);
    let delete = request(&mut b, "storage_delete_preview", json!({"kind":"logs", "ids":[session]})).await;
    let removed = request(&mut b, "storage_delete_confirm", delete).await;
    assert_eq!(removed["removed"], json!([session]));
    let first_bytes = fs::metadata(f.path("older")).unwrap().len();
    let result = request(&mut a, "storage_cap_confirm", cap).await;
    assert_eq!(result["notice"]["msg"], "server.storage.cap_stopped");
    assert_eq!(result["kept"], if first_needed { 1 } else { 2 });
    assert_eq!(result["reclaimed_bytes"], if first_needed { first_bytes } else { 0 });
    assert_eq!(f.path("older").exists(), !first_needed);
    assert_eq!(f.ids().contains("older"), !first_needed);
    assert!(f.path("newer").is_file() && f.path(&ids[0]).is_file());
    assert_eq!(request(&mut a, "storage_usage", json!({})).await["limit_mib"], 1);
    server.abort();
}

async fn bounded_asset_manifests() {
    let f = Fixture::new();
    TEST_REVIEW_BYTES.with(|size| size.set(Some(2300)));
    let app = f.app();
    TEST_REVIEW_BYTES.with(|size| size.set(None));
    for i in 0..12 {
        f.seed(&app, &format!("game-{i}"), "2026-10-01T00:00:00Z", false);
    }
    let (mut a, mut b, server) = sockets(&app).await;
    assert_eq!(send(&mut a, "storage_delete_preview", json!({"filter":"all"})).await["error"]["msg"], "server.storage.select_fewer");
    let small = f.pics().join("small");
    let scratch = f.config.root.join(".storage-previews");
    for i in 0..30 { fs::write(small.join(format!("{i}.jpg")), b"pic").unwrap(); }
    assert_eq!(send(&mut a, "storage_delete_preview", json!({"kind":"art"})).await["error"]["msg"], "server.storage.select_assets");
    assert_eq!(fs::read_dir(&small).unwrap().count(), 30);
    assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
    for i in 8..30 { fs::remove_file(small.join(format!("{i}.jpg"))).unwrap(); }
    let art = request(&mut a, "storage_delete_preview", json!({"kind":"art"})).await;
    assert_eq!(art["count"], 8);
    assert_eq!(fs::read_dir(&scratch).unwrap().count(), 1);
    assert_eq!(send(&mut b, "storage_delete_preview", json!({"kind":"art"})).await["error"]["msg"], "server.storage.too_many");
    assert_eq!(fs::read_dir(&scratch).unwrap().count(), 1);
    assert_eq!(request(&mut a, "storage_preview_dismiss", art).await["dismissed"], true);
    assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
    let art = request(&mut a, "storage_delete_preview", json!({"kind":"art"})).await;
    fs::write(small.join("0.jpg"), b"new").unwrap();
    fs::write(small.join("50.jpg"), b"added").unwrap();
    let result = request(&mut b, "storage_delete_confirm", art.clone()).await;
    assert_eq!(result["removed_count"], 7);
    assert_eq!(result["reclaimed_bytes"], 21);
    assert_eq!(result["kept_changed_or_new"], 2);
    assert_eq!(request(&mut a, "storage_delete_confirm", art).await, result);
    assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);

    app.storage.lock().previews = Reviews::new(DEFAULT_REVIEW_BYTES);
    let oldest = request(&mut a, "storage_delete_preview", json!({"kind":"art"})).await;
    for _ in 0..32 { request(&mut a, "storage_delete_preview", json!({"ids":["missing"]})).await; }
    assert_eq!(send(&mut a, "storage_delete_confirm", oldest).await["error"]["msg"], "server.storage.expired");
    assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
    server.abort();
}

fn lan_move_failures() {
    let f = Fixture::new();
    let app = f.app();
    let rooms = f.records().join("rooms");
    create_dir(&rooms).unwrap();
    for id in ["interrupted", "conflict"] {
        decklight_record::save_gz(&f.mock_record(id, "2026-11-03T00:00:00Z", true), &record_path(&rooms, id).unwrap()).unwrap();
        fs::write(rooms.join(format!("{id}.review.json")), b"nested").unwrap();
    }
    fs::write(f.records().join("conflict.review.json"), b"active").unwrap();
    let restore = storage(&app, "storage_lan_restore_preview", json!({"ids":["conflict"]}));
    let report = storage(&app, "storage_lan_restore_confirm", restore);
    assert_eq!(report["moves"][0]["record"], "kept");
    assert_eq!(report["moves"][0]["review"], "conflict");
    assert_eq!(fs::read(f.records().join("conflict.review.json")).unwrap(), b"active");
    assert_eq!(fs::read(rooms.join("conflict.review.json")).unwrap(), b"nested");

    let restore = storage(&app, "storage_lan_restore_preview", json!({"ids":["interrupted"]}));
    let review = rooms.join("interrupted.review.json");
    injected("review_move", &review, || {
        injected("index", f.records(), || {
            let report = storage(&app, "storage_lan_restore_confirm", restore);
            assert_eq!(report["moves"][0]["record"], "moved");
            assert_eq!(report["moves"][0]["review"], "failed");
            assert!(f.path("interrupted").is_file() && f.ids().is_empty());
            assert_eq!(fs::read(&review).unwrap(), b"nested");
        });
    });
    drop(app);
    f.drop_index();
    for _ in 0..2 {
        let app = f.stage();
        assert_eq!(f.ids(), ["interrupted".into()].into());
        let usage = storage(&app, "storage_usage", json!({}));
        assert_eq!(usage["analysis"]["bytes"], 18);
        assert_eq!(usage["lan"]["count"], 1);
    }
}

fn state_io_case() {
    let f = Fixture::new();
    let app = f.app();
    assert!(storage(&app, "storage_usage", json!({}))["limit_mib"].is_null());
    let state = Settings { limit_mib: Some(1), ..Settings::default() };
    f.seed(&app, "old", "2026-10-01T00:00:00Z", false);
    let path = f.path("old");
    let mut record = load_owned(&path, "old").unwrap().unwrap();
    record["padding"] = json!("x".repeat(1200000));
    gzip_plain(&path, &serde_json::to_vec(&record).unwrap());
    drop(app);
    write_settings(f.records(), "state.json", &state).unwrap();
    let backup = f.records().join("state.json.bak");
    if backup.is_file() { fs::remove_file(&backup).unwrap(); }
    fs::create_dir(&backup).unwrap();
    let primary = fs::read(f.records().join("state.json")).unwrap();
    let app = f.app();
    assert_eq!(storage(&app, "storage_usage", json!({}))["suspended"], true);
    f.seed(&app, "ordinary", "2026-11-01T00:00:00Z", true);
    assert_eq!(f.ids(), ["old".into(), "ordinary".into()].into());
    assert_eq!(fs::read(f.records().join("state.json")).unwrap(), primary);
    assert!(backup.is_dir());
}

fn publication_cases() {
    let f = Fixture::new();
    let app = f.app();
    let journal_dir = f.records().join("journals");
    injected("capture_sync", &journal_dir, || {
        let head = HeadInfo {
            role: "guest".into(), server: "local".into(), gameid: 1, pro_version: 0x1354,
            client_version: [41, 0, 11, 0], name: "Fixture".into(), main: vec![], extra: vec![], side: vec![],
            deck_name: "Synthetic deck".into(), backend: json!({}), started_at: "2026-11-01T10:00:00Z".into(),
        };
        assert!(Journal::create(f.records(), &head).err().unwrap().contains("injected capture_sync"));
    });
    let mut failed_capture = synthetic_journal(&app, &[]);
    let path = failed_capture.path().to_owned();
    injected("capture_finish", &path, || {
        assert!(failed_capture.finish().unwrap_err().contains("injected capture_finish"));
    });
    drop(failed_capture);
    let mut failed_handoff = synthetic_journal(&app, &[]);
    failed_handoff.finish().unwrap();
    let path = failed_handoff.path().to_owned();
    let session = failed_handoff.session().to_owned();
    injected("verification_handoff", &path, || {
        assert!(crate::room::handoff_capture(app.clone(), failed_handoff).unwrap_err().to_string().contains("injected verification_handoff"));
        assert!(format::inspect_slim(&path).unwrap().is_none());
        assert!(!State::marker_path(&path, &session).exists());
        assert_eq!(storage(&app, "storage_journal", json!({"id":session}))["retention"]["msg"], "server.storage.verify_failed");
    });

    let mut survivors = Vec::new();
    for (winner, corrupt) in [(0, true), (1, false)] {
        let (path, session, ids) = settled_full(&app, &[winner]);
        let mut record = expected(&app, &path, &read_journal(&path).unwrap()).unwrap().remove(0);
        decklight_analysis::complete_v2(&mut record, app.analysis_ctx()).unwrap();
        if corrupt { record["app"] = json!("different/1"); }
        let location = f.path(&ids[0]);
        app.storage.lock().save(&app, &record, &location, false).unwrap();
        let mut plain = Vec::new();
        decklight_storage::ClosedGzip::open(&path).unwrap().read_to_end(&mut plain).unwrap();
        for row in [
            json!({"ev":"saved","duel":0,"id":ids[0],"sha256":sha256(&location).unwrap()}),
            json!({"ev":"match_over","duel":0,"cause":"score"}),
            json!({"ev":"chat","text":"x".repeat(30_000)}),
        ] {
            serde_json::to_writer(&mut plain, &row).unwrap();
            plain.push(b'\n');
        }
        gzip_plain(&path, &plain);
        if corrupt {
            settle_closed(&app, &path, &session).unwrap();
            assert_eq!(storage(&app, "storage_journal", json!({"id":session}))["retention"]["msg"], "server.storage.verify_failed");
            assert!(format::inspect_slim(&path).unwrap().is_none());
        } else {
            injected("slim_publish_sync", &path, || {
                assert!(settle_closed(&app, &path, &session).is_err());
                assert!(format::inspect_slim(&path).unwrap().is_some());
                assert_eq!(preview(&app, &[&session], "logs")["count"], 0);
                assert_eq!(preview(&app, &[&ids[0]], "games")["count"], 0);
            });
        }
        let marker = Marker::read(&State::marker_path(&path, &session), &session).unwrap().unwrap();
        assert_eq!(marker.reason, Settlement::Clean);
        survivors.push((path, session, ids[0].clone(), !corrupt));
    }
    drop(app);
    for _ in 0..2 {
        injected("journal_sync", &journal_dir, || {
            let app = f.stage();
            for (_, session, id, is_slim) in &survivors {
                assert_eq!(storage(&app, "storage_journal", json!({"id":session}))["slim"], *is_slim);
                assert_eq!(preview(&app, &[session], "logs")["count"], 0);
                assert_eq!(preview(&app, &[id], "games")["count"], 0);
            }
        });
    }
    let app = f.stage();
    for (_, session, id, _) in &survivors {
        assert_eq!(preview(&app, &[session], "logs")["count"], 1);
        assert_eq!(preview(&app, &[id], "games")["count"], 1);
    }
}

async fn deferred_eviction() {
    let f = Fixture::new();
    let app = f.app();
    let cap = storage(&app, "storage_cap_preview", json!({"limit_mib":1}));
    storage(&app, "storage_cap_confirm", cap);
    let (old_log, old_session, old) = settled_full(&app, &[0]);
    loaded_full(&app, &old_log, &old_session, &old);
    make_slim(&app, &old_log, &old, 810_000);
    let (full, full_session, rebuilt) = settled_full(&app, &[1]);
    loaded_full(&app, &full, &full_session, &rebuilt);
    let deletion = preview(&app, &[&rebuilt[0]], "games");
    assert_eq!(storage(&app, "storage_delete_confirm", deletion)["removed"], json!(rebuilt));
    let (_, _, recovered) = settled_full(&app, &[2]);

    for (id, date) in [("starred", "2026-10-01T00:00:00Z"), ("later", "2026-12-01T00:00:00Z")] {
        let mut record = f.mock_record(id, date, false);
        record["test_padding"] = json!("x".repeat(160_000));
        f.seed(&app, id, date, false);
        gzip_plain(&f.path(id), &serde_json::to_vec(&record).unwrap());
    }
    storage(&app, "game_keep", json!({"id":"starred","keep":true}));
    let (mut a, mut b, server) = sockets(&app).await;
    let review = request(&mut a, "storage_rebuild_preview", json!({"ids":[full_session]})).await;
    let expected = review["projected_usage_bytes"].clone();
    let report = request(&mut b, "storage_rebuild_confirm", review).await;
    assert_eq!(report["rebuilt"], json!(rebuilt));
    assert!(report["removed"].as_array().unwrap().is_empty());
    assert!(report["over_limit_bytes"].as_u64().unwrap() > 0);
    assert_eq!(report["usage_bytes"], expected);
    a.close(None).await.unwrap();
    b.close(None).await.unwrap();
    drop((a, b));
    server.abort();
    let _ = server.await;
    drop(app);
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if decklight_record::lock_root(f.records()).is_ok() { break; }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }).await.unwrap();
    let app = f.stage();
    assert_eq!(f.ids(), [old[0].clone(), rebuilt[0].clone(), recovered[0].clone(), "starred".into(), "later".into()].into());
    let before = storage(&app, "storage_usage", json!({}));
    assert!(before["over_limit_bytes"].as_u64().unwrap() > 0);
    assert!(before["notices"].as_array().unwrap().iter().any(|entry| entry["msg"] == "server.storage.recovered"));
    let removed = fs::metadata(&old_log).unwrap().len() + fs::metadata(f.path(&old[0])).unwrap().len();
    f.seed(&app, "ordinary", "2026-12-02T00:00:00Z", true);
    let result = storage(&app, "storage_usage", json!({}));
    assert_eq!(result["over_limit_bytes"], 0);
    let report = &result["last_report"];
    assert_eq!(report["removed"], json!(old));
    assert_eq!(report["journal_removals"], json!([old_session]));
    assert_eq!(report["notice"]["msg"], "server.storage.cap_stopped");
    assert_eq!(report["kept"], 4);
    assert!(report["reclaimed_bytes"].as_u64().unwrap() >= removed);
    assert!(full.is_file() && !old_log.exists());
    assert_eq!(f.ids(), [rebuilt[0].clone(), recovered[0].clone(), "starred".into(), "later".into(), "ordinary".into()].into());
}

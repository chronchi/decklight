//! `decklight-serve`: the web client's server (A2c).

use std::path::PathBuf;
use std::sync::Arc;

use decklight_server::{Config, Startup, run, run_staged};

fn die(msg: &str) -> ! {
    eprintln!("decklight-serve: {msg}");
    std::process::exit(2);
}

#[tokio::main]
async fn main() {
    let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut c = Config::defaults(&root);
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut decks: Vec<PathBuf> = Vec::new();
    let mut staged = false;
    let mut stage_delay: Option<String> = None;
    let mut i = 0usize;
    while i < argv.len() {
        let a = argv[i].clone();
        i += 1;
        let mut val = || {
            let v = argv.get(i).cloned().unwrap_or_else(|| die(&format!("{a} needs a value")));
            i += 1;
            v
        };
        match a.as_str() {
            "--port" => c.port = val().parse().unwrap_or_else(|_| die("--port")),
            "--token" => c.token = val(),
            "--web-dir" => c.web_dir = PathBuf::from(val()),
            "--decks-dir" => decks.push(PathBuf::from(val())),
            "--onnx" => c.onnx_dir = PathBuf::from(val()),
            "--records" => c.records_dir = PathBuf::from(val()),
            "--pics-dir" => c.pics_dir = PathBuf::from(val()),
            "--ask-dir" => c.ask_dir = PathBuf::from(val()),
            "--fixed-seed" => c.fixed_seed = Some(val().parse().unwrap_or_else(|_| die("--fixed-seed"))),
            "--test-opponent" => c.test_opponent = Some(val()),
            "--default-opponent" => c.default_opponent = val(),
            "--ort-threads" => c.ort_threads = val().parse().unwrap_or_else(|_| die("--ort-threads")),
            "--replay-threads" => c.replay_threads = val().parse().unwrap_or_else(|_| die("--replay-threads")),
            "--s1-table" => c.s1_table = Some(PathBuf::from(val())),
            "--opp-deck-prior" => c.opp_prior = Some(val()),
            "--belief-timeout" => c.belief_timeout = val().parse().unwrap_or_else(|_| die("--belief-timeout")),
            "--belief-stop-first-fail" => {
                c.belief_stop_first_fail = val().parse::<i64>().unwrap_or_else(|_| die("--belief-stop-first-fail")) != 0
            }
            "--search-budget" => {
                c.product_budget_s = val().parse().unwrap_or_else(|_| die("--search-budget"))
            }
            "--packs-dir" => c.packs_dir = PathBuf::from(val()),
            // The release ships stock card data only: never read `config/app/pack_source.json` or mount a pack.
            "--stock-cards" => c.stock_cards = true,
            "--root" => c.root = PathBuf::from(val()),
            // The Android app reads the engine's scripts from `CardScripts.pack` (its directory is replaced at the
            // Bot stage); this switch lets the laptop compare transcripts against that source.
            "--scripts-pack" => c.scripts_prefer_pack = true,
            // Staged startup (the app's own order): Library, then cards, then the bot, off the request path.
            "--staged" => staged = true,
            "--stage-delay" => stage_delay = Some(val()),
            "--help" | "-h" => {
                println!(
                    "decklight-serve [--port N] [--token T] [--web-dir D] [--decks-dir D]... \
                     [--onnx D] [--records D] [--pics-dir D] [--ask-dir D] [--fixed-seed N] [--test-opponent stream] \
                     [--replay-threads N] [--ort-threads N] [--s1-table P] [--opp-deck-prior DIR[,DIR]] \
                     [--belief-timeout S] [--belief-stop-first-fail 0|1] [--search-budget S] [--packs-dir D] \
                     [--stock-cards] [--scripts-pack] [--staged] [--stage-delay cards:1,bot:5]"
                );
                return;
            }
            _ => die(&format!("unknown argument {a}")),
        }
    }
    if !decks.is_empty() {
        c.decks_dirs = Some(decks);
    }
    if staged {
        let startup = Arc::new(Startup::new(true));
        if let Err(e) = run_staged(c, startup, stage_delay).await {
            eprintln!("ALERT decklight-serve: {e}");
            std::process::exit(1);
        }
        return;
    }
    if stage_delay.is_some() {
        die("--stage-delay only works with --staged");
    }
    if let Err(e) = run(c).await {
        eprintln!("ALERT decklight-serve: {e}");
        std::process::exit(1);
    }
}
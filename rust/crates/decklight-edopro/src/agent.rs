//! Agents for the network host and client.
//!
//! `StreamBot` is the deterministic test player of `src/decklight/edopro/bot.py` (and `scripts/app/play_dump.py`):
//! option = splitmix64 stream % number of options, RPS = 1 + stream % 3. The same stream on both ends lets a Python
//! and a Rust process play the same game, which is what the parity gates compare.
//!
//! The trait's second half is for a *product* seat (the shared-engine plan, step 4): the bot that plays the app's
//! search inside a room. It sees the live duel exactly as `product_games` does (the env, its seat's decision
//! observation) and its seat's stream (the core messages the host filters for it), never the full duel. A host
//! calls `begin` once per duel and `stepped` after every seat's step, so an agent can keep the journals and the
//! honest tracker of the search in step with the room.

use ygoenv_sys::{DuelConfig, Env, Obs};

/// One seat's decision policy, independent of where the options come from (host env or received select message).
pub trait Agent: Send {
    /// Index into the `n_options` legal options of the pending decision.
    fn act(&mut self, n_options: usize) -> usize;
    /// Rock/paper/scissors throw (1 scissors / 2 rock / 3 paper).
    fn rps(&mut self) -> u8;
    /// Turn-order choice after winning RPS (the host's `bot_second` overrides this for a bot seat).
    fn go_first(&mut self) -> bool {
        true
    }

    /// A duel starts: `config` is the host's deal (both mains in the core's order, already shuffled by the
    /// deal seed), `me` this seat's engine seat (0 is the first player), `own_main`/`own_extra` its decklist in
    /// `.ydk` order. A plain agent ignores it.
    fn begin(
        &mut self,
        _config: &DuelConfig,
        _me: u8,
        _own_main: &[u32],
        _own_extra: &[u32],
    ) -> Result<(), String> {
        Ok(())
    }

    /// One core message on this seat's way: the `STOC_GAME_MSG` payload the host filtered for its seat (the
    /// bytes a room client receives), in order and before the seat's next decision. The host's own
    /// `MSG_START` and pre-duel Extra refreshes are not core messages and never come through here.
    fn seat_msg(&mut self, _payload: &[u8]) -> Result<(), String> {
        Ok(())
    }

    /// The pending decision, with the live env and this seat's observation. `Ok(None)` = answer through
    /// `act(n)`; `Ok(Some(i))` = the seat's own choice, an index in `0..n`.
    fn decide(&mut self, _env: &Env<'_>, _obs: &Obs, _me: u8) -> Result<Option<usize>, String> {
        Ok(None)
    }

    /// A choice was applied to the env (by either seat), right after its step; `obs_before` is that
    /// decision's observation and `choice` its option index.
    fn stepped(
        &mut self,
        _env: &Env<'_>,
        _obs_before: &Obs,
        _me: u8,
        _choice: usize,
    ) -> Result<(), String> {
        Ok(())
    }

    /// The duel is over (`winner` is an engine seat, `None` = unknown).
    fn end(&mut self, _winner: Option<i32>) -> Result<(), String> {
        Ok(())
    }
}

/// A seat that plays from the received stream alone: a joined room's product seat (shared-engine plan step 4
/// B2). The client owns a `decklight_view::StreamObs` (the policy's input from the packets, byte-equal to
/// Python's `StreamView`) and hands it to the agent; there is no local env, so nothing named `Env` appears here.
///
/// The order the client promises: `begin` at `MSG_START` (before any duel message), then for every
/// `STOC_GAME_MSG` payload `msg` then `fed` (the view has folded it in), the auto-settled singleton responses
/// through `sent`, and per decision `decide` → `take` → `chose` (with the response when the decision
/// completes) → `sent`.
pub trait StreamAgent: Send {
    /// The room's rules (`STOC_JOIN_GAME`), before any `begin`: the duel flags, hand size and draw count that
    /// `MSG_START` does not carry.
    fn room(&mut self, _info: &crate::protocol::HostInfo) -> Result<(), String> {
        Ok(())
    }

    /// A duel starts: this seat's engine seat and its `.ydk` lists; `start` is the `MSG_START` payload (the
    /// opponent's public pile sizes live there).
    fn begin(&mut self, _seat: u8, _main: &[u32], _extra: &[u32], _start: &[u8]) -> Result<(), String> {
        Ok(())
    }

    /// One received `STOC_GAME_MSG` payload, before the view folds it in.
    fn msg(&mut self, _payload: &[u8]) -> Result<(), String> {
        Ok(())
    }

    /// The message was folded into the view (its history rows and hand memory are updated).
    fn fed(&mut self, _payload: &[u8], _view: &decklight_view::StreamObs<'_>) -> Result<(), String> {
        Ok(())
    }

    /// The pending decision: return an index in `0..view.n_opts()`.
    fn decide(&mut self, _view: &decklight_view::StreamObs<'_>) -> Result<usize, String> {
        Ok(0)
    }

    /// The pick was taken (`response` is the core response when the decision completed, `None` for a further
    /// step of a multi-card selection).
    fn chose(
        &mut self,
        _view: &decklight_view::StreamObs<'_>,
        _choice: usize,
        _response: Option<&[u8]>,
    ) -> Result<(), String> {
        Ok(())
    }

    /// The server reported this seat's own clock (`STOC_TIME_LIMIT`, seconds left), before it waits for an answer.
    fn clock(&mut self, _secs_left: u16) -> Result<(), String> {
        Ok(())
    }

    /// One response was sent to the server (an auto-settled singleton or a taken decision's).
    fn sent(&mut self, _response: &[u8]) -> Result<(), String> {
        Ok(())
    }

    /// The duel is over: `winner` is the core's winner seat, `reason` `MSG_WIN`'s reason byte.
    fn end(&mut self, _winner: Option<i32>, _reason: Option<u8>) -> Result<(), String> {
        Ok(())
    }
}

/// `bot.StreamBot`: splitmix64 stream, byte-identical to the Python and `scripts/app/play_dump.py` streams.
#[derive(Clone, Debug)]
pub struct StreamBot {
    state: u64,
}

impl StreamBot {
    pub fn new(seed: u64) -> StreamBot {
        StreamBot { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl Agent for StreamBot {
    fn act(&mut self, n_options: usize) -> usize {
        if n_options == 0 {
            return 0;
        }
        (self.next_u64() % n_options as u64) as usize
    }

    fn rps(&mut self) -> u8 {
        1 + (self.next_u64() % 3) as u8
    }
}

/// A uniform-ish random legal player (xorshift64*); not used by the parity gates, which need `StreamBot`.
#[derive(Clone, Debug)]
pub struct RandomAgent {
    state: u64,
}

impl RandomAgent {
    pub fn new(seed: u64) -> RandomAgent {
        RandomAgent { state: seed | 1 }
    }

    pub fn from_time() -> RandomAgent {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        RandomAgent::new(ns ^ (std::process::id() as u64).rotate_left(32))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

impl Agent for RandomAgent {
    fn act(&mut self, n_options: usize) -> usize {
        if n_options == 0 {
            return 0;
        }
        (self.next_u64() % n_options as u64) as usize
    }

    fn rps(&mut self) -> u8 {
        1 + (self.next_u64() % 3) as u8
    }

    fn go_first(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streambot_matches_the_python_stream() {
        // bot.StreamBot(0)._next() sequence (splitmix64 with the golden increment).
        let mut b = StreamBot::new(0);
        assert_eq!(b.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(b.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(b.next_u64(), 0x06C4_5D18_8009_454F);
    }

    #[test]
    fn act_and_rps_are_in_range() {
        let mut b = StreamBot::new(7);
        for n in 1..=64 {
            for _ in 0..20 {
                assert!(b.act(n) < n);
                assert!((1..=3).contains(&b.rps()));
            }
        }
    }
}

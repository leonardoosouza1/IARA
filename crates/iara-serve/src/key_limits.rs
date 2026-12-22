//! Limits per client identity, shared by the token and the BRASA servers.
//!
//! A request's own grammar budget (see `GrammarBudget` in the token server) bounds one answer,
//! but every new request starts with a fresh one. These limits bound what one identity gets
//! across requests: answers in progress at once, and grammar time (wall clock on the engine
//! thread) per time window.
//!
//! Two ledgers hold every request (each with its own limits):
//! - the server-wide one, keyed by how the request was admitted (the `Authorization` key the
//!   server checked, or the local machine when the server has no key). The servers hold one key,
//!   so this ledger bounds every client together;
//! - the per-address one, keyed by the peer's IP address (an IPv6 address by its /64 prefix), so
//!   one client that spends its share does not refuse the others. Local peers (loopback) are
//!   one machine: they are counted by the server-wide ledger only. Its table is bounded
//!   ([`MAX_PEERS`]): an idle entry is evicted first. Addresses are never logged or put in an
//!   error message.
//!
//! Identity never comes from the request body.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Prefix of an error that a request's grammar budget or step time ended (HTTP 422).
pub const GRAMMAR_LIMIT: &str = "grammar limit: ";
/// Prefix of an error that an identity's limits ended or refused a request (HTTP 429).
pub const KEY_LIMIT: &str = "key limit: ";

/// Entries of the per-address ledger. Far above the servers' connection cap, so a full table
/// always has an idle entry to evict.
pub const MAX_PEERS: usize = 4096;

/// HTTP status and error type for an error the client caused by going over a limit;
/// `None` for other errors.
pub fn limit_status(message: &str) -> Option<(u16, &'static str)> {
    if message.starts_with(GRAMMAR_LIMIT) {
        Some((422, "grammar_limit_exceeded"))
    } else if message.starts_with(KEY_LIMIT) {
        Some((429, "rate_limit_exceeded"))
    } else {
        None
    }
}

/// Limits of one identity.
#[derive(Clone, Debug)]
pub struct KeyLimits {
    /// Requests of one identity in progress at once (generation and tokenization).
    pub max_requests: usize,
    /// Engine-thread wall time one identity's grammars may take per `window`. Charged as measured,
    /// so it holds whatever a grammar's work units cost (1.6 to 8.6 ns each, by shape). A request
    /// may overrun it by one grammar step (at most `MAX_STEP_TIME`).
    pub grammar_time: Duration,
    /// Length of the grammar time window.
    pub window: Duration,
}

impl KeyLimits {
    /// Server-wide default: 32 requests in progress, 3 s of grammar time per 10 s.
    pub fn server() -> Self {
        Self { max_requests: 32, grammar_time: Duration::from_secs(3), window: Duration::from_secs(10) }
    }

    /// Per-address default: 8 requests in progress, 1 s of grammar time per 10 s.
    pub fn peer() -> Self {
        Self { max_requests: 8, grammar_time: Duration::from_secs(1), window: Duration::from_secs(10) }
    }
}

impl Default for KeyLimits {
    fn default() -> Self {
        Self::server()
    }
}

/// Where the ledger reads the time (the system clock outside tests).
pub type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// The system clock.
pub fn system_clock() -> Clock {
    Arc::new(Instant::now)
}

struct Use {
    active: usize,
    start: Instant,
    spent: Duration,
}

/// Requests in progress and grammar time spent, per identity.
pub struct KeyLedger {
    limits: KeyLimits,
    uses: Mutex<HashMap<String, Use>>,
    clock: Clock,
    /// Whom the ledger counts, for error messages ("this API key", "this client address").
    what: &'static str,
    capacity: usize,
}

/// A request in progress; dropping it ends the request for its identity.
pub struct KeyGuard {
    ledger: Arc<KeyLedger>,
    who: String,
}

impl Drop for KeyGuard {
    fn drop(&mut self) {
        let mut m = self.ledger.uses.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(u) = m.get_mut(&self.who) {
            u.active = u.active.saturating_sub(1);
        }
    }
}

impl KeyLedger {
    /// The server-wide ledger (identities: API keys, a handful at most).
    pub fn new(limits: KeyLimits) -> Arc<KeyLedger> {
        Self::build(limits, "this API key", 64, system_clock())
    }

    /// The per-address ledger (identities: [`peer_identity`]), at most [`MAX_PEERS`] entries.
    pub fn for_peers(limits: KeyLimits) -> Arc<KeyLedger> {
        Self::build(limits, "this client address", MAX_PEERS, system_clock())
    }

    /// A ledger with its own clock and table size (tests).
    pub fn build(limits: KeyLimits, what: &'static str, capacity: usize, clock: Clock) -> Arc<KeyLedger> {
        Arc::new(KeyLedger { limits, uses: Mutex::new(HashMap::new()), clock, what, capacity: capacity.max(1) })
    }

    /// The limits.
    pub fn limits(&self) -> &KeyLimits {
        &self.limits
    }

    /// The ledger's clock.
    pub fn now(&self) -> Instant {
        (self.clock)()
    }

    /// The use of `who`, its window restarted when it has run out; a new identity in a full table
    /// evicts an idle one (the one whose window started first). `Err` when every entry is busy.
    fn with<T>(&self, who: &str, f: impl FnOnce(&mut Use, &KeyLimits) -> T) -> Result<T, String> {
        let now = self.now();
        let mut m = self.uses.lock().unwrap_or_else(|e| e.into_inner());
        if !m.contains_key(who) && m.len() >= self.capacity {
            let oldest = m.iter().filter(|(_, u)| u.active == 0).min_by_key(|(_, u)| u.start).map(|(k, _)| k.clone());
            match oldest {
                Some(k) => {
                    m.remove(&k);
                }
                None => return Err(format!("{KEY_LIMIT}too many clients are being served")),
            }
        }
        let u = m.entry(who.to_string()).or_insert_with(|| Use { active: 0, start: now, spent: Duration::ZERO });
        if now.saturating_duration_since(u.start) >= self.limits.window {
            u.start = now;
            u.spent = Duration::ZERO;
        }
        Ok(f(u, &self.limits))
    }

    /// Start a request of `who`; `Err` (a [`KEY_LIMIT`] message) when it already has
    /// `max_requests` in progress.
    pub fn enter(self: &Arc<Self>, who: &str) -> Result<KeyGuard, String> {
        let what = self.what;
        self.with(who, |u, l| {
            if u.active >= l.max_requests {
                return Err(format!("{KEY_LIMIT}{} requests of {what} are in progress (limit {})", u.active, l.max_requests));
            }
            u.active += 1;
            Ok(())
        })??;
        Ok(KeyGuard { ledger: self.clone(), who: who.to_string() })
    }

    /// Grammar time `who` may still take in this window.
    pub fn grammar_left(&self, who: &str) -> Duration {
        self.with(who, |u, l| l.grammar_time.saturating_sub(u.spent)).unwrap_or(Duration::ZERO)
    }

    /// Record `time` of grammar work by `who`.
    pub fn spend(&self, who: &str, time: Duration) {
        let _ = self.with(who, |u, _| u.spent = u.spent.saturating_add(time));
    }

    /// The error of a request whose identity has no grammar time left.
    pub fn over(&self) -> String {
        let l = &self.limits;
        format!("{KEY_LIMIT}the grammar time of {} is over {} s per {} s", self.what, l.grammar_time.as_secs_f64(), l.window.as_secs_f64())
    }

    /// Identities held (tests and diagnostics).
    pub fn len(&self) -> usize {
        self.uses.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// True when no identity is held.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The server-wide identity of a request the server admitted: its API key when the server has
/// one, else the local machine (servers without a key answer localhost only).
pub fn identity(server_has_key: bool) -> &'static str {
    if server_has_key { "api-key" } else { "local" }
}

/// The per-address identity of a peer: an IPv4 address whole (an IPv4-mapped IPv6 address as
/// IPv4), an IPv6 address by its /64 prefix (one host usually holds the whole /64).
pub fn peer_identity(ip: IpAddr) -> String {
    match ip {
        IpAddr::V4(a) => a.to_string(),
        IpAddr::V6(a) => match a.to_ipv4_mapped() {
            Some(v4) => v4.to_string(),
            None => {
                let s = a.segments();
                format!("{:x}:{:x}:{:x}:{:x}::/64", s[0], s[1], s[2], s[3])
            }
        },
    }
}

/// The per-address identity of a remote peer; `None` for this machine (loopback), which only the
/// server-wide ledger counts (local clients, benchmarks and a local proxy share one address).
/// Behind a reverse proxy on this host the per-address limits therefore do not apply: the proxy
/// must enforce them (docs/LLAMACPP-ARCHITECTURE.md, "Limits of this design").
pub fn remote_identity(ip: IpAddr) -> Option<String> {
    let local = match ip {
        IpAddr::V4(a) => a.is_loopback(),
        IpAddr::V6(a) => a.is_loopback() || a.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback()),
    };
    (!local).then(|| peer_identity(ip))
}

/// Requests in progress of one request in every ledger; dropping it ends the request in all.
pub type Guards = Vec<KeyGuard>;

/// Enter `who` in each `(ledger, identity)`; the first refusal is the error (and the guards
/// already taken are released).
pub fn enter_all(ledgers: &[(Arc<KeyLedger>, String)]) -> Result<Guards, String> {
    ledgers.iter().map(|(l, who)| l.enter(who)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A clock that moves only when the test says so.
    fn manual() -> (Clock, Arc<AtomicU64>) {
        let base = Instant::now();
        let ms = Arc::new(AtomicU64::new(0));
        let m = ms.clone();
        (Arc::new(move || base + Duration::from_millis(m.load(Ordering::SeqCst))), ms)
    }

    #[test]
    fn requests_in_progress_are_capped_and_released() {
        let l = KeyLedger::new(KeyLimits { max_requests: 2, ..Default::default() });
        let a = l.enter("k").unwrap();
        let _b = l.enter("k").unwrap();
        let e = l.enter("k").err().unwrap();
        assert_eq!(limit_status(&e), Some((429, "rate_limit_exceeded")), "{e}");
        assert!(l.enter("other").is_ok(), "identities are counted apart");
        drop(a);
        assert!(l.enter("k").is_ok());
    }

    #[test]
    fn grammar_time_is_counted_per_window() {
        let (clock, ms) = manual();
        let l = KeyLedger::build(KeyLimits { grammar_time: Duration::from_millis(100), window: Duration::from_secs(1), max_requests: 1 }, "k", 8, clock);
        l.spend("k", Duration::from_millis(70));
        assert_eq!(l.grammar_left("k"), Duration::from_millis(30));
        l.spend("k", Duration::from_millis(70));
        assert_eq!(l.grammar_left("k"), Duration::ZERO);
        assert_eq!(l.grammar_left("j"), Duration::from_millis(100));
        ms.store(999, Ordering::SeqCst);
        assert_eq!(l.grammar_left("k"), Duration::ZERO, "same window");
        ms.store(1000, Ordering::SeqCst);
        assert_eq!(l.grammar_left("k"), Duration::from_millis(100), "a new window");
    }

    #[test]
    fn limit_errors_are_client_errors() {
        assert_eq!(limit_status("grammar limit: x"), Some((422, "grammar_limit_exceeded")));
        assert_eq!(limit_status("model step failed"), None);
        let l = KeyLedger::for_peers(KeyLimits::peer());
        assert_eq!(limit_status(&l.over()), Some((429, "rate_limit_exceeded")));
    }

    // With one server-wide identity, a client that spent the window refused
    // every other client. Per address, client B is still served while A is refused, and the
    // server-wide ledger still bounds them together.
    #[test]
    fn one_address_spending_its_share_does_not_refuse_another() {
        let server = KeyLedger::new(KeyLimits { grammar_time: Duration::from_millis(300), ..KeyLimits::server() });
        let peers = KeyLedger::for_peers(KeyLimits { grammar_time: Duration::from_millis(100), ..KeyLimits::peer() });
        let a = peer_identity("10.0.0.1".parse().unwrap());
        let b = peer_identity("10.0.0.2".parse().unwrap());
        peers.spend(&a, Duration::from_millis(100));
        server.spend("api-key", Duration::from_millis(100));
        assert_eq!(peers.grammar_left(&a), Duration::ZERO, "A is refused");
        assert_eq!(peers.grammar_left(&b), Duration::from_millis(100), "B is served");
        assert_eq!(server.grammar_left("api-key"), Duration::from_millis(200));
        for _ in 0..8 {
            let _g = peers.enter(&b).unwrap();
        }
        let held: Vec<_> = (0..8).map(|_| peers.enter(&a).unwrap()).collect();
        assert!(peers.enter(&a).is_err(), "A's requests in progress are capped");
        assert!(peers.enter(&b).is_ok(), "B's are not");
        drop(held);
        // The messages name the ledger, never the address.
        let e = peers.over();
        assert!(e.contains("this client address") && !e.contains("10.0.0"), "{e}");
    }

    #[test]
    fn the_address_table_is_bounded_and_evicts_idle_entries() {
        let (clock, ms) = manual();
        let peers = KeyLedger::build(KeyLimits::peer(), "this client address", 3, clock);
        let busy = peers.enter("a").unwrap();
        for (i, who) in ["b", "c"].iter().enumerate() {
            ms.store(i as u64 + 1, Ordering::SeqCst);
            peers.spend(who, Duration::from_millis(5));
        }
        assert_eq!(peers.len(), 3);
        ms.store(10, Ordering::SeqCst);
        peers.spend("d", Duration::from_millis(1));
        assert_eq!(peers.len(), 3, "bounded");
        assert_eq!(peers.grammar_left("c"), Duration::from_millis(995), "c (newer) kept");
        // b was evicted (oldest idle); a was busy and kept. Re-adding b evicts another idle entry.
        assert_eq!(peers.grammar_left("b"), Duration::from_secs(1));
        let _c = peers.enter("c").unwrap();
        let _d = peers.enter("d").unwrap();
        let _b = peers.enter("b").ok();
        assert!(peers.len() <= 3);
        // Every entry busy: a new address is refused, not added.
        let e = peers.enter("e").err().unwrap();
        assert!(e.starts_with(KEY_LIMIT), "{e}");
        drop(busy);
    }

    #[test]
    fn peer_identities_group_ipv6_by_prefix() {
        assert_eq!(peer_identity("192.168.1.9".parse().unwrap()), "192.168.1.9");
        assert_eq!(peer_identity("::ffff:192.168.1.9".parse().unwrap()), "192.168.1.9");
        let a = peer_identity("2001:db8:1:2:aaaa::1".parse().unwrap());
        assert_eq!(a, peer_identity("2001:db8:1:2:ffff::9".parse().unwrap()));
        assert_ne!(a, peer_identity("2001:db8:1:3::1".parse().unwrap()));
        assert_eq!(remote_identity("127.0.0.1".parse().unwrap()), None);
        assert_eq!(remote_identity("::1".parse().unwrap()), None);
        assert_eq!(remote_identity("::ffff:127.0.0.1".parse().unwrap()), None);
        assert_eq!(remote_identity("10.1.2.3".parse().unwrap()).as_deref(), Some("10.1.2.3"));
    }
}

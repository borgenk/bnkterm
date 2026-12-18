//! Program resume (OSC 7577): a program in a tab says how to start it again, and the tab
//! keeps that command, so the next start can offer it in the tab it reopens.
//!
//! ```text
//!   the tab's shell   starts with OSC7577_TOKEN, random and new for every shell
//!   a program         OSC 7577 ; pid=..:time=..:argv=..[:cwd=..]:mac=<hex> ST
//!   grid              queues the body as it came
//!   tab               read: the mac, then the time, then every other rule
//!                     Records: the owner checked on /proc, then kept
//!   window file       the newest command whose owner is still running
//! ```
//!
//! The mac is the SHA-256 of the body, a colon and the token, so only a process with the
//! token in its environment can make a report, and a report a program merely prints (a
//! log shown with cat) makes none. A report that fails the mac or the time touches
//! nothing. One that passes both and breaks any other rule takes everything its owner
//! reported before with it.

use std::fmt;
use std::fs;
use std::path::Path;

use crate::platform::bytes::base64_decode;
use crate::platform::sha256;

/// The variable a tab's shell finds its token in.
pub const TOKEN_VAR: &str = "OSC7577_TOKEN";

/// How far a report's time may be from this clock, in seconds.
const TIME_WINDOW: u64 = 60;

/// The most arguments a command keeps.
const ARGS_MAX: usize = 64;

/// The longest directory a command keeps, the most the kernel reports.
const PATH_MAX: usize = 4096;

/// The most bytes a command takes as a window file keeps it. A report is at most a few
/// kilobytes and a directory at most PATH_MAX, so every command that reads fits.
pub const COMMAND_MAX: usize = 8192;

/// The most programs a tab keeps a record for. A program chooses which pid it reports as,
/// so the table is bounded, and a tab resumes one command, the newest.
const RECORDS_MAX: usize = 8;

/// The most reports a tab reads from one batch of output. A program reports when it starts
/// or its session changes, so more than a few at once is a flood, and the rest are dropped.
pub const BATCH_REPORTS_MAX: usize = 4;

/// How far below the tab's shell an owner may be.
const DEPTH_MAX: usize = 64;

/// The keys this terminal reads. A report whose need names any other is rejected.
const KEYS: [&[u8]; 7] = [b"pid", b"time", b"mac", b"argv", b"cwd", b"clear", b"need"];

/// Whether this process runs as root, or cannot tell. Its tabs keep no commands: one
/// started again would run as root.
pub fn runs_as_root() -> bool {
    user_ids("self").is_none_or(|ids| ids.contains(&0))
}

/// The real, effective, saved and filesystem user ids of the process pid names.
fn user_ids(pid: &str) -> Option<[u32; 4]> {
    let status = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let line = status.lines().find_map(|line| line.strip_prefix("Uid:"))?;
    let mut ids = line.split_ascii_whitespace().map(str::parse);
    let mut out = [0; 4];
    for id in &mut out {
        *id = ids.next()?.ok()?;
    }
    Some(out)
}

/// The secret a tab's reports are made with. Never printed.
pub struct Token(String);

impl Token {
    /// A new token: 128 bits from the kernel's random source, as 32 hex digits.
    pub fn generate() -> std::io::Result<Self> {
        crate::shell_integration::random_token().map(Self)
    }

    /// The token as the shell's environment holds it.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Token(..)")
    }
}

/// What a report asks, once read.
#[derive(Debug, PartialEq, Eq)]
pub enum Report {
    /// Nothing: no valid mac or time, or no pid to own it.
    Ignored,
    /// A report that broke a rule: what its owner reported before goes with it.
    Rejected { pid: i32 },
    /// The owner's command is not to be started again.
    Clear { pid: i32, time: u64 },
    /// Start argv again, in cwd, or where the owner is when there is no cwd.
    Run {
        pid: i32,
        time: u64,
        argv: Vec<String>,
        cwd: Option<String>,
    },
}

/// Read the body of an OSC 7577 report made with token, at now in seconds since the epoch.
pub fn read(body: &[u8], token: &Token, now: u64) -> Report {
    let Some((signed, mac)) = split_mac(body) else {
        return Report::Ignored;
    };
    if !mac_holds(signed, mac, token) {
        return Report::Ignored;
    }
    let field = |key: &[u8]| {
        signed
            .split(|&b| b == b':')
            .find_map(|pair| pair.strip_prefix(key)?.strip_prefix(b"="))
    };
    let Some(time) = field(b"time").and_then(number) else {
        return Report::Ignored;
    };
    if time.abs_diff(now) > TIME_WINDOW {
        return Report::Ignored;
    }
    let Some(pid) = field(b"pid")
        .and_then(number)
        .and_then(|pid| i32::try_from(pid).ok())
    else {
        return Report::Ignored;
    };
    match parse(signed) {
        Some(Asked::Clear) => Report::Clear { pid, time },
        Some(Asked::Run { argv, cwd }) => Report::Run {
            pid,
            time,
            argv,
            cwd,
        },
        None => Report::Rejected { pid },
    }
}

/// The body before its mac, and the mac: 64 lowercase hex digits after the last ":mac=".
fn split_mac(body: &[u8]) -> Option<(&[u8], &[u8])> {
    let at = body.windows(5).rposition(|window| window == b":mac=")?;
    let (signed, rest) = body.split_at(at);
    let mac = rest.get(5..)?;
    let hex = |b: &u8| matches!(b, b'0'..=b'9' | b'a'..=b'f');
    (mac.len() == 64 && mac.iter().all(hex)).then_some((signed, mac))
}

/// Whether mac is the SHA-256 of signed, a colon and the token. Every byte is compared, so
/// how long the check takes says nothing about where a forged mac goes wrong.
fn mac_holds(signed: &[u8], mac: &[u8], token: &Token) -> bool {
    let mut hashed = Vec::with_capacity(signed.len() + 1 + token.0.len());
    hashed.extend_from_slice(signed);
    hashed.push(b':');
    hashed.extend_from_slice(token.0.as_bytes());
    let digest = sha256::hex(&hashed);
    digest.len() == mac.len()
        && digest
            .bytes()
            .zip(mac)
            .fold(0u8, |diff, (a, &b)| diff | (a ^ b))
            == 0
}

/// What a well-formed report asks.
enum Asked {
    Clear,
    Run {
        argv: Vec<String>,
        cwd: Option<String>,
    },
}

/// Every pair of signed, strictly: each key once and lowercase, each value in the report's
/// alphabet and fit for its key, exactly one of argv and clear, and no key in need this
/// terminal does not read. A key it does not know is passed over.
fn parse(signed: &[u8]) -> Option<Asked> {
    let mut seen: Vec<&[u8]> = Vec::new();
    let (mut argv, mut cwd, mut clear) = (None, None, None);
    for pair in signed.split(|&b| b == b':') {
        let at = pair.iter().position(|&b| b == b'=')?;
        let (key, value) = pair.split_at(at);
        let value = value.get(1..)?;
        let value_ok = value
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b"_.,+/=-".contains(&b));
        if key.is_empty() || !key.iter().all(u8::is_ascii_lowercase) || !value_ok {
            return None;
        }
        if seen.contains(&key) {
            return None;
        }
        seen.push(key);
        match key {
            b"pid" | b"time" => {
                number(value)?;
            }
            b"argv" => argv = Some(decode_argv(value)?),
            b"cwd" => cwd = Some(decode_dir(value)?),
            b"clear" => clear = Some(value),
            b"need" => {
                for name in value.split(|&b| b == b',') {
                    if !KEYS.contains(&name) {
                        return None;
                    }
                }
            }
            // The mac comes last, once.
            b"mac" => return None,
            _ => {}
        }
    }
    match (argv, clear) {
        (Some(argv), None) => Some(Asked::Run { argv, cwd }),
        (None, Some(b"1")) => Some(Asked::Clear),
        _ => None,
    }
}

/// A positive decimal number with no leading zero.
fn number(text: &[u8]) -> Option<u64> {
    let (&first, _) = text.split_first()?;
    if !(b'1'..=b'9').contains(&first) {
        return None;
    }
    text.iter().try_fold(0u64, |n, &digit| {
        if !digit.is_ascii_digit() {
            return None;
        }
        n.checked_mul(10)?.checked_add(u64::from(digit - b'0'))
    })
}

/// The arguments of an argv value: one to ARGS_MAX base64 elements, the first naming a
/// program.
fn decode_argv(value: &[u8]) -> Option<Vec<String>> {
    let argv = value
        .split(|&b| b == b',')
        .map(decode_text)
        .collect::<Option<Vec<_>>>()?;
    let program_ok = argv.first().is_some_and(|program| names_program(program));
    (program_ok && argv.len() <= ARGS_MAX).then_some(argv)
}

/// An absolute directory, base64.
fn decode_dir(value: &[u8]) -> Option<String> {
    decode_text(value).filter(|dir| dir.starts_with('/'))
}

/// Base64 text with no control character in it.
fn decode_text(value: &[u8]) -> Option<String> {
    let text = String::from_utf8(base64_decode(value)?).ok()?;
    (!text.chars().any(char::is_control)).then_some(text)
}

/// Whether text can be a command's first argument: an absolute path, or a name looked up
/// on PATH, which holds no slash and does not start with a dash. Neither holds an equals
/// sign: the command is started through env, which reads one as a variable to set.
fn names_program(text: &str) -> bool {
    let named = text.starts_with('/')
        || !(text.is_empty() || text.contains(['/', '\\']) || text.starts_with('-'));
    named && !text.contains('=')
}

/// What the programs in one tab reported: for each, the last command it gave.
#[derive(Debug, Default)]
pub struct Records {
    records: Vec<Record>,
    /// How many reports were accepted, which orders the records.
    accepted: u64,
}

#[derive(Debug)]
struct Record {
    owner: Owner,
    time: u64,
    /// The command to start again, or None once the owner cleared it.
    command: Option<Command>,
    order: u64,
}

impl Records {
    /// Take a report from the tab whose shell is shell. Whether the command the tab would
    /// be saved with changed.
    pub fn apply(&mut self, report: Report, shell: i32) -> bool {
        let before = self.newest_order();
        match report {
            Report::Ignored => {}
            Report::Rejected { pid } => self.records.retain(|record| record.owner.pid != pid),
            Report::Clear { pid, time } => self.accept(pid, time, shell, None),
            Report::Run {
                pid,
                time,
                argv,
                cwd,
            } => self.accept(pid, time, shell, Some((argv, cwd))),
        }
        self.newest_order() != before
    }

    fn accept(
        &mut self,
        pid: i32,
        time: u64,
        shell: i32,
        run: Option<(Vec<String>, Option<String>)>,
    ) {
        // The owner is checked first: a pid that fails it loses its record whatever the
        // time says, and a process the kernel gave a reused pid is not held to the time
        // of the one before it.
        let Some(owner) = Owner::of(pid, shell) else {
            self.records.retain(|record| record.owner.pid != pid);
            return;
        };
        let earlier = self
            .records
            .iter()
            .position(|record| record.owner.pid == pid);
        if earlier
            .and_then(|at| self.records.get(at))
            .is_some_and(|record| record.owner == owner && time < record.time)
        {
            return;
        }
        let command = match run {
            None => None,
            Some((argv, cwd)) => {
                let command = cwd
                    .or_else(|| owner.cwd())
                    .and_then(|cwd| Command::new(&cwd, &argv));
                if command.is_none() {
                    self.records.retain(|record| record.owner.pid != pid);
                    return;
                }
                command
            }
        };
        self.accepted += 1;
        let record = Record {
            owner,
            time,
            command,
            order: self.accepted,
        };
        match earlier.and_then(|at| self.records.get_mut(at)) {
            Some(slot) => *slot = record,
            None => {
                if self.records.len() >= RECORDS_MAX {
                    let oldest = (0..self.records.len())
                        .min_by_key(|&at| self.records.get(at).map_or(0, |record| record.order));
                    if let Some(at) = oldest {
                        self.records.swap_remove(at);
                    }
                }
                self.records.push(record);
            }
        }
    }

    /// Forget the records whose owner is no longer running. Whether the command the tab
    /// would be saved with changed.
    pub fn forget_ended(&mut self) -> bool {
        if self.records.is_empty() {
            return false;
        }
        let before = self.newest_order();
        self.records.retain(|record| record.owner.running());
        self.newest_order() != before
    }

    /// The command of the newest record that has one.
    pub fn newest(&self) -> Option<&Command> {
        self.newest_record()?.command.as_ref()
    }

    fn newest_order(&self) -> Option<u64> {
        self.newest_record().map(|record| record.order)
    }

    fn newest_record(&self) -> Option<&Record> {
        self.records
            .iter()
            .filter(|record| record.command.is_some())
            .max_by_key(|record| record.order)
    }
}

/// A process a tab heard a report from, and when it started, so a pid the kernel hands
/// to another process later is not taken for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Owner {
    pid: i32,
    start: u64,
}

impl Owner {
    /// pid, when it is a process the tab's shell may report through: running as this
    /// user, the shell or below it, on the shell's terminal, and seeing the shell's root
    /// and mounts.
    fn of(pid: i32, shell: i32) -> Option<Self> {
        let stat = Stat::read(pid)?;
        let shell_stat = Stat::read(shell)?;
        let link = |pid: i32, what: &str| fs::read_link(format!("/proc/{pid}/{what}")).ok();
        let same = |what: &str| link(pid, what).is_some_and(|own| Some(own) == link(shell, what));
        let ok = stat.running()
            && user_ids(&pid.to_string()).is_some_and(|ids| Some(ids) == user_ids("self"))
            && stat.tty != 0
            && stat.tty == shell_stat.tty
            && descends(pid, shell)
            && same("ns/mnt")
            && same("root");
        ok.then_some(Self {
            pid,
            start: stat.start,
        })
    }

    /// Whether the process is still the one that reported.
    fn running(&self) -> bool {
        Stat::read(self.pid).is_some_and(|stat| stat.start == self.start && stat.running())
    }

    /// The directory the process is in.
    fn cwd(&self) -> Option<String> {
        fs::read_link(format!("/proc/{}/cwd", self.pid))
            .ok()?
            .into_os_string()
            .into_string()
            .ok()
    }
}

/// Whether pid is shell or a process below it.
fn descends(pid: i32, shell: i32) -> bool {
    let mut at = pid;
    for _ in 0..DEPTH_MAX {
        if at == shell {
            return true;
        }
        match Stat::read(at) {
            Some(stat) if stat.ppid > 1 => at = stat.ppid,
            _ => return false,
        }
    }
    false
}

/// What a process's stat file in /proc says that an owner is checked by.
struct Stat {
    state: u8,
    ppid: i32,
    /// The controlling terminal's device number, 0 for none.
    tty: i64,
    /// Clock ticks from boot to the process's start.
    start: u64,
}

impl Stat {
    fn read(pid: i32) -> Option<Self> {
        let text = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // The command name sits in parentheses and may hold either, so the fields are
        // counted from the last close.
        let (_, rest) = text.rsplit_once(')')?;
        let mut fields = rest.split_ascii_whitespace();
        let state = *fields.next()?.as_bytes().first()?;
        let ppid = fields.next()?.parse().ok()?;
        let tty = fields.nth(2)?.parse().ok()?;
        let start = fields.nth(14)?.parse().ok()?;
        Some(Self {
            state,
            ppid,
            tty,
            start,
        })
    }

    fn running(&self) -> bool {
        !matches!(self.state, b'Z' | b'X' | b'x')
    }
}

/// A command to start again: the directory to start it in and its arguments, held as the
/// bytes a window file keeps, the directory's length as a u16 and the directory, then each
/// argument as a u16 length and its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Command {
    bytes: Vec<u8>,
}

impl Command {
    /// The command that starts argv in cwd, or None when CommandRef::new would refuse it.
    pub fn new(cwd: &str, argv: &[String]) -> Option<Self> {
        let mut bytes = Vec::new();
        for text in std::iter::once(cwd).chain(argv.iter().map(String::as_str)) {
            let len = u16::try_from(text.len()).ok()?;
            bytes.extend_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(text.as_bytes());
        }
        CommandRef::new(&bytes)?;
        Some(Self { bytes })
    }

    pub fn view(&self) -> CommandRef<'_> {
        CommandRef { bytes: &self.bytes }
    }
}

impl CommandRef<'_> {
    /// The command, held on its own.
    pub fn to_command(self) -> Command {
        Command {
            bytes: self.bytes.to_vec(),
        }
    }
}

/// A command where its bytes lie, in a window file or a Command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandRef<'a> {
    bytes: &'a [u8],
}

impl<'a> CommandRef<'a> {
    /// The command bytes hold, checked: at most COMMAND_MAX bytes, an absolute directory,
    /// one to ARGS_MAX arguments the first of which names a program, and no control
    /// character in any of them.
    pub fn new(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() > COMMAND_MAX {
            return None;
        }
        let mut rest = bytes;
        let cwd = next_text(&mut rest)?;
        let mut count = 0;
        while !rest.is_empty() {
            let arg = next_text(&mut rest)?;
            if count == 0 && !names_program(arg) {
                return None;
            }
            count += 1;
        }
        let cwd_ok = cwd.starts_with('/') && cwd.len() <= PATH_MAX;
        (cwd_ok && (1..=ARGS_MAX).contains(&count)).then_some(Self { bytes })
    }

    pub fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    /// The directory to start the command in.
    pub fn cwd(self) -> &'a Path {
        let mut rest = self.bytes;
        Path::new(next_text(&mut rest).unwrap_or("/"))
    }

    /// The command's arguments, the program first.
    pub fn argv(self) -> impl Iterator<Item = &'a str> {
        let mut rest = self.bytes;
        let _cwd = next_text(&mut rest);
        std::iter::from_fn(move || next_text(&mut rest))
    }
}

/// A command the user lets a reopened tab run without asking, as words. Each word matches
/// the argument in its place exactly, except *, which matches any one argument that is not
/// an option: one that is not empty and does not start with a dash. A program's report is
/// not proof that it made it (any process below the shell has the token), so a pattern
/// spells out every argument, and prog --resume * runs prog --resume with a session
/// id and nothing more.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandPattern {
    words: Vec<String>,
}

impl CommandPattern {
    /// The word that matches any one argument that is not an option.
    const ANY: &str = "*";

    /// The pattern text spells, its words apart by whitespace. None for no words, or for
    /// a first word of *, so that a pattern names its program.
    pub fn parse(text: &str) -> Option<Self> {
        let words: Vec<String> = text.split_ascii_whitespace().map(str::to_string).collect();
        let named = words.first().is_some_and(|program| program != Self::ANY);
        named.then_some(Self { words })
    }

    /// Whether argv, the program first, matches the pattern word for word.
    pub fn matches<'a>(&self, argv: impl IntoIterator<Item = &'a str>) -> bool {
        let mut argv = argv.into_iter();
        let each = self.words.iter().all(|word| {
            argv.next().is_some_and(|arg| match word.as_str() {
                Self::ANY => !(arg.is_empty() || arg.starts_with('-')),
                word => arg == word,
            })
        });
        each && argv.next().is_none()
    }
}

/// The length-prefixed text at the start of bytes, moving bytes past it. None at the end,
/// or for text that is cut short or holds a control character.
fn next_text<'a>(bytes: &mut &'a [u8]) -> Option<&'a str> {
    let (len, rest) = bytes.split_first_chunk::<2>()?;
    let len = usize::from(u16::from_le_bytes(*len));
    let text = rest.get(..len)?;
    let text = std::str::from_utf8(text)
        .ok()
        .filter(|text| !text.chars().any(char::is_control))?;
    *bytes = rest.get(len..)?;
    Some(text)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use crate::platform::sha256;
    use crate::program_resume::*;
    use crate::pty::Pty;

    const NOW: u64 = 1_795_543_200;

    fn token() -> Token {
        Token("0123456789abcdef0123456789abcdef".to_string())
    }

    /// body with its mac, as a program holding token writes it.
    fn signed(body: &str, token: &Token) -> Vec<u8> {
        let mac = sha256::hex(format!("{body}:{}", token.as_str()).as_bytes());
        format!("{body}:mac={mac}").into_bytes()
    }

    fn b64(text: &str) -> String {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in text.as_bytes().chunks(3) {
            let n = chunk
                .iter()
                .enumerate()
                .fold(0u32, |n, (i, &b)| n | (u32::from(b) << (16 - 8 * i)));
            for i in 0..=chunk.len() {
                out.push(char::from(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize]));
            }
            for _ in chunk.len()..3 {
                out.push('=');
            }
        }
        out
    }

    fn argv(args: &[&str]) -> String {
        args.iter()
            .map(|arg| b64(arg))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn run(args: &[&str], cwd: Option<&str>) -> Report {
        Report::Run {
            pid: 42,
            time: NOW,
            argv: args.iter().map(|arg| arg.to_string()).collect(),
            cwd: cwd.map(str::to_string),
        }
    }

    #[test]
    fn a_report_made_with_the_token_is_read() {
        let token = token();
        let body = format!(
            "pid=42:time={NOW}:argv={}:cwd={}",
            argv(&["prog", "--resume", "a b; $(x)"]),
            b64("/home/user/project")
        );
        assert_eq!(
            read(&signed(&body, &token), &token, NOW),
            run(
                &["prog", "--resume", "a b; $(x)"],
                Some("/home/user/project")
            )
        );
        let clear = format!("pid=42:time={NOW}:clear=1");
        assert_eq!(
            read(&signed(&clear, &token), &token, NOW + 60),
            Report::Clear { pid: 42, time: NOW }
        );
        // Padding is optional, a key the terminal does not know is passed over, and need
        // may name the keys it reads.
        let loose = format!("pid=42:time={NOW}:argv=bHM:x=1:need=argv,pid");
        assert_eq!(
            read(&signed(&loose, &token), &token, NOW),
            run(&["ls"], None)
        );
    }

    #[test]
    fn a_report_without_the_token_or_its_time_touches_nothing() {
        let token = token();
        let body = format!("pid=42:time={NOW}:argv={}", argv(&["ls"]));
        let other = Token("another token, the one a cat of a log would show".to_string());
        let mut upper = signed(&body, &token);
        let mac_at = upper.len() - 64;
        upper[mac_at..].make_ascii_uppercase();
        for (report, why) in [
            (signed(&body, &other), "made with another token"),
            (upper, "a mac in capitals"),
            (body.clone().into_bytes(), "no mac"),
            (b"?".to_vec(), "the reserved query"),
            (
                signed(&format!("pid=42:argv={}", argv(&["ls"])), &token),
                "no time",
            ),
            (
                signed(&format!("time={NOW}:argv={}", argv(&["ls"])), &token),
                "no pid",
            ),
            (
                signed(&format!("pid=042:time={NOW}:clear=1"), &token),
                "a pid with a zero ahead",
            ),
        ] {
            assert_eq!(read(&report, &token, NOW), Report::Ignored, "{why}");
        }
        assert_eq!(
            read(&signed(&body, &token), &token, NOW + 61),
            Report::Ignored
        );
        assert_eq!(
            read(&signed(&body, &token), &token, NOW - 61),
            Report::Ignored
        );
    }

    #[test]
    fn a_report_that_breaks_a_rule_is_rejected_for_its_owner() {
        let token = token();
        let ls = argv(&["ls"]);
        let many = vec!["x"; 65];
        for (body, why) in [
            (
                format!("pid=42:time={NOW}:argv={ls}:argv={ls}"),
                "a key twice",
            ),
            (
                format!("pid=42:time={NOW}:argv={}", argv(&["./run"])),
                "a relative program",
            ),
            (
                format!("pid=42:time={NOW}:argv={}", argv(&["-x"])),
                "a program like an option",
            ),
            (
                format!("pid=42:time={NOW}:argv={}", argv(&["A=b"])),
                "a program env takes for a variable",
            ),
            (
                format!("pid=42:time={NOW}:argv={}", argv(&[""])),
                "no program",
            ),
            (format!("pid=42:time={NOW}:argv="), "no arguments"),
            (
                format!("pid=42:time={NOW}:argv={}", argv(&["ls", "a\nb"])),
                "a newline",
            ),
            (
                format!("pid=42:time={NOW}:argv={}", argv(&["ls", "\u{9b}"])),
                "a C1 control",
            ),
            (
                format!("pid=42:time={NOW}:argv={}", argv(&many)),
                "65 arguments",
            ),
            (
                format!("pid=42:time={NOW}:argv={ls}:clear=1"),
                "argv and clear",
            ),
            (
                format!("pid=42:time={NOW}:clear=2"),
                "a clear that is not 1",
            ),
            (
                format!("pid=42:time={NOW}:argv={ls}:need=argv,tty"),
                "a key needed and unknown",
            ),
            (
                format!("pid=42:time={NOW}:argv={ls}:cwd={}", b64("project")),
                "a relative cwd",
            ),
            (
                format!("pid=42:time={NOW}:argv=QQ="),
                "padding that is short",
            ),
            (
                format!("pid=42:time={NOW}:argv=Q!Q"),
                "a byte outside the alphabet",
            ),
            (format!("pid=42:time={NOW}:Argv={ls}"), "a key in capitals"),
            (
                format!("pid=42:time={NOW}:mac=00:argv={ls}"),
                "a mac before the last",
            ),
            (format!("pid=42:time={NOW}:argv={ls}:pid=43"), "two pids"),
            (
                format!("pid=42:time={NOW}:argv={ls}:junk"),
                "a pair with no value",
            ),
            (format!("pid=42:time={NOW}"), "neither argv nor clear"),
        ] {
            assert_eq!(
                read(&signed(&body, &token), &token, NOW),
                Report::Rejected { pid: 42 },
                "{why}"
            );
        }
    }

    #[test]
    fn a_command_reads_back_as_it_was_made_and_nothing_else_reads() {
        let args = [
            "prog".to_string(),
            "--resume".to_string(),
            "it's".to_string(),
        ];
        let command = Command::new("/home/user/a b", &args).expect("a command");
        let view = CommandRef::new(command.view().bytes()).expect("reads back");
        assert_eq!(view.cwd(), Path::new("/home/user/a b"));
        assert_eq!(
            view.argv().collect::<Vec<_>>(),
            ["prog", "--resume", "it's"]
        );

        let bytes = command.view().bytes();
        assert!(
            CommandRef::new(&bytes[..bytes.len() - 1]).is_none(),
            "cut short"
        );
        let mut longer = bytes.to_vec();
        longer.push(0);
        assert!(
            CommandRef::new(&longer).is_none(),
            "a byte past the last argument"
        );
        let program = |name: &str| Command::new("/", &[name.to_string()]);
        assert!(program("relative/ls").is_none());
        assert!(program("--resume").is_none());
        assert!(program("/usr/bin/ls").is_some());
        assert!(Command::new("relative", &args).is_none());
        assert!(Command::new("/", &[]).is_none());
        assert!(Command::new("/", &vec!["ls".to_string(); 65]).is_none());
        assert!(Command::new("/tab\there", &args).is_none());
    }

    /// A shell on a terminal of its own, with sleepers below it, and their pids.
    fn shell_with_children(count: usize) -> Option<(Pty, i32, Vec<i32>)> {
        let script = format!("for i in $(seq {count}); do sleep 30 & done; wait");
        let pty = Pty::spawn_command(80, 24, &["/bin/sh", "-c", &script]).ok()?;
        let shell = pty.pid();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let children = fs::read_to_string(format!("/proc/{shell}/task/{shell}/children"))
                .unwrap_or_default();
            let pids: Vec<i32> = children
                .split_whitespace()
                .filter_map(|pid| pid.parse().ok())
                .collect();
            if pids.len() == count {
                return Some((pty, shell, pids));
            }
            assert!(Instant::now() < deadline, "the sleepers start");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn run_as(pid: i32, time: u64, program: &str) -> Report {
        Report::Run {
            pid,
            time,
            argv: vec![program.to_string()],
            cwd: Some("/".to_string()),
        }
    }

    fn newest_program(records: &Records) -> Option<String> {
        records
            .newest()
            .and_then(|command| command.view().argv().next().map(str::to_string))
    }

    #[test]
    fn a_tab_keeps_what_its_own_programs_report_and_only_theirs() {
        let Some((pty, shell, children)) = shell_with_children(2) else {
            return; // a sandbox without fork and exec
        };
        let (first, second) = (children[0], children[1]);
        let mut records = Records::default();
        assert!(records.apply(run_as(first, NOW, "one"), shell));
        assert!(records.apply(run_as(second, NOW, "two"), shell));
        assert_eq!(newest_program(&records).as_deref(), Some("two"));

        let this_process = i32::try_from(std::process::id()).expect("a pid");
        assert!(
            !records.apply(run_as(this_process, NOW, "outsider"), shell),
            "a process not below the shell, on another terminal"
        );
        assert!(
            !records.apply(run_as(second, NOW - 1, "older"), shell),
            "a time before the owner's last"
        );
        assert!(records.apply(
            Report::Clear {
                pid: second,
                time: NOW
            },
            shell
        ));
        assert_eq!(newest_program(&records).as_deref(), Some("one"));
        assert!(
            !records.apply(run_as(second, NOW - 1, "replayed"), shell),
            "a clear holds the owner's time"
        );
        assert!(records.apply(Report::Rejected { pid: first }, shell));
        assert_eq!(newest_program(&records), None);
        drop(pty);
    }

    #[test]
    fn a_record_goes_when_its_program_ends() {
        let Some((pty, shell, children)) = shell_with_children(2) else {
            return;
        };
        let mut records = Records::default();
        records.apply(run_as(children[0], NOW, "stays"), shell);
        records.apply(run_as(children[1], NOW, "ends"), shell);
        assert!(!records.forget_ended(), "both still run");
        let killed = std::process::Command::new("kill")
            .arg(children[1].to_string())
            .status()
            .expect("kill runs");
        assert!(killed.success());
        let deadline = Instant::now() + Duration::from_secs(5);
        while !records.forget_ended() {
            assert!(Instant::now() < deadline, "the record goes");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(newest_program(&records).as_deref(), Some("stays"));
        drop(pty);
    }

    #[test]
    fn a_pid_that_fails_its_owner_check_loses_its_record_whatever_the_time() {
        let Some((pty, shell, children)) = shell_with_children(1) else {
            return;
        };
        let mut records = Records::default();
        assert!(records.apply(run_as(children[0], NOW + 50, "ahead"), shell));
        let killed = std::process::Command::new("kill")
            .arg(children[0].to_string())
            .status()
            .expect("kill runs");
        assert!(killed.success());
        let deadline = Instant::now() + Duration::from_secs(5);
        while Stat::read(children[0]).is_some_and(|stat| stat.running()) {
            assert!(Instant::now() < deadline, "the sleeper ends");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            records.apply(run_as(children[0], NOW, "reused"), shell),
            "a report naming the pid, timed before its last, still checks the owner"
        );
        assert_eq!(newest_program(&records), None);
        drop(pty);
    }

    #[test]
    fn a_tab_keeps_a_bounded_number_of_records() {
        let Some((pty, shell, children)) = shell_with_children(RECORDS_MAX + 1) else {
            return;
        };
        let mut records = Records::default();
        for (n, &pid) in children.iter().enumerate() {
            records.apply(run_as(pid, NOW, &n.to_string()), shell);
        }
        assert_eq!(records.records.len(), RECORDS_MAX);
        assert_eq!(newest_program(&records).as_deref(), Some("8"));
        assert!(
            !records
                .records
                .iter()
                .any(|record| record.owner.pid == children[0]),
            "the oldest made room"
        );
        drop(pty);
    }

    #[test]
    fn a_pattern_matches_a_command_word_for_word_with_a_star_for_one_operand() {
        let pattern = CommandPattern::parse("prog  --resume\t*").expect("a pattern");
        let matches = |argv: &[&str]| pattern.matches(argv.iter().copied());
        assert!(matches(&["prog", "--resume", "4f9a1c2e-7b3d"]));
        for (argv, why) in [
            (&["prog", "--resume"][..], "an argument short"),
            (&["prog", "--resume", "x", "-p"], "an argument over"),
            (
                &["prog", "--resume", "--config=x"],
                "an option for the star",
            ),
            (&["prog", "--resume", ""], "an empty argument for the star"),
            (&["prog", "--continue", "x"], "another literal"),
            (&["/usr/bin/prog", "--resume", "x"], "another program"),
        ] {
            assert!(!matches(argv), "{why}: {argv:?}");
        }
        for text in ["", "   ", "* --resume x"] {
            assert_eq!(
                CommandPattern::parse(text),
                None,
                "{text:?} names no program"
            );
        }
    }
}

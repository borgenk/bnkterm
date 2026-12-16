//! The frames a client and the daemon exchange over the session socket.
//!
//! ```text
//!   byte 0       what the frame is
//!   bytes 1..5   the payload's length, little endian
//!   bytes 5..    the payload
//! ```
//!
//! A session's output travels as the bytes its program printed, so the payloads that
//! matter are opaque here. The rest are a few fixed fields each. A connection opens with
//! a hello carrying the sender's revision, and the two frames of that exchange keep their
//! shape across revisions so a mismatch can always be reported.

use crate::error::{Error, Result};

/// The revision of everything past the hello. A client and a daemon built from different
/// sources agree to talk only when theirs match.
pub(super) const REVISION: u32 = 1;

/// The most a frame's payload may hold. Output larger than this is split across frames.
pub(super) const PAYLOAD_MAX: usize = 1 << 20;

/// The most a refusal's text may hold. A refusal can quote what a client sent, and
/// what it sent may fill a frame by itself.
const REFUSAL_MAX: usize = 1024;

const HEADER: usize = 5;

/// What a client sends the daemon.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ToServer<'a> {
    /// The first frame on every connection.
    Hello { revision: u32 },
    /// Show the named session on a terminal of this size, starting it if it does not
    /// exist. Output follows until the session ends or the client is detached.
    Attach { name: &'a str, cols: u16, rows: u16 },
    /// Bytes typed at the attached session.
    Input(&'a [u8]),
    /// The attached client's terminal changed size.
    Resize { cols: u16, rows: u16 },
    /// Ask for the sessions that exist.
    List,
    /// End the named session.
    Kill { name: &'a str },
    /// Detach whichever client is attached to the named session.
    Detach { name: &'a str },
}

/// Why the daemon let go of an attached client while its session lives on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum DetachReason {
    /// Another client attached to the session.
    TakenOver,
    /// Someone asked for it.
    Requested,
}

/// One row of the answer to a list request.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct SessionInfo {
    pub(super) name: String,
    pub(super) cols: u16,
    pub(super) rows: u16,
    pub(super) attached: bool,
    /// When the session started, in seconds since the epoch.
    pub(super) started: u64,
    /// The program in the foreground, empty when it is the shell itself.
    pub(super) program: String,
    pub(super) title: String,
}

/// What the daemon sends a client.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum ToClient<'a> {
    /// The answer to a hello: the daemon's own revision and process id.
    Welcome { revision: u32, pid: u32 },
    /// Bytes for the attached client's terminal.
    Output(&'a [u8]),
    /// The attached session is gone: its shell exited or it was killed.
    Ended,
    /// The client is no longer attached; the session lives on.
    Detached(DetachReason),
    /// The answer to a list.
    Sessions(Vec<SessionInfo>),
    /// The request was carried out.
    Done,
    /// The request was not carried out, and why.
    Refused(&'a str),
}

impl ToServer<'_> {
    /// Append this message to out as one frame.
    pub(super) fn encode(&self, out: &mut Vec<u8>) {
        match *self {
            Self::Hello { revision } => frame(out, 1, |out| put_u32(out, revision)),
            Self::Attach { name, cols, rows } => frame(out, 2, |out| {
                put_u16(out, cols);
                put_u16(out, rows);
                out.extend_from_slice(name.as_bytes());
            }),
            Self::Input(bytes) => frame(out, 3, |out| out.extend_from_slice(bytes)),
            Self::Resize { cols, rows } => frame(out, 4, |out| {
                put_u16(out, cols);
                put_u16(out, rows);
            }),
            Self::List => frame(out, 5, |_| {}),
            Self::Kill { name } => frame(out, 6, |out| out.extend_from_slice(name.as_bytes())),
            Self::Detach { name } => frame(out, 7, |out| out.extend_from_slice(name.as_bytes())),
        }
    }
}

impl<'a> ToServer<'a> {
    /// Read the message in a frame of kind carrying payload.
    pub(super) fn decode(kind: u8, payload: &'a [u8]) -> Result<Self> {
        let mut fields = Fields { rest: payload };
        let message = match kind {
            1 => Self::Hello {
                revision: fields.u32()?,
            },
            2 => {
                let (cols, rows) = (fields.u16()?, fields.u16()?);
                Self::Attach {
                    name: fields.remaining_str()?,
                    cols,
                    rows,
                }
            }
            3 => Self::Input(fields.remaining()),
            4 => Self::Resize {
                cols: fields.u16()?,
                rows: fields.u16()?,
            },
            5 => Self::List,
            6 => Self::Kill {
                name: fields.remaining_str()?,
            },
            7 => Self::Detach {
                name: fields.remaining_str()?,
            },
            _ => return Err(Error::msg(format!("unknown request {kind}"))),
        };
        // A hello may grow fields in a later revision; nothing else may carry extra.
        if kind != 1 {
            fields.finish()?;
        }
        Ok(message)
    }
}

impl ToClient<'_> {
    /// Append this message to out as one frame.
    pub(super) fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::Welcome { revision, pid } => frame(out, 64, |out| {
                put_u32(out, *revision);
                put_u32(out, *pid);
            }),
            Self::Output(bytes) => frame(out, 65, |out| out.extend_from_slice(bytes)),
            Self::Ended => frame(out, 66, |_| {}),
            Self::Detached(reason) => frame(out, 67, |out| {
                out.push(match reason {
                    DetachReason::TakenOver => 1,
                    DetachReason::Requested => 2,
                });
            }),
            Self::Sessions(sessions) => frame(out, 68, |out| {
                for session in sessions {
                    put_str(out, &session.name);
                    put_u16(out, session.cols);
                    put_u16(out, session.rows);
                    out.push(u8::from(session.attached));
                    out.extend_from_slice(&session.started.to_le_bytes());
                    put_str(out, &session.program);
                    put_str(out, &session.title);
                }
            }),
            Self::Done => frame(out, 69, |_| {}),
            Self::Refused(why) => frame(out, 70, |out| {
                out.extend_from_slice(cut(why, REFUSAL_MAX).as_bytes());
            }),
        }
    }
}

impl<'a> ToClient<'a> {
    /// Read the message in a frame of kind carrying payload.
    pub(super) fn decode(kind: u8, payload: &'a [u8]) -> Result<Self> {
        let mut fields = Fields { rest: payload };
        let message = match kind {
            64 => Self::Welcome {
                revision: fields.u32()?,
                pid: fields.u32()?,
            },
            65 => Self::Output(fields.remaining()),
            66 => Self::Ended,
            67 => Self::Detached(match fields.u8()? {
                1 => DetachReason::TakenOver,
                2 => DetachReason::Requested,
                other => return Err(Error::msg(format!("unknown detach reason {other}"))),
            }),
            68 => {
                let mut sessions = Vec::new();
                while !fields.rest.is_empty() {
                    sessions.push(SessionInfo {
                        name: fields.str()?.to_string(),
                        cols: fields.u16()?,
                        rows: fields.u16()?,
                        attached: fields.u8()? != 0,
                        started: fields.u64()?,
                        program: fields.str()?.to_string(),
                        title: fields.str()?.to_string(),
                    });
                }
                Self::Sessions(sessions)
            }
            69 => Self::Done,
            70 => Self::Refused(fields.remaining_str()?),
            _ => return Err(Error::msg(format!("unknown reply {kind}"))),
        };
        // A welcome may grow fields in a later revision; nothing else may carry extra.
        if kind != 64 {
            fields.finish()?;
        }
        Ok(message)
    }
}

/// Append a frame of kind whose payload is whatever body appends.
fn frame(out: &mut Vec<u8>, kind: u8, body: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.push(kind);
    out.extend_from_slice(&[0; HEADER - 1]);
    body(out);
    let len = out.len().saturating_sub(start + HEADER);
    debug_assert!(len <= PAYLOAD_MAX, "a {len} byte payload in one frame");
    if let Some(slot) = out.get_mut(start + 1..start + HEADER) {
        slot.copy_from_slice(&(len as u32).to_le_bytes());
    }
}

fn put_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// A string behind its length. One too long for the length field is cut at a character
/// boundary, which only a title can reach.
fn put_str(out: &mut Vec<u8>, value: &str) {
    let value = cut(value, usize::from(u16::MAX));
    put_u16(out, value.len() as u16);
    out.extend_from_slice(value.as_bytes());
}

/// The longest prefix of value that is at most max bytes and ends at a character
/// boundary.
fn cut(value: &str, max: usize) -> &str {
    let mut len = value.len().min(max);
    while !value.is_char_boundary(len) {
        len -= 1;
    }
    value.get(..len).unwrap_or_default()
}

/// A payload being read field by field.
struct Fields<'a> {
    rest: &'a [u8],
}

impl<'a> Fields<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let (head, rest) = self
            .rest
            .split_at_checked(len)
            .ok_or_else(|| Error::msg("a frame ended inside a field"))?;
        self.rest = rest;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(u8::from_le_bytes(self.array()?))
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// A string behind its length.
    fn str(&mut self) -> Result<&'a str> {
        let len = usize::from(self.u16()?);
        text(self.take(len)?)
    }

    /// Everything left, for the field a message ends with.
    fn remaining(&mut self) -> &'a [u8] {
        std::mem::take(&mut self.rest)
    }

    fn remaining_str(&mut self) -> Result<&'a str> {
        text(self.remaining())
    }

    fn finish(&self) -> Result<()> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(Error::msg("a frame carried more than its fields"))
        }
    }
}

fn text(bytes: &[u8]) -> Result<&str> {
    std::str::from_utf8(bytes).map_err(|_| Error::msg("a frame's text is not UTF-8"))
}

/// The bytes received on a connection, handed back one whole frame at a time.
#[derive(Default)]
pub(super) struct FrameReader {
    buf: Vec<u8>,
    /// Where the first frame not yet handed out starts.
    start: usize,
}

impl FrameReader {
    /// Add bytes as they were read from the connection.
    pub(super) fn push(&mut self, bytes: &[u8]) {
        if self.start > 0 {
            self.buf.drain(..self.start.min(self.buf.len()));
            self.start = 0;
        }
        self.buf.extend_from_slice(bytes);
    }

    /// The next whole frame as its kind and payload, or None until the rest of it
    /// arrives. A frame announcing more than the payload limit is an error, and the
    /// connection it came from is no longer in step.
    pub(super) fn next_frame(&mut self) -> Result<Option<(u8, &[u8])>> {
        let Some((kind, payload)) = self.whole_frame()? else {
            return Ok(None);
        };
        self.start = payload.end;
        Ok(self.buf.get(payload).map(|payload| (kind, payload)))
    }

    /// Whether the next call to next_frame has a frame to hand out.
    pub(super) fn has_frame(&self) -> Result<bool> {
        Ok(self.whole_frame()?.is_some())
    }

    /// The kind of the first frame not yet handed out and where its payload lies, once
    /// all of it has arrived.
    fn whole_frame(&self) -> Result<Option<(u8, std::ops::Range<usize>)>> {
        let pending = self.buf.get(self.start..).unwrap_or_default();
        let Some(&[kind, a, b, c, d]) = pending.first_chunk::<HEADER>() else {
            return Ok(None);
        };
        let len = u32::from_le_bytes([a, b, c, d]) as usize;
        if len > PAYLOAD_MAX {
            return Err(Error::msg(format!("a frame announced {len} bytes")));
        }
        let begin = self.start + HEADER;
        let payload = begin..begin + len;
        Ok((payload.end <= self.buf.len()).then_some((kind, payload)))
    }
}

#[cfg(test)]
mod tests {
    use crate::server::wire::*;

    fn to_server_round_trip(message: ToServer<'_>) {
        let mut bytes = Vec::new();
        message.encode(&mut bytes);
        let mut reader = FrameReader::default();
        reader.push(&bytes);
        let (kind, payload) = reader
            .next_frame()
            .expect("in step")
            .expect("a whole frame");
        assert_eq!(ToServer::decode(kind, payload).expect("decodes"), message);
    }

    fn to_client_round_trip(message: ToClient<'_>) {
        let mut bytes = Vec::new();
        message.encode(&mut bytes);
        let mut reader = FrameReader::default();
        reader.push(&bytes);
        let (kind, payload) = reader
            .next_frame()
            .expect("in step")
            .expect("a whole frame");
        assert_eq!(ToClient::decode(kind, payload).expect("decodes"), message);
    }

    #[test]
    fn a_refusal_longer_than_its_bound_is_cut_at_a_character() {
        // A refusal that quotes a frame-sized name still fits a frame, and what is
        // left of it is whole characters.
        let why = "é".repeat(PAYLOAD_MAX);
        let mut frame = Vec::new();
        ToClient::Refused(&why).encode(&mut frame);
        assert_eq!(frame.len(), HEADER + REFUSAL_MAX);
        let mut reader = FrameReader::default();
        reader.push(&frame);
        let (kind, payload) = reader.next_frame().expect("a frame").expect("whole");
        let ToClient::Refused(text) = ToClient::decode(kind, payload).expect("decodes") else {
            panic!("not a refusal");
        };
        assert_eq!(text, "é".repeat(REFUSAL_MAX / 2));
    }

    #[test]
    fn every_request_reads_back_as_it_was_written() {
        to_server_round_trip(ToServer::Hello { revision: 7 });
        to_server_round_trip(ToServer::Attach {
            name: "main",
            cols: 213,
            rows: 57,
        });
        to_server_round_trip(ToServer::Input(b"ls -la\r\x1b[A\x00\xff"));
        to_server_round_trip(ToServer::Input(b""));
        to_server_round_trip(ToServer::Resize { cols: 80, rows: 24 });
        to_server_round_trip(ToServer::List);
        to_server_round_trip(ToServer::Kill { name: "build" });
        to_server_round_trip(ToServer::Detach { name: "main" });
    }

    #[test]
    fn every_reply_reads_back_as_it_was_written() {
        to_client_round_trip(ToClient::Welcome {
            revision: 3,
            pid: 4321,
        });
        to_client_round_trip(ToClient::Output(b"\x1b[31mred\x1b[0m\r\n"));
        to_client_round_trip(ToClient::Ended);
        to_client_round_trip(ToClient::Detached(DetachReason::TakenOver));
        to_client_round_trip(ToClient::Detached(DetachReason::Requested));
        to_client_round_trip(ToClient::Sessions(Vec::new()));
        to_client_round_trip(ToClient::Sessions(vec![
            SessionInfo {
                name: "main".to_string(),
                cols: 120,
                rows: 40,
                attached: true,
                started: 1_800_000_000,
                program: "vim".to_string(),
                title: "\u{4e16}\u{754c} vim".to_string(),
            },
            SessionInfo {
                name: "build".to_string(),
                cols: 80,
                rows: 24,
                attached: false,
                started: 0,
                program: String::new(),
                title: String::new(),
            },
        ]));
        to_client_round_trip(ToClient::Done);
        to_client_round_trip(ToClient::Refused("no session named build"));
    }

    #[test]
    fn frames_come_out_whole_however_the_bytes_arrive() {
        let mut bytes = Vec::new();
        ToServer::Input(b"first").encode(&mut bytes);
        ToServer::Resize { cols: 9, rows: 3 }.encode(&mut bytes);
        ToServer::Input(b"second").encode(&mut bytes);

        let mut reader = FrameReader::default();
        let mut seen = Vec::new();
        for byte in &bytes {
            reader.push(std::slice::from_ref(byte));
            while let Some((kind, payload)) = reader.next_frame().expect("in step") {
                seen.push(format!(
                    "{:?}",
                    ToServer::decode(kind, payload).expect("decodes")
                ));
            }
        }
        assert_eq!(
            seen,
            [
                "Input([102, 105, 114, 115, 116])",
                "Resize { cols: 9, rows: 3 }",
                "Input([115, 101, 99, 111, 110, 100])",
            ]
        );
    }

    #[test]
    fn a_frame_announcing_too_much_is_refused_before_it_is_buffered() {
        let mut reader = FrameReader::default();
        let len = (PAYLOAD_MAX as u32 + 1).to_le_bytes();
        reader.push(&[3, len[0], len[1], len[2], len[3]]);
        assert!(reader.next_frame().is_err());

        // The largest allowed payload is still a frame.
        let mut bytes = Vec::new();
        ToClient::Output(&vec![b'x'; PAYLOAD_MAX]).encode(&mut bytes);
        let mut reader = FrameReader::default();
        reader.push(&bytes);
        let (_, payload) = reader
            .next_frame()
            .expect("in step")
            .expect("a whole frame");
        assert_eq!(payload.len(), PAYLOAD_MAX);
    }

    #[test]
    fn malformed_payloads_are_errors() {
        // An unknown kind, a field cut short, bytes past the last field, text that is
        // not UTF-8, and a reason that does not exist.
        assert!(ToServer::decode(99, b"").is_err());
        assert!(ToServer::decode(4, &[80, 0, 24]).is_err());
        assert!(ToServer::decode(4, &[80, 0, 24, 0, 1]).is_err());
        assert!(ToServer::decode(6, &[0xff, 0xfe]).is_err());
        assert!(ToClient::decode(99, b"").is_err());
        assert!(ToClient::decode(67, &[9]).is_err());
        assert!(ToClient::decode(68, &[4, 0, b'm', b'a']).is_err());
    }

    #[test]
    fn a_hello_and_its_welcome_read_with_fields_a_later_revision_added() {
        assert_eq!(
            ToServer::decode(1, &[9, 0, 0, 0, 1, 2, 3]).expect("decodes"),
            ToServer::Hello { revision: 9 }
        );
        assert_eq!(
            ToClient::decode(64, &[9, 0, 0, 0, 5, 0, 0, 0, 1, 2, 3]).expect("decodes"),
            ToClient::Welcome {
                revision: 9,
                pid: 5
            }
        );
    }

    #[test]
    fn a_title_too_long_for_its_length_field_is_cut_at_a_character() {
        // Three-byte characters, so the cut cannot land on the 65535th byte.
        let title = "\u{4e16}".repeat(30_000);
        let mut bytes = Vec::new();
        ToClient::Sessions(vec![SessionInfo {
            name: "main".to_string(),
            cols: 1,
            rows: 1,
            attached: false,
            started: 0,
            program: String::new(),
            title,
        }])
        .encode(&mut bytes);
        let mut reader = FrameReader::default();
        reader.push(&bytes);
        let (kind, payload) = reader
            .next_frame()
            .expect("in step")
            .expect("a whole frame");
        let ToClient::Sessions(sessions) = ToClient::decode(kind, payload).expect("decodes") else {
            panic!("a session list");
        };
        assert_eq!(sessions[0].title.chars().count(), 21_845);
    }
}

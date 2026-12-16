use std::io::Write;
use std::process::ExitCode;

use bnkterm::server::{self, Command, SESSION_VAR};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let inside = std::env::var(SESSION_VAR).ok();
    match Command::parse(&args, inside.as_deref()).and_then(server::run) {
        Ok(code) => code,
        Err(error) => {
            // Nothing is left to do about an error stream that cannot be written to.
            let _ = writeln!(std::io::stderr(), "bnkterm-server: {error}");
            ExitCode::FAILURE
        }
    }
}

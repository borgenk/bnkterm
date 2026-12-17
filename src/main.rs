use bnkterm::app;
use bnkterm::cli::{Invocation, Mode, USAGE};

fn main() {
    let stats_env = std::env::var_os("BNKTERM_STATS").is_some();
    let invocation = match Invocation::parse(std::env::args().skip(1), stats_env) {
        Ok(invocation) => invocation,
        Err(arg) => {
            eprintln!("bnkterm: cannot use the argument {arg:?}; {USAGE}");
            std::process::exit(2);
        }
    };
    // SAFETY: nothing above starts a thread.
    let result = match invocation.mode {
        Mode::GpuProbe => app::gpu_probe(),
        Mode::Demo => unsafe { app::run_demo(invocation.verbosity) },
        Mode::Run => unsafe { app::run(invocation.verbosity, invocation.restore) },
    };
    if let Err(e) = result {
        eprintln!("bnkterm: {e}");
        std::process::exit(1);
    }
}

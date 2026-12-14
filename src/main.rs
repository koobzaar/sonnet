#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use clap::Parser;
use whisper_shell::cli::{run, Cli};

#[cfg(windows)]
fn attach_parent_console_for_cli() {
    let args: Vec<String> = std::env::args().collect();
    // Keep pure GUI invocations completely console-free.
    let is_gui_launch = args.len() <= 1 || args.iter().any(|a| a == "--gui");
    if !is_gui_launch {
        unsafe {
            use windows::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

fn main() {
    #[cfg(windows)]
    attach_parent_console_for_cli();

    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        eprintln!("Error: {err:#}");
        std::process::exit(1);
    }
}

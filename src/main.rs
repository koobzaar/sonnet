#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use clap::Parser;
use sonnet::cli::{run, Cli};

fn is_gui_invocation() -> bool {
    let args: Vec<String> = std::env::args().collect();
    args.len() <= 1 || args.iter().any(|a| a == "--gui")
}

#[cfg(windows)]
fn attach_parent_console_for_cli(is_gui: bool) {
    if !is_gui {
        unsafe {
            use windows::Win32::System::Console::{AttachConsole, ATTACH_PARENT_PROCESS};
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

#[cfg(windows)]
fn show_windows_error_dialog(message: &str) {
    use windows::core::{w, HSTRING};
    use windows::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};
    let text = HSTRING::from(message);
    unsafe {
        MessageBoxW(None, &text, w!("Sonnet"), MB_OK | MB_ICONERROR);
    }
}

fn main() {
    let is_gui = is_gui_invocation();

    #[cfg(windows)]
    attach_parent_console_for_cli(is_gui);

    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) => {
            if is_gui {
                #[cfg(windows)]
                show_windows_error_dialog(&err.to_string());
                #[cfg(not(windows))]
                eprintln!("{err}");
                std::process::exit(err.exit_code());
            } else {
                err.exit();
            }
        }
    };

    if let Err(err) = run(cli) {
        let msg = format!("{err:#}");
        if is_gui {
            #[cfg(windows)]
            show_windows_error_dialog(&msg);
            #[cfg(not(windows))]
            eprintln!("Error: {msg}");
        } else {
            eprintln!("Error: {msg}");
        }
        std::process::exit(1);
    }
}

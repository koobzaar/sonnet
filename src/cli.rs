use crate::audio::decode_to_whisper_pcm;
use crate::config::AppConfig;
use crate::models::{
    ensure_model_downloaded, format_bytes, models_dir, remove_model, WhisperModel,
};
use crate::output::{write_outputs, OutputFormat};
use crate::registry::{install_context_menu, query_status, uninstall_context_menu};
use crate::transcribe::{transcribe_samples, TranscribeOptions};
use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use std::io::{self, Write};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "whisper-shell",
    version,
    about = "Windows right-click context menu to transcribe audio & video locally using OpenAI Whisper"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Install the Windows Explorer right-click "Transcribe with Whisper" menu (no admin needed)
    Install {
        /// Point the context menu to the current executable path instead of copying to %LOCALAPPDATA%
        #[arg(long)]
        in_place: bool,
    },
    /// Remove the Windows Explorer right-click menu entries
    Uninstall,
    /// Show installation status, configuration, and cached Whisper models
    Status,
    /// Transcribe an audio or video file locally using OpenAI Whisper
    Transcribe(TranscribeArgs),
    /// Manage local OpenAI Whisper models
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// View or update persistent defaults (output formats, language, threads)
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
}

#[derive(Debug, Args)]
pub struct TranscribeArgs {
    /// Path to the audio or video file to transcribe
    pub file: PathBuf,

    /// Whisper precision level to use
    #[arg(short, long, value_enum, default_value_t = WhisperModel::Small)]
    pub model: WhisperModel,

    /// Comma-separated output formats (e.g. txt,srt,vtt). Defaults to saved config.
    #[arg(short, long, value_enum, value_delimiter = ',')]
    pub format: Option<Vec<OutputFormat>>,

    /// Spoken language code (e.g. en, pt, es) or 'auto' for auto-detection
    #[arg(short, long)]
    pub language: Option<String>,

    /// Translate spoken audio into English
    #[arg(long)]
    pub translate: Option<bool>,

    /// Number of CPU threads to use
    #[arg(short = 'j', long)]
    pub threads: Option<usize>,

    /// Wait for Enter before exiting (used when launched from Windows Explorer)
    #[arg(long)]
    pub pause: bool,
}

#[derive(Debug, Subcommand)]
pub enum ModelsAction {
    /// List available Whisper precision levels and whether they are cached locally
    List,
    /// Pre-download a Whisper precision model
    Download {
        #[arg(value_enum)]
        model: WhisperModel,
    },
    /// Delete a cached Whisper model from disk
    Remove {
        #[arg(value_enum)]
        model: WhisperModel,
    },
}

#[derive(Debug, Subcommand)]
pub enum ConfigAction {
    /// Display current saved configuration
    Show,
    /// Update default configuration options
    Set {
        /// Default output formats (comma-separated: txt,srt,vtt)
        #[arg(long, value_enum, value_delimiter = ',')]
        formats: Option<Vec<OutputFormat>>,
        /// Default language ('auto' or ISO-639-1 code like 'en', 'pt')
        #[arg(long)]
        language: Option<String>,
        /// Translate speech to English by default
        #[arg(long)]
        translate: Option<bool>,
        /// Default CPU thread count (0 resets to automatic)
        #[arg(long)]
        threads: Option<usize>,
    },
}

pub fn run(cli: Cli) -> Result<()> {
    match cli.command {
        None => run_interactive_wizard(),
        Some(Commands::Install { in_place }) => cmd_install(in_place),
        Some(Commands::Uninstall) => cmd_uninstall(),
        Some(Commands::Status) => cmd_status(),
        Some(Commands::Transcribe(args)) => {
            let pause = args.pause;
            let result = cmd_transcribe(args);
            if pause {
                if let Err(ref err) = result {
                    eprintln!("\nError: {err:#}");
                }
                wait_for_enter();
            }
            result
        }
        Some(Commands::Models { action }) => match action {
            ModelsAction::List => cmd_models_list(),
            ModelsAction::Download { model } => {
                ensure_model_downloaded(model)?;
                Ok(())
            }
            ModelsAction::Remove { model } => {
                if remove_model(model)? {
                    println!("Removed cached model '{}'.", model.id());
                } else {
                    println!("Model '{}' is not currently downloaded.", model.id());
                }
                Ok(())
            }
        },
        Some(Commands::Config { action }) => match action {
            ConfigAction::Show => cmd_config_show(),
            ConfigAction::Set {
                formats,
                language,
                translate,
                threads,
            } => cmd_config_set(formats, language, translate, threads),
        },
    }
}

fn cmd_install(in_place: bool) -> Result<()> {
    let exe_path = install_context_menu(in_place)?;
    let exts = crate::registry::all_supported_extensions();
    println!("Installed 'Transcribe with Whisper' right-click context menu!");
    println!("  Executable : {}", exe_path.display());
    println!("  Extensions : {} audio & video formats", exts.len());
    println!("  Precision  : Tiny, Base, Small, Medium, Large v3 Turbo, Large v3");
    println!();
    println!("Tip (Windows 11): Right-click any audio/video file -> 'Show more options'");
    println!("(or press Shift + Right-Click) -> 'Transcribe with Whisper'.");
    Ok(())
}

fn cmd_uninstall() -> Result<()> {
    let removed = uninstall_context_menu()?;
    if removed > 0 {
        println!(
            "Uninstalled 'Transcribe with Whisper' context menu ({removed} extension entries removed)."
        );
    } else {
        println!("Context menu was not installed (no registry entries found).");
    }
    Ok(())
}

fn cmd_status() -> Result<()> {
    let status = query_status()?;
    let cfg = AppConfig::load()?;
    let formats_str = format_list(&cfg.formats);

    println!("whisper-shell v{}", env!("CARGO_PKG_VERSION"));
    println!("--------------------------------------------------");
    if status.registered_extensions > 0 {
        println!(
            "Context menu : Installed ({}/{} extensions)",
            status.registered_extensions, status.total_extensions
        );
        if let Some(cmd) = &status.registered_command {
            println!("Sample cmd   : {cmd}");
        }
    } else {
        println!("Context menu : Not installed");
    }
    println!(
        "App binary   : {} ({})",
        status.installed_exe_path.display(),
        if status.installed_exe_exists {
            "present"
        } else {
            "not copied yet"
        }
    );
    println!("Outputs      : {formats_str}");
    println!("Language     : {}", cfg.language);
    println!("Translate    : {}", cfg.translate);
    println!("Models dir   : {}", models_dir()?.display());
    println!();
    cmd_models_list()?;
    Ok(())
}

fn cmd_transcribe(args: TranscribeArgs) -> Result<()> {
    let cfg = AppConfig::load()?;
    let formats = args
        .format
        .filter(|f| !f.is_empty())
        .unwrap_or(cfg.formats);
    let language = args.language.unwrap_or(cfg.language);
    let translate = args.translate.unwrap_or(cfg.translate);
    let threads = args.threads.or(cfg.threads);

    println!("==================================================");
    println!("  whisper-shell — Local OpenAI Whisper");
    println!("==================================================");
    println!("  File      : {}", args.file.display());
    println!("  Precision : {} ({})", args.model.id(), args.model.description());
    println!("  Language  : {language}");
    println!("  Formats   : {}", format_list(&formats));
    println!();

    // 1. Ensure Whisper model is cached locally
    let model_path = ensure_model_downloaded(args.model)?;

    // 2. Decode audio/video to 16 kHz mono f32 PCM
    println!("Extracting audio...");
    let decoded = decode_to_whisper_pcm(&args.file)?;
    println!(
        "  Decoded {:.1}s of audio via {}",
        decoded.duration_secs, decoded.backend
    );

    // 3. Run OpenAI Whisper transcription
    println!("Running Whisper '{}' model...", args.model.id());
    let options = TranscribeOptions {
        language: Some(language),
        translate,
        threads,
        show_progress: true,
    };
    let result = transcribe_samples(&model_path, &decoded.samples, &options)?;

    // 4. Write output files next to the input media file
    let written = write_outputs(&args.file, &result.segments, &formats)?;

    println!();
    println!("Transcription complete!");
    if let Some(lang) = &result.detected_language {
        println!("  Detected language : {lang}");
    }
    println!("  Segments          : {}", result.segments.len());
    println!("  Elapsed           : {:.2}s", result.elapsed_secs);
    for path in &written {
        println!("  Saved             : {}", path.display());
    }

    if result.segments.is_empty() {
        println!("  Note: No speech was detected in this file.");
    }

    Ok(())
}

fn cmd_models_list() -> Result<()> {
    println!("Whisper Precision Levels:");
    for model in WhisperModel::ALL {
        let state = match model.local_size_bytes()? {
            Some(bytes) if bytes > 0 => format!("downloaded ({})", format_bytes(bytes)),
            _ => format!("not downloaded ({})", model.size_hint()),
        };
        println!(
            "  {:<15} {:<26} {}",
            model.id(),
            state,
            model.description()
        );
    }
    Ok(())
}

fn cmd_config_show() -> Result<()> {
    let cfg = AppConfig::load()?;
    let path = AppConfig::config_path()?;
    println!("Config path : {}", path.display());
    println!("Formats     : {}", format_list(&cfg.formats));
    println!("Language    : {}", cfg.language);
    println!("Translate   : {}", cfg.translate);
    println!(
        "Threads     : {}",
        cfg.threads
            .map(|t| t.to_string())
            .unwrap_or_else(|| "auto".to_string())
    );
    Ok(())
}

fn cmd_config_set(
    formats: Option<Vec<OutputFormat>>,
    language: Option<String>,
    translate: Option<bool>,
    threads: Option<usize>,
) -> Result<()> {
    let mut cfg = AppConfig::load()?;
    if let Some(f) = formats {
        if !f.is_empty() {
            cfg.formats = f;
        }
    }
    if let Some(lang) = language {
        cfg.language = if lang.trim().is_empty() {
            "auto".to_string()
        } else {
            lang.trim().to_string()
        };
    }
    if let Some(tr) = translate {
        cfg.translate = tr;
    }
    if let Some(th) = threads {
        cfg.threads = if th == 0 { None } else { Some(th) };
    }
    let path = cfg.save()?;
    println!("Saved configuration to {}", path.display());
    cmd_config_show()
}

fn run_interactive_wizard() -> Result<()> {
    loop {
        let status = query_status()?;
        let cfg = AppConfig::load()?;
        println!();
        println!("==================================================");
        println!("  whisper-shell v{} — Local OpenAI Whisper", env!("CARGO_PKG_VERSION"));
        println!("==================================================");
        if status.registered_extensions > 0 {
            println!(
                "  Context menu : Installed ({}/{} extensions)",
                status.registered_extensions, status.total_extensions
            );
        } else {
            println!("  Context menu : Not installed");
        }
        println!("  Outputs      : {}", format_list(&cfg.formats));
        println!("  Language     : {}", cfg.language);
        println!("  Models dir   : {}", models_dir()?.display());
        println!();
        println!("  1) Install right-click context menu");
        println!("  2) Uninstall right-click context menu");
        println!("  3) Configure output formats (txt / srt / vtt)");
        println!("  4) Set default language (auto, en, pt, es, ...)");
        println!("  5) Pre-download a Whisper model");
        println!("  6) List Whisper models");
        println!("  0) Exit");
        println!();

        let choice = prompt("Choose an option [0-6]: ")?;
        println!();
        match choice.as_str() {
            "1" => {
                if let Err(err) = cmd_install(false) {
                    eprintln!("Error: {err:#}");
                }
            }
            "2" => {
                if let Err(err) = cmd_uninstall() {
                    eprintln!("Error: {err:#}");
                }
            }
            "3" => {
                println!("Available formats: txt, srt, vtt");
                println!("Examples: 'txt' or 'txt,srt' or 'txt,srt,vtt'");
                let input = prompt("Output formats: ")?;
                let parsed: Vec<OutputFormat> = input
                    .split(',')
                    .filter_map(|part| match part.trim().to_lowercase().as_str() {
                        "txt" => Some(OutputFormat::Txt),
                        "srt" => Some(OutputFormat::Srt),
                        "vtt" => Some(OutputFormat::Vtt),
                        _ => None,
                    })
                    .collect();
                if parsed.is_empty() {
                    println!("No valid formats entered; keeping existing setting.");
                } else if let Err(err) = cmd_config_set(Some(parsed), None, None, None) {
                    eprintln!("Error: {err:#}");
                }
            }
            "4" => {
                let lang = prompt("Default language code ('auto', 'en', 'pt', 'es', ...): ")?;
                if !lang.is_empty() {
                    if let Err(err) = cmd_config_set(None, Some(lang), None, None) {
                        eprintln!("Error: {err:#}");
                    }
                }
            }
            "5" => {
                for (idx, m) in WhisperModel::ALL.iter().enumerate() {
                    println!("  {}) {} — {}", idx + 1, m.menu_label(), m.description());
                }
                let pick = prompt("Select model to download [1-6, or Enter to cancel]: ")?;
                if let Ok(num) = pick.parse::<usize>() {
                    if let Some(&model) = WhisperModel::ALL.get(num.wrapping_sub(1)) {
                        if let Err(err) = ensure_model_downloaded(model) {
                            eprintln!("Error: {err:#}");
                        }
                    }
                }
            }
            "6" => {
                if let Err(err) = cmd_models_list() {
                    eprintln!("Error: {err:#}");
                }
            }
            "0" | "q" | "quit" | "exit" => break,
            _ => println!("Unknown option '{choice}'."),
        }
    }
    Ok(())
}

fn format_list(formats: &[OutputFormat]) -> String {
    formats
        .iter()
        .map(|f| f.extension())
        .collect::<Vec<_>>()
        .join(", ")
}

fn prompt(label: &str) -> Result<String> {
    print!("{label}");
    io::stdout().flush().context("Failed flushing stdout")?;
    let mut line = String::new();
    io::stdin()
        .read_line(&mut line)
        .context("Failed reading input")?;
    Ok(line.trim().to_string())
}

fn wait_for_enter() {
    println!();
    print!("Press Enter to close...");
    let _ = io::stdout().flush();
    let mut buf = String::new();
    let _ = io::stdin().read_line(&mut buf);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_transcribe_cli_arguments() {
        let cli = Cli::try_parse_from([
            "whisper-shell",
            "transcribe",
            "C:\\video.mp4",
            "--model",
            "large-v3-turbo",
            "--format",
            "txt,srt",
            "--language",
            "pt",
            "--pause",
        ])
        .expect("should parse transcribe args");

        match cli.command {
            Some(Commands::Transcribe(args)) => {
                assert_eq!(args.file, PathBuf::from("C:\\video.mp4"));
                assert_eq!(args.model, WhisperModel::LargeV3Turbo);
                assert_eq!(args.format, Some(vec![OutputFormat::Txt, OutputFormat::Srt]));
                assert_eq!(args.language.as_deref(), Some("pt"));
                assert!(args.pause);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parses_no_args_as_interactive_mode() {
        let cli = Cli::try_parse_from(["whisper-shell"]).expect("should parse empty args");
        assert!(cli.command.is_none());
    }
}

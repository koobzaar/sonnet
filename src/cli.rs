use crate::audio::decode_to_whisper_pcm;
use crate::config::AppConfig;
use crate::gui::{run_installer_gui, run_transcribe_gui};
use crate::language::{is_supported_language, normalize_language_code};
use crate::models::{
    ensure_model_downloaded, format_bytes, models_dir, remove_model, WhisperModel,
};
use crate::output::{write_outputs, OutputFormat};
use crate::registry::{install_context_menu, query_status, uninstall_context_menu};
use crate::transcribe::{
    hardware_summary, select_accelerator, transcribe_samples, TranscribeOptions,
};
use anyhow::{bail, Result};
use clap::{Args, Parser, Subcommand};
use std::io::{self, Write};
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "sonnet",
    version,
    about = "Right-click any audio or video file on Windows to transcribe locally using OpenAI Whisper"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Add the Windows Explorer right-click "Transcribe with Sonnet" menu (no admin needed)
    Install {
        /// Point the context menu to the current executable path instead of copying to %LOCALAPPDATA%
        #[arg(long)]
        in_place: bool,
    },
    /// Remove the Windows Explorer right-click menu entries
    Uninstall,
    /// Show installation status, GPU/CPU accelerator, configuration, and cached Whisper models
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

#[derive(Debug, Clone, Args)]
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
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub translate: Option<bool>,

    /// Number of CPU threads to use
    #[arg(short = 'j', long)]
    pub threads: Option<usize>,

    /// Force CPU execution even when a compatible GPU is available
    #[arg(long)]
    pub cpu: bool,

    /// Show native GUI progress window instead of terminal output (used by Explorer context menu)
    #[arg(long)]
    pub gui: bool,

    /// Wait for Enter before exiting in CLI mode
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
        /// Ask/confirm language in the transcription window before starting
        #[arg(long)]
        ask_language: Option<bool>,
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
        None => run_installer_gui(),
        Some(Commands::Install { in_place }) => cmd_install(in_place),
        Some(Commands::Uninstall) => cmd_uninstall(),
        Some(Commands::Status) => cmd_status(),
        Some(Commands::Transcribe(args)) => {
            if args.gui {
                run_transcribe_gui(args)
            } else {
                let pause = args.pause;
                let result = cmd_transcribe_cli(args);
                if pause {
                    if let Err(ref err) = result {
                        eprintln!("\nError: {err:#}");
                    }
                    wait_for_enter();
                }
                result
            }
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
                ask_language,
                translate,
                threads,
            } => cmd_config_set(formats, language, ask_language, translate, threads),
        },
    }
}

fn cmd_install(in_place: bool) -> Result<()> {
    let exe_path = install_context_menu(in_place)?;
    let exts = crate::registry::all_supported_extensions();
    println!("Added 'Transcribe with Sonnet' to Windows Explorer right-click menu!");
    println!("  Executable  : {}", exe_path.display());
    println!("  Accelerator : {}", hardware_summary());
    println!("  Extensions  : {} audio & video formats", exts.len());
    println!("  Precision   : Tiny, Base, Small, Medium, Large v3 Turbo, Large v3");
    println!();
    println!("Tip (Windows 11): Right-click any audio/video file -> 'Show more options'");
    println!("(or press Shift + Right-Click) -> 'Transcribe with Sonnet'.");
    Ok(())
}

fn cmd_uninstall() -> Result<()> {
    let removed = uninstall_context_menu()?;
    if removed > 0 {
        println!(
            "Removed 'Transcribe with Sonnet' from right-click menu ({removed} extension entries removed)."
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

    println!("Sonnet v{}", env!("CARGO_PKG_VERSION"));
    println!("--------------------------------------------------");
    println!("Accelerator  : {}", hardware_summary());
    if status.registered_extensions > 0 {
        let ver_str = status
            .installed_version
            .as_deref()
            .map(|v| format!("v{v}"))
            .unwrap_or_else(|| "v0.1.0 (legacy)".to_string());
        println!(
            "Context menu : Installed {ver_str} ({}/{} extensions)",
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
    println!("Ask language : {}", cfg.ask_language);
    println!("Translate    : {}", cfg.translate);
    println!("Models dir   : {}", models_dir()?.display());
    println!();
    cmd_models_list()?;
    Ok(())
}

fn cmd_transcribe_cli(args: TranscribeArgs) -> Result<()> {
    let cfg = AppConfig::load()?;
    let formats = args
        .format
        .filter(|f| !f.is_empty())
        .unwrap_or(cfg.formats);
    let language = args.language.unwrap_or(cfg.language);
    if !is_supported_language(&language) {
        bail!(
            "Unsupported Whisper language '{}'. Use 'auto' or an ISO-639-1 code like 'en', 'pt', 'es'.",
            language.trim()
        );
    }
    let language = normalize_language_code(&language);
    let translate = args.translate.unwrap_or(cfg.translate);
    let threads = args.threads.or(cfg.threads);
    let planned_accel = select_accelerator(Some(args.model), args.cpu, threads);

    println!("==================================================");
    println!("  Sonnet | Local OpenAI Whisper");
    println!("==================================================");
    println!("  File        : {}", args.file.display());
    println!(
        "  Precision   : {} ({})",
        args.model.id(),
        args.model.description()
    );
    println!("  Accelerator : {}", planned_accel.short_label());
    println!("  Language    : {language}");
    println!("  Formats     : {}", format_list(&formats));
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
        model: Some(args.model),
        language: Some(language),
        translate,
        threads,
        force_cpu: args.cpu,
        show_cli_progress: true,
        on_progress: None,
        on_segment: None,
        cancel: None,
    };
    let result = transcribe_samples(&model_path, &decoded.samples, &options)?;

    // 4. Write output files next to the input media file
    let written = write_outputs(&args.file, &result.segments, &formats)?;

    println!();
    println!("Transcription complete!");
    println!("  Engine            : {}", result.accelerator.short_label());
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
    println!("Ask language: {}", cfg.ask_language);
    if !cfg.recent_languages.is_empty() {
        let ranked = crate::config::ranked_recent_languages(&cfg.recent_languages);
        println!("Recent langs: {}", ranked.join(", "));
    }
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
    ask_language: Option<bool>,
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
        if !is_supported_language(&lang) {
            bail!(
                "Unsupported Whisper language '{}'. Use 'auto' or an ISO-639-1 code like 'en', 'pt', 'es'.",
                lang.trim()
            );
        }
        cfg.language = normalize_language_code(&lang);
        // Explicit CLI config override resets learned history so the chosen default takes effect immediately.
        cfg.recent_languages.clear();
    }
    if let Some(ask) = ask_language {
        cfg.ask_language = ask;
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

fn format_list(formats: &[OutputFormat]) -> String {
    formats
        .iter()
        .map(|f| f.extension())
        .collect::<Vec<_>>()
        .join(", ")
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
            "sonnet",
            "transcribe",
            "C:\\video.mp4",
            "--model",
            "large-v3-turbo",
            "--format",
            "txt,srt",
            "--language",
            "pt",
            "--gui",
        ])
        .expect("should parse transcribe args");

        match cli.command {
            Some(Commands::Transcribe(args)) => {
                assert_eq!(args.file, PathBuf::from("C:\\video.mp4"));
                assert_eq!(args.model, WhisperModel::LargeV3Turbo);
                assert_eq!(args.format, Some(vec![OutputFormat::Txt, OutputFormat::Srt]));
                assert_eq!(args.language.as_deref(), Some("pt"));
                assert!(args.gui);
                assert!(!args.cpu);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parses_no_args_as_installer_gui_mode() {
        let cli = Cli::try_parse_from(["sonnet"]).expect("should parse empty args");
        assert!(cli.command.is_none());
    }
}

use crate::audio::{decode_to_whisper_pcm_with_cancel, DecodedAudio};
use crate::cli::TranscribeArgs;
use crate::config::AppConfig;
use crate::language::{
    all_languages, detect_system_language, language_display_name, language_label_with_code,
    normalize_language_code,
};
use crate::models::{ensure_model_downloaded_with_progress, format_bytes, WhisperModel};
use crate::output::{write_outputs, OutputFormat, TranscriptSegment};
use crate::registry::{install_context_menu, query_status, uninstall_context_menu};
use crate::transcribe::{
    hardware_summary, select_accelerator, transcribe_with_loaded_model, LoadedWhisperModel,
    TranscribeOptions,
};
use anyhow::{anyhow, Result};
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const ACCENT: egui::Color32 = egui::Color32::from_rgb(16, 163, 127);
const ACCENT_HOVER: egui::Color32 = egui::Color32::from_rgb(22, 186, 146);
const BG_DARK: egui::Color32 = egui::Color32::from_rgb(18, 20, 24);
const CARD_BG: egui::Color32 = egui::Color32::from_rgb(27, 31, 38);
const CARD_STROKE: egui::Color32 = egui::Color32::from_rgb(46, 53, 64);
const TEXT_MUTED: egui::Color32 = egui::Color32::from_rgb(154, 164, 178);
const DANGER: egui::Color32 = egui::Color32::from_rgb(214, 76, 76);

/// Opens the clean one-click "Add to Right-Click Menu" native window.
pub fn run_installer_gui() -> Result<()> {
    let viewport = egui::ViewportBuilder::default()
        .with_title("Sonnet")
        .with_inner_size([490.0, 395.0])
        .with_min_inner_size([460.0, 370.0])
        .with_icon(Arc::new(build_app_icon()));

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        centered: true,
        ..Default::default()
    };

    eframe::run_native(
        "Sonnet",
        options,
        Box::new(|cc| {
            apply_theme(&cc.egui_ctx);
            Ok(Box::new(InstallerApp::new()))
        }),
    )
    .map_err(|e| anyhow!("Failed to open installer window: {e}"))
}

/// Opens the native extraction & transcription progress window (no console shell!).
pub fn run_transcribe_gui(args: TranscribeArgs) -> Result<()> {
    let filename = args
        .file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("Media file")
        .to_string();
    let title = format!("Sonnet - {filename}");

    let viewport = egui::ViewportBuilder::default()
        .with_title(title.clone())
        .with_inner_size([620.0, 480.0])
        .with_min_inner_size([510.0, 400.0])
        .with_icon(Arc::new(build_app_icon()));

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        centered: true,
        ..Default::default()
    };

    eframe::run_native(
        &title,
        options,
        Box::new(move |cc| {
            apply_theme(&cc.egui_ctx);
            Ok(Box::new(TranscribeApp::start(args, cc.egui_ctx.clone())))
        }),
    )
    .map_err(|e| anyhow!("Failed to open transcription window: {e}"))
}

// ============================================================================
// Installer Window
// ============================================================================

struct InstallerApp {
    installed_count: usize,
    total_extensions: usize,
    installed_version: Option<String>,
    hardware: String,
    has_gpu: bool,
    config: AppConfig,
    config_existed: bool,
    quick_languages: Vec<String>,
    system_language: Option<String>,
    feedback: Option<(String, bool)>,
}

impl InstallerApp {
    fn new() -> Self {
        let status = query_status().ok();
        let installed_count = status.as_ref().map(|s| s.registered_extensions).unwrap_or(0);
        let total_extensions = status
            .as_ref()
            .map(|s| s.total_extensions)
            .unwrap_or_else(|| crate::registry::all_supported_extensions().len());
        let installed_version = status.and_then(|s| s.installed_version);
        let hardware = hardware_summary();
        let has_gpu = hardware.starts_with("GPU");
        let config_existed = AppConfig::exists().unwrap_or(false);
        let mut config = AppConfig::load().unwrap_or_default();
        let system_language = detect_system_language();
        if !config_existed {
            config.language = config.suggested_language(false);
        }
        let quick_languages = config.quick_pick_languages(config_existed, 4);

        Self {
            installed_count,
            total_extensions,
            installed_version,
            hardware,
            has_gpu,
            config,
            config_existed,
            quick_languages,
            system_language,
            feedback: None,
        }
    }

    fn refresh_status(&mut self) {
        if let Ok(status) = query_status() {
            self.installed_count = status.registered_extensions;
            self.total_extensions = status.total_extensions;
            self.installed_version = status.installed_version;
        }
    }

    fn needs_update(&self) -> bool {
        self.installed_count > 0
            && (self.installed_version.as_deref() != Some(env!("CARGO_PKG_VERSION"))
                || self.installed_count < self.total_extensions)
    }

    fn save_config(&mut self) {
        if self.config.formats.is_empty() {
            self.config.formats.push(OutputFormat::Txt);
        }
        match self.config.save() {
            Ok(_) => {
                self.config_existed = true;
                self.quick_languages = self.config.quick_pick_languages(true, 4);
            }
            Err(err) => {
                self.feedback = Some((format!("Could not save settings: {err:#}"), true));
            }
        }
    }
}

impl eframe::App for InstallerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(&ctx.style()).fill(BG_DARK).inner_margin(20.0))
            .show(ctx, |ui| {
                // Header
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Sonnet")
                            .size(22.0)
                            .strong()
                            .color(egui::Color32::WHITE),
                    );
                    ui.add_space(6.0);
                    pill_badge(
                        ui,
                        &format!("v{}", env!("CARGO_PKG_VERSION")),
                        egui::Color32::from_rgb(38, 44, 54),
                        TEXT_MUTED,
                    );
                });
                ui.add_space(2.0);
                ui.label(
                    egui::RichText::new(
                        "Right-click any video or audio file to transcribe locally with OpenAI Whisper.",
                    )
                    .size(13.0)
                    .color(TEXT_MUTED),
                );

                ui.add_space(14.0);

                // Hardware & Status Card
                card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Accelerator:").strong().size(13.0));
                        let (bg, fg) = if self.has_gpu {
                            (
                                egui::Color32::from_rgb(18, 66, 54),
                                egui::Color32::from_rgb(110, 231, 183),
                            )
                        } else {
                            (
                                egui::Color32::from_rgb(38, 48, 66),
                                egui::Color32::from_rgb(165, 195, 235),
                            )
                        };
                        pill_badge(ui, &self.hardware, bg, fg);
                    });

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Context Menu:").strong().size(13.0));
                        if self.needs_update() {
                            let prev = self
                                .installed_version
                                .as_deref()
                                .unwrap_or("0.1.0");
                            pill_badge(
                                ui,
                                &format!(
                                    "v{prev} installed (upgrade to v{} ready)",
                                    env!("CARGO_PKG_VERSION")
                                ),
                                egui::Color32::from_rgb(56, 44, 34),
                                egui::Color32::from_rgb(245, 194, 122),
                            );
                        } else if self.installed_count > 0 {
                            pill_badge(
                                ui,
                                &format!(
                                    "Active v{} ({}/{} formats)",
                                    env!("CARGO_PKG_VERSION"),
                                    self.installed_count,
                                    self.total_extensions
                                ),
                                egui::Color32::from_rgb(18, 66, 54),
                                egui::Color32::from_rgb(110, 231, 183),
                            );
                        } else {
                            pill_badge(
                                ui,
                                "Not installed",
                                egui::Color32::from_rgb(56, 44, 34),
                                egui::Color32::from_rgb(245, 194, 122),
                            );
                        }
                    });
                });

                ui.add_space(12.0);

                // Defaults Card (Output Formats + Language + Ask before transcribing)
                card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let mut changed = false;

                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Output:").strong().size(13.0));
                        ui.add_space(6.0);
                        for (fmt, label) in [
                            (OutputFormat::Txt, ".txt"),
                            (OutputFormat::Srt, ".srt"),
                            (OutputFormat::Vtt, ".vtt"),
                        ] {
                            let mut enabled = self.config.formats.contains(&fmt);
                            if ui.checkbox(&mut enabled, label).changed() {
                                if enabled {
                                    if !self.config.formats.contains(&fmt) {
                                        self.config.formats.push(fmt);
                                    }
                                } else if self.config.formats.len() > 1 {
                                    self.config.formats.retain(|&f| f != fmt);
                                }
                                changed = true;
                            }
                        }

                        ui.add_space(12.0);
                        ui.label(egui::RichText::new("Language:").strong().size(13.0));

                        let mut lang_changed = false;
                        language_combo_box(
                            ui,
                            "installer_lang_combo",
                            &mut self.config.language,
                            &self.quick_languages,
                            130.0,
                            &mut lang_changed,
                        );
                        if lang_changed {
                            // Explicit default choice in installer takes precedence immediately.
                            self.config.recent_languages.clear();
                            changed = true;
                        }
                    });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui
                            .checkbox(
                                &mut self.config.ask_language,
                                "Ask language before transcribing (learns default from recent use)",
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    });

                    if let Some(sys) = &self.system_language {
                        ui.add_space(2.0);
                        ui.label(
                            egui::RichText::new(format!(
                                "System locale detected: {}",
                                language_label_with_code(sys)
                            ))
                            .size(11.0)
                            .color(TEXT_MUTED),
                        );
                    }

                    if changed {
                        self.save_config();
                    }
                });

                ui.add_space(16.0);

                // Primary Action Buttons
                if self.installed_count == 0 {
                    let btn = egui::Button::new(
                        egui::RichText::new("Add to Right-Click Menu")
                            .size(15.0)
                            .strong()
                            .color(egui::Color32::WHITE),
                    )
                    .fill(ACCENT)
                    .min_size(egui::vec2(ui.available_width(), 40.0))
                    .corner_radius(8.0);

                    if ui.add(btn).clicked() {
                        match install_context_menu(false) {
                            Ok(_) => {
                                self.refresh_status();
                                self.feedback = Some((
                                    "Added 'Transcribe with Sonnet' to Windows Explorer right-click menu!"
                                        .to_string(),
                                    false,
                                ));
                            }
                            Err(err) => {
                                self.feedback =
                                    Some((format!("Install failed: {err:#}"), true));
                            }
                        }
                    }
                } else {
                    let primary_label = if self.needs_update() {
                        format!("Update to v{}", env!("CARGO_PKG_VERSION"))
                    } else {
                        "Re-register Menu".to_string()
                    };
                    ui.columns(2, |cols| {
                        let update_btn = egui::Button::new(
                            egui::RichText::new(&primary_label)
                                .size(14.0)
                                .strong()
                                .color(egui::Color32::WHITE),
                        )
                        .fill(ACCENT)
                        .min_size(egui::vec2(cols[0].available_width(), 38.0))
                        .corner_radius(8.0);

                        if cols[0].add(update_btn).clicked() {
                            match install_context_menu(false) {
                                Ok(_) => {
                                    self.refresh_status();
                                    self.feedback = Some((
                                        format!(
                                            "Updated to Sonnet v{} (models & settings preserved).",
                                            env!("CARGO_PKG_VERSION")
                                        ),
                                        false,
                                    ));
                                }
                                Err(err) => {
                                    self.feedback =
                                        Some((format!("Update failed: {err:#}"), true));
                                }
                            }
                        }

                        let remove_btn = egui::Button::new(
                            egui::RichText::new("Remove from Menu")
                                .size(14.0)
                                .color(egui::Color32::WHITE),
                        )
                        .fill(egui::Color32::from_rgb(72, 34, 38))
                        .stroke(egui::Stroke::new(1.0_f32, DANGER))
                        .min_size(egui::vec2(cols[1].available_width(), 38.0))
                        .corner_radius(8.0);

                        if cols[1].add(remove_btn).clicked() {
                            match uninstall_context_menu() {
                                Ok(_) => {
                                    self.refresh_status();
                                    self.feedback = Some((
                                        "Removed 'Transcribe with Sonnet' from right-click menu."
                                            .to_string(),
                                        false,
                                    ));
                                }
                                Err(err) => {
                                    self.feedback =
                                        Some((format!("Uninstall failed: {err:#}"), true));
                                }
                            }
                        }
                    });
                }

                if let Some((msg, is_err)) = &self.feedback {
                    ui.add_space(10.0);
                    let color = if *is_err {
                        egui::Color32::from_rgb(248, 113, 113)
                    } else {
                        egui::Color32::from_rgb(110, 231, 183)
                    };
                    ui.label(egui::RichText::new(msg).size(12.5).color(color));
                }

                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    ui.label(
                        egui::RichText::new(
                            "Windows 11 tip: Right-click any audio/video file -> Show more options (or Shift + Right-Click) -> Transcribe with Sonnet.",
                        )
                        .size(11.5)
                        .color(TEXT_MUTED),
                    );
                });
            });
    }
}

// ============================================================================
// Transcription Progress & Language Selection Window
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum Stage {
    AwaitingLanguage,
    Downloading,
    Extracting,
    LoadingModel,
    Transcribing,
    Done,
    Cancelled,
    Failed,
}

#[derive(Clone)]
enum AudioPreloadState {
    NotStarted,
    Loading,
    Ready(Arc<DecodedAudio>),
    Failed(String),
}

struct SharedAudioCache {
    state: Mutex<AudioPreloadState>,
    cvar: Condvar,
}

impl SharedAudioCache {
    fn new() -> Self {
        Self {
            state: Mutex::new(AudioPreloadState::NotStarted),
            cvar: Condvar::new(),
        }
    }

    fn start_preload(self: &Arc<Self>, file: PathBuf, cancel: Arc<AtomicBool>, ctx: egui::Context) {
        {
            let mut guard = self.state.lock().unwrap();
            if !matches!(*guard, AudioPreloadState::NotStarted) {
                return;
            }
            *guard = AudioPreloadState::Loading;
        }
        let cache = Arc::clone(self);
        std::thread::spawn(move || {
            let outcome = match decode_to_whisper_pcm_with_cancel(&file, Some(&cancel)) {
                Ok(decoded) => AudioPreloadState::Ready(Arc::new(decoded)),
                Err(err) => {
                    if cancel.load(Ordering::Relaxed) {
                        AudioPreloadState::NotStarted
                    } else {
                        AudioPreloadState::Failed(format!("{err:#}"))
                    }
                }
            };
            {
                let mut guard = cache.state.lock().unwrap();
                *guard = outcome;
            }
            cache.cvar.notify_all();
            ctx.request_repaint();
        });
    }

    fn summary_badge(&self) -> Option<(String, bool)> {
        let guard = self.state.lock().unwrap();
        match &*guard {
            AudioPreloadState::NotStarted => None,
            AudioPreloadState::Loading => Some(("Preparing audio...".to_string(), false)),
            AudioPreloadState::Ready(decoded) => Some((
                format!("{:.1}s audio ready", decoded.duration_secs),
                true,
            )),
            AudioPreloadState::Failed(_) => Some(("Audio decode error".to_string(), false)),
        }
    }

    /// Returns cached decoded audio, waiting if background preload is in flight, or decoding now.
    /// When `allow_retry_on_failure` is `false`, surfaces the already-captured preload error
    /// immediately instead of decoding a broken file twice.
    fn get_or_decode(
        &self,
        file: &Path,
        cancel: &AtomicBool,
        allow_retry_on_failure: bool,
    ) -> Result<Arc<DecodedAudio>> {
        let mut guard = self.state.lock().unwrap();
        loop {
            match &*guard {
                AudioPreloadState::Ready(decoded) => return Ok(Arc::clone(decoded)),
                AudioPreloadState::Failed(msg) if !allow_retry_on_failure => {
                    return Err(anyhow!("{msg}"));
                }
                AudioPreloadState::Loading => {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(anyhow!("Cancelled by user"));
                    }
                    let (new_guard, _) = self
                        .cvar
                        .wait_timeout(guard, Duration::from_millis(100))
                        .unwrap();
                    guard = new_guard;
                }
                AudioPreloadState::NotStarted | AudioPreloadState::Failed(_) => {
                    *guard = AudioPreloadState::Loading;
                    drop(guard);

                    match decode_to_whisper_pcm_with_cancel(file, Some(cancel)) {
                        Ok(decoded) => {
                            let arc = Arc::new(decoded);
                            {
                                let mut g = self.state.lock().unwrap();
                                *g = AudioPreloadState::Ready(Arc::clone(&arc));
                            }
                            self.cvar.notify_all();
                            return Ok(arc);
                        }
                        Err(err) => {
                            {
                                let mut g = self.state.lock().unwrap();
                                *g = if cancel.load(Ordering::Relaxed) {
                                    AudioPreloadState::NotStarted
                                } else {
                                    AudioPreloadState::Failed(format!("{err:#}"))
                                };
                            }
                            self.cvar.notify_all();
                            return Err(err);
                        }
                    }
                }
            }
        }
    }
}

struct SharedJobState {
    run_id: u64,
    stage: Stage,
    status_text: String,
    progress: Option<f32>,
    accelerator_label: String,
    is_gpu: bool,
    audio_info: Option<String>,
    requested_language: String,
    detected_language: Option<String>,
    detected_language_code: Option<String>,
    /// Incremental live transcript text and version counter (avoids cloning & joining every frame).
    live_text: String,
    live_text_version: u64,
    saved_paths: Vec<PathBuf>,
    error_message: Option<String>,
    finished_elapsed: Option<f64>,
    cached_model_path: Option<PathBuf>,
    cached_model: Option<Arc<LoadedWhisperModel>>,
}

struct TranscribeApp {
    args: TranscribeArgs,
    file_name: String,
    parent_dir: String,
    model: WhisperModel,
    config: AppConfig,
    config_existed: bool,
    selected_language: String,
    selected_formats: Vec<OutputFormat>,
    skip_prompt_next_time: bool,
    quick_languages: Vec<String>,
    started_at: Instant,
    run_id: u64,
    state: Arc<Mutex<SharedJobState>>,
    audio_cache: Arc<SharedAudioCache>,
    preload_cancel: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    /// Local UI cache synced only when `SharedJobState::live_text_version` advances.
    cached_live_text: String,
    cached_live_text_version: u64,
    copied_at: Option<Instant>,
}

impl TranscribeApp {
    fn start(args: TranscribeArgs, ctx: egui::Context) -> Self {
        let file_name = args
            .file
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Media file")
            .to_string();
        let parent_dir = args
            .file
            .parent()
            .map(|p| p.display().to_string())
            .unwrap_or_default();

        let config_existed = AppConfig::exists().unwrap_or(false);
        let config = AppConfig::load().unwrap_or_default();
        let selected_formats = args
            .format
            .clone()
            .filter(|f| !f.is_empty())
            .unwrap_or_else(|| config.formats.clone());
        let selected_language = args
            .language
            .as_deref()
            .map(normalize_language_code)
            .unwrap_or_else(|| config.suggested_language(config_existed));
        let quick_languages = config.quick_pick_languages(config_existed, 4);
        let should_prompt = args.language.is_none() && config.ask_language;

        let initial_stage = if should_prompt {
            Stage::AwaitingLanguage
        } else {
            Stage::Downloading
        };
        let initial_status = if should_prompt {
            "Confirm the spoken language to begin transcription.".to_string()
        } else {
            format!("Preparing Whisper '{}' model...", args.model.display_name())
        };

        let state = Arc::new(Mutex::new(SharedJobState {
            run_id: 0,
            stage: initial_stage,
            status_text: initial_status,
            progress: None,
            accelerator_label: "Detecting hardware...".to_string(),
            is_gpu: false,
            audio_info: None,
            requested_language: selected_language.clone(),
            detected_language: None,
            detected_language_code: None,
            live_text: String::new(),
            live_text_version: 0,
            saved_paths: Vec::new(),
            error_message: None,
            finished_elapsed: None,
            cached_model_path: None,
            cached_model: None,
        }));

        // Detect GPU/CPU accelerator off the UI thread so the window opens instantaneously.
        {
            let state_hw = Arc::clone(&state);
            let ctx_hw = ctx.clone();
            let model_opt = Some(args.model);
            let force_cpu = args.cpu;
            let threads_opt = args.threads.or(config.threads);
            std::thread::spawn(move || {
                let accel = select_accelerator(model_opt, force_cpu, threads_opt);
                if let Ok(mut s) = state_hw.lock() {
                    if s.cached_model.is_none() {
                        s.accelerator_label = accel.short_label();
                        s.is_gpu = accel.is_gpu();
                    }
                }
                ctx_hw.request_repaint();
            });
        }

        let audio_cache = Arc::new(SharedAudioCache::new());
        let preload_cancel = Arc::new(AtomicBool::new(false));
        let cancel = Arc::new(AtomicBool::new(false));
        let model = args.model;

        let mut app = Self {
            args,
            file_name,
            parent_dir,
            model,
            config,
            config_existed,
            selected_language,
            selected_formats,
            skip_prompt_next_time: false,
            quick_languages,
            started_at: Instant::now(),
            run_id: 0,
            state,
            audio_cache,
            preload_cancel,
            cancel,
            cached_live_text: String::new(),
            cached_live_text_version: 0,
            copied_at: None,
        };

        if should_prompt {
            // Decode audio silently in the background while the user confirms the language.
            app.audio_cache.start_preload(
                app.args.file.clone(),
                Arc::clone(&app.preload_cancel),
                ctx,
            );
        } else {
            app.launch_transcription(ctx, false, false);
        }

        app
    }

    fn launch_transcription(
        &mut self,
        ctx: egui::Context,
        record_user_choice: bool,
        allow_audio_retry: bool,
    ) {
        // Cancel any previous run and allocate a fresh cancel token + run_id.
        self.cancel.store(true, Ordering::Relaxed);
        self.cancel = Arc::new(AtomicBool::new(false));
        self.run_id += 1;
        let run_id = self.run_id;
        self.started_at = Instant::now();
        self.copied_at = None;
        self.cached_live_text.clear();

        let chosen_language = normalize_language_code(&self.selected_language);
        self.selected_language = chosen_language.clone();

        if self.selected_formats.is_empty() {
            self.selected_formats.push(OutputFormat::Txt);
        }

        if record_user_choice {
            self.config.record_language_usage(&chosen_language);
            self.config.formats = self.selected_formats.clone();
            if self.skip_prompt_next_time {
                self.config.ask_language = false;
            }
            if self.config.save().is_ok() {
                self.config_existed = true;
            }
            self.quick_languages = self.config.quick_pick_languages(self.config_existed, 4);
        }

        let (cached_model_path, cached_model) = {
            let mut s = self.state.lock().unwrap();
            s.run_id = run_id;
            s.stage = Stage::Downloading;
            s.status_text = format!("Preparing Whisper '{}' model...", self.model.display_name());
            s.progress = None;
            s.requested_language = chosen_language.clone();
            s.detected_language = None;
            s.detected_language_code = None;
            s.live_text.clear();
            s.live_text_version += 1;
            self.cached_live_text_version = s.live_text_version;
            s.saved_paths.clear();
            s.error_message = None;
            s.finished_elapsed = None;
            (s.cached_model_path.clone(), s.cached_model.clone())
        };

        let args = self.args.clone();
        let formats = self.selected_formats.clone();
        let translate = self.args.translate.unwrap_or(self.config.translate);
        let threads = self.args.threads.or(self.config.threads);
        let state_bg = Arc::clone(&self.state);
        let audio_cache = Arc::clone(&self.audio_cache);
        let cancel_bg = Arc::clone(&self.cancel);

        std::thread::spawn(move || {
            run_transcription_worker(
                run_id,
                args,
                chosen_language,
                formats,
                translate,
                threads,
                allow_audio_retry,
                cached_model_path,
                cached_model,
                audio_cache,
                state_bg,
                cancel_bg,
                ctx,
            );
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn run_transcription_worker(
    run_id: u64,
    args: TranscribeArgs,
    language: String,
    formats: Vec<OutputFormat>,
    translate: bool,
    threads: Option<usize>,
    allow_audio_retry: bool,
    cached_model_path: Option<PathBuf>,
    cached_model: Option<Arc<LoadedWhisperModel>>,
    audio_cache: Arc<SharedAudioCache>,
    state: Arc<Mutex<SharedJobState>>,
    cancel: Arc<AtomicBool>,
    ctx: egui::Context,
) {
    let run_result = (|| -> Result<()> {
        let started = Instant::now();

        // 1. Model check / streaming download (skipped if already cached from prior run)
        let model_path = if let Some(existing) = cached_model_path.filter(|p| p.is_file()) {
            existing
        } else {
            let dl_start = Instant::now();
            let mut last_ui_tick = Instant::now() - Duration::from_secs(1);
            let path = ensure_model_downloaded_with_progress(
                args.model,
                |downloaded, total| {
                    if last_ui_tick.elapsed() < Duration::from_millis(60)
                        && Some(downloaded) != total
                    {
                        return;
                    }
                    last_ui_tick = Instant::now();
                    let secs = dl_start.elapsed().as_secs_f64().max(0.05);
                    let speed = downloaded as f64 / secs;
                    let (progress, text) = match total {
                        Some(t) if t > 0 => (
                            Some((downloaded as f32 / t as f32).clamp(0.0, 1.0)),
                            format!(
                                "Downloading Whisper '{}' model: {} / {} ({}/s)",
                                args.model.display_name(),
                                format_bytes(downloaded),
                                format_bytes(t),
                                format_bytes(speed as u64),
                            ),
                        ),
                        _ => (
                            None,
                            format!(
                                "Downloading Whisper '{}' model: {}",
                                args.model.display_name(),
                                format_bytes(downloaded)
                            ),
                        ),
                    };
                    if let Ok(mut s) = state.lock() {
                        if s.run_id == run_id {
                            s.stage = Stage::Downloading;
                            s.progress = progress;
                            s.status_text = text;
                        }
                    }
                    ctx.request_repaint();
                },
                &cancel,
            )?;
            if let Ok(mut s) = state.lock() {
                if s.run_id == run_id {
                    s.cached_model_path = Some(path.clone());
                }
            }
            path
        };

        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Cancelled by user"));
        }

        // 2. Audio / video extraction & resampling (reuses preloaded / cached PCM if available)
        if let Ok(mut s) = state.lock() {
            if s.run_id == run_id {
                s.stage = Stage::Extracting;
                s.progress = None;
                s.status_text = "Extracting & resampling audio to 16 kHz mono...".to_string();
            }
        }
        ctx.request_repaint();

        let decoded = audio_cache.get_or_decode(&args.file, &cancel, allow_audio_retry)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Cancelled by user"));
        }

        // 3. Load Whisper model (reuses already-loaded GPU/CPU context on Re-transcribe!)
        let loaded_model = if let Some(existing) = cached_model {
            if let Ok(mut s) = state.lock() {
                if s.run_id == run_id {
                    s.audio_info = Some(format!(
                        "{:.1}s audio ({})",
                        decoded.duration_secs, decoded.backend
                    ));
                    s.accelerator_label = existing.accelerator.short_label();
                    s.is_gpu = existing.accelerator.is_gpu();
                }
            }
            existing
        } else {
            if let Ok(mut s) = state.lock() {
                if s.run_id == run_id {
                    s.stage = Stage::LoadingModel;
                    s.audio_info = Some(format!(
                        "{:.1}s audio ({})",
                        decoded.duration_secs, decoded.backend
                    ));
                    s.status_text = format!(
                        "Loading '{}' model onto {}...",
                        args.model.display_name(),
                        s.accelerator_label
                    );
                    s.progress = None;
                }
            }
            ctx.request_repaint();

            let loaded = Arc::new(LoadedWhisperModel::load(
                &model_path,
                Some(args.model),
                args.cpu,
                threads,
            )?);

            if let Ok(mut s) = state.lock() {
                if s.run_id == run_id {
                    s.accelerator_label = loaded.accelerator.short_label();
                    s.is_gpu = loaded.accelerator.is_gpu();
                    s.cached_model = Some(Arc::clone(&loaded));
                }
            }
            ctx.request_repaint();
            loaded
        };

        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Cancelled by user"));
        }

        // 4. Transcribe with live progress + incremental segment streaming
        let lang_label = language_display_name(&language);
        if let Ok(mut s) = state.lock() {
            if s.run_id == run_id {
                s.stage = Stage::Transcribing;
                s.progress = Some(0.0);
                s.status_text = format!("Transcribing ({lang_label}) with OpenAI Whisper...");
            }
        }
        ctx.request_repaint();

        let state_prog = Arc::clone(&state);
        let ctx_prog = ctx.clone();
        let lang_label_prog = lang_label.clone();
        let on_progress = Arc::new(move |pct: i32| {
            if let Ok(mut s) = state_prog.lock() {
                if s.run_id == run_id {
                    s.stage = Stage::Transcribing;
                    s.progress = Some((pct as f32 / 100.0).clamp(0.0, 1.0));
                    s.status_text = format!(
                        "Transcribing ({lang_label_prog}) with OpenAI Whisper... {pct}%"
                    );
                }
            }
            ctx_prog.request_repaint();
        });

        let state_seg = Arc::clone(&state);
        let ctx_seg = ctx.clone();
        let on_segment = Arc::new(move |seg: TranscriptSegment| {
            if let Ok(mut s) = state_seg.lock() {
                if s.run_id == run_id {
                    s.stage = Stage::Transcribing;
                    if !s.live_text.is_empty() {
                        s.live_text.push('\n');
                    }
                    s.live_text.push_str(&seg.text);
                    s.live_text_version += 1;
                }
            }
            ctx_seg.request_repaint();
        });

        let options = TranscribeOptions {
            model: Some(args.model),
            language: Some(language.clone()),
            translate,
            threads,
            force_cpu: args.cpu,
            show_cli_progress: false,
            on_progress: Some(on_progress),
            on_segment: Some(on_segment),
            cancel: Some(Arc::clone(&cancel)),
        };

        let result = transcribe_with_loaded_model(&loaded_model, &decoded.samples, &options)?;

        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Cancelled by user"));
        }

        // Build final clean transcript text.
        let mut final_text = String::new();
        for seg in &result.segments {
            if !final_text.is_empty() {
                final_text.push('\n');
            }
            final_text.push_str(&seg.text);
        }

        // 5. Write transcript files next to original file (preserve transcript even if folder is read-only!)
        let write_result = write_outputs(&args.file, &result.segments, &formats);
        let total_elapsed = started.elapsed().as_secs_f64();

        if let Ok(mut s) = state.lock() {
            if s.run_id == run_id {
                s.accelerator_label = result.accelerator.short_label();
                s.is_gpu = result.accelerator.is_gpu();
                s.detected_language = result.detected_language.clone();
                s.detected_language_code = result.detected_language_code.clone();
                s.live_text = final_text;
                s.live_text_version += 1;
                s.finished_elapsed = Some(total_elapsed);

                match write_result {
                    Ok(written) => {
                        s.stage = Stage::Done;
                        s.progress = Some(1.0);
                        s.saved_paths = written;
                        s.status_text = match &result.detected_language {
                            Some(lang) if s.requested_language == "auto" => format!(
                                "Done in {:.1}s (Whisper: {:.1}s) | Auto-detected: {lang}",
                                total_elapsed, result.elapsed_secs
                            ),
                            Some(lang) => format!(
                                "Done in {:.1}s (Whisper: {:.1}s) | Language: {lang}",
                                total_elapsed, result.elapsed_secs
                            ),
                            None => format!(
                                "Done in {:.1}s (Whisper: {:.1}s)",
                                total_elapsed, result.elapsed_secs
                            ),
                        };
                    }
                    Err(write_err) => {
                        // Transcription succeeded; keep transcript copyable and report disk write issue clearly.
                        s.stage = Stage::Done;
                        s.progress = Some(1.0);
                        s.saved_paths.clear();
                        s.status_text = format!(
                            "Transcribed in {:.1}s, but could not save file (use Copy Text below)",
                            total_elapsed
                        );
                        s.error_message = Some(format!("{write_err:#}"));
                    }
                }
            }
        }
        ctx.request_repaint();
        Ok(())
    })();

    if let Err(err) = run_result {
        if let Ok(mut s) = state.lock() {
            if s.run_id == run_id {
                if cancel.load(Ordering::Relaxed) {
                    s.stage = Stage::Cancelled;
                    s.status_text = "Transcription cancelled.".to_string();
                } else {
                    s.stage = Stage::Failed;
                    s.status_text = "Transcription failed".to_string();
                    s.error_message = Some(format!("{err:#}"));
                }
            }
        }
        ctx.request_repaint();
    }
}

impl eframe::App for TranscribeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let (
            stage,
            status_text,
            progress,
            accel_label,
            is_gpu,
            audio_info,
            requested_language,
            detected_language_code,
            saved_paths,
            error_message,
            finished_elapsed,
        ) = {
            let s = self.state.lock().unwrap();
            if s.live_text_version != self.cached_live_text_version {
                self.cached_live_text.clear();
                self.cached_live_text.push_str(&s.live_text);
                self.cached_live_text_version = s.live_text_version;
            }
            (
                s.stage.clone(),
                s.status_text.clone(),
                s.progress,
                s.accelerator_label.clone(),
                s.is_gpu,
                s.audio_info.clone(),
                s.requested_language.clone(),
                s.detected_language_code.clone(),
                s.saved_paths.clone(),
                s.error_message.clone(),
                s.finished_elapsed,
            )
        };

        let is_running = matches!(
            stage,
            Stage::Downloading | Stage::Extracting | Stage::LoadingModel | Stage::Transcribing
        );
        let is_cancelling = is_running && self.cancel.load(Ordering::Relaxed);
        if is_running {
            ctx.request_repaint_after(Duration::from_millis(120));
        }

        // Pressing Enter while on the language confirmation view starts immediately.
        let mut start_from_prompt = false;
        if stage == Stage::AwaitingLanguage
            && ctx.input(|i| i.key_pressed(egui::Key::Enter))
            && !ctx.wants_keyboard_input()
        {
            start_from_prompt = true;
        }

        let mut trigger_retranscribe = false;

        egui::CentralPanel::default()
            .frame(egui::Frame::central_panel(&ctx.style()).fill(BG_DARK).inner_margin(18.0))
            .show(ctx, |ui| {
                // Header: Filename + Precision & Hardware badges
                ui.label(
                    egui::RichText::new(&self.file_name)
                        .size(18.0)
                        .strong()
                        .color(egui::Color32::WHITE),
                );
                if !self.parent_dir.is_empty() {
                    ui.label(
                        egui::RichText::new(&self.parent_dir)
                            .size(11.5)
                            .color(TEXT_MUTED),
                    );
                }

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    pill_badge(
                        ui,
                        &format!("Model: {}", self.model.display_name()),
                        egui::Color32::from_rgb(38, 44, 56),
                        egui::Color32::from_rgb(215, 224, 236),
                    );

                    let (bg, fg) = if is_gpu {
                        (
                            egui::Color32::from_rgb(18, 66, 54),
                            egui::Color32::from_rgb(110, 231, 183),
                        )
                    } else {
                        (
                            egui::Color32::from_rgb(38, 48, 66),
                            egui::Color32::from_rgb(165, 195, 235),
                        )
                    };
                    pill_badge(ui, &accel_label, bg, fg);

                    if let Some(info) = &audio_info {
                        pill_badge(
                            ui,
                            info,
                            egui::Color32::from_rgb(38, 44, 56),
                            TEXT_MUTED,
                        );
                    } else if stage == Stage::AwaitingLanguage {
                        if let Some((badge_text, ready)) = self.audio_cache.summary_badge() {
                            let (bg, fg) = if ready {
                                (
                                    egui::Color32::from_rgb(18, 66, 54),
                                    egui::Color32::from_rgb(110, 231, 183),
                                )
                            } else {
                                (egui::Color32::from_rgb(38, 44, 56), TEXT_MUTED)
                            };
                            pill_badge(ui, &badge_text, bg, fg);
                        }
                    }

                    if stage != Stage::AwaitingLanguage {
                        let lang_badge = match (&requested_language[..], &detected_language_code) {
                            ("auto", Some(det)) => {
                                format!("Auto -> {}", language_label_with_code(det))
                            }
                            _ => format!("Language: {}", language_label_with_code(&requested_language)),
                        };
                        pill_badge(
                            ui,
                            &lang_badge,
                            egui::Color32::from_rgb(44, 40, 66),
                            egui::Color32::from_rgb(196, 181, 253),
                        );
                    }
                });

                ui.add_space(12.0);

                if stage == Stage::AwaitingLanguage {
                    // ============================================================
                    // Pre-Transcription Language Confirmation View
                    // ============================================================
                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(
                            egui::RichText::new("Choose spoken language")
                                .size(15.0)
                                .strong()
                                .color(egui::Color32::WHITE),
                        );
                        ui.add_space(2.0);
                        ui.label(
                            egui::RichText::new(
                                "Your most-used recent language is pre-selected automatically. Press Enter or click Transcribe to start.",
                            )
                            .size(12.0)
                            .color(TEXT_MUTED),
                        );

                        ui.add_space(12.0);

                        // Quick-pick pills for recent / OS / Auto languages
                        ui.horizontal_wrapped(|ui| {
                            for code in &self.quick_languages {
                                let is_selected = self.selected_language == *code;
                                let label = language_display_name(code);
                                let btn = egui::Button::new(
                                    egui::RichText::new(label)
                                        .size(13.0)
                                        .strong()
                                        .color(if is_selected {
                                            egui::Color32::WHITE
                                        } else {
                                            egui::Color32::from_rgb(205, 214, 226)
                                        }),
                                )
                                .fill(if is_selected {
                                    ACCENT
                                } else {
                                    egui::Color32::from_rgb(38, 44, 54)
                                })
                                .stroke(egui::Stroke::new(
                                    1.0_f32,
                                    if is_selected { ACCENT_HOVER } else { CARD_STROKE },
                                ))
                                .min_size(egui::vec2(0.0, 32.0))
                                .corner_radius(16.0);

                                if ui.add(btn).clicked() {
                                    self.selected_language = code.clone();
                                }
                            }
                        });

                        ui.add_space(12.0);

                        // Full language catalog dropdown
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("All languages:")
                                    .strong()
                                    .size(13.0),
                            );
                            let mut unused = false;
                            language_combo_box(
                                ui,
                                "pre_transcribe_lang_combo",
                                &mut self.selected_language,
                                &self.quick_languages,
                                210.0,
                                &mut unused,
                            );
                        });

                        ui.add_space(10.0);
                        ui.separator();
                        ui.add_space(8.0);

                        // Output formats row
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new("Output formats:").strong().size(13.0));
                            ui.add_space(6.0);
                            for (fmt, label) in [
                                (OutputFormat::Txt, ".txt"),
                                (OutputFormat::Srt, ".srt"),
                                (OutputFormat::Vtt, ".vtt"),
                            ] {
                                let mut enabled = self.selected_formats.contains(&fmt);
                                if ui.checkbox(&mut enabled, label).changed() {
                                    if enabled {
                                        if !self.selected_formats.contains(&fmt) {
                                            self.selected_formats.push(fmt);
                                        }
                                    } else if self.selected_formats.len() > 1 {
                                        self.selected_formats.retain(|&f| f != fmt);
                                    }
                                }
                            }
                        });

                        ui.add_space(8.0);
                        ui.checkbox(
                            &mut self.skip_prompt_next_time,
                            "Remember this language and start automatically next time",
                        );
                    });

                    ui.add_space(16.0);

                    let start_btn = egui::Button::new(
                        egui::RichText::new(format!(
                            "Transcribe ({})  [Enter]",
                            language_display_name(&self.selected_language)
                        ))
                        .size(15.0)
                        .strong()
                        .color(egui::Color32::WHITE),
                    )
                    .fill(ACCENT)
                    .min_size(egui::vec2(ui.available_width(), 42.0))
                    .corner_radius(8.0);

                    if ui.add(start_btn).clicked() {
                        start_from_prompt = true;
                    }

                    // Bottom cancel bar
                    ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(
                                    "Tip: You can always switch language and re-transcribe right after it finishes.",
                                )
                                .size(11.5)
                                .color(TEXT_MUTED),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let close_btn = egui::Button::new(
                                        egui::RichText::new("Cancel").color(egui::Color32::WHITE),
                                    )
                                    .fill(egui::Color32::from_rgb(48, 55, 68))
                                    .corner_radius(6.0);
                                    if ui.add(close_btn).clicked() {
                                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                    }
                                },
                            );
                        });
                    });
                } else {
                    // ============================================================
                    // Progress & Live Transcript View
                    // ============================================================
                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let status_color = match stage {
                            Stage::Done if error_message.is_none() => {
                                egui::Color32::from_rgb(110, 231, 183)
                            }
                            Stage::Done => egui::Color32::from_rgb(245, 194, 122),
                            Stage::Failed => egui::Color32::from_rgb(248, 113, 113),
                            Stage::Cancelled => egui::Color32::from_rgb(245, 194, 122),
                            _ => egui::Color32::WHITE,
                        };
                        let shown_status = if is_cancelling {
                            "Cancelling..."
                        } else {
                            &status_text
                        };
                        ui.label(
                            egui::RichText::new(shown_status)
                                .size(13.5)
                                .strong()
                                .color(status_color),
                        );
                        ui.add_space(8.0);

                        let bar_val = match progress {
                            Some(p) => p,
                            None if is_running => {
                                let t = (self.started_at.elapsed().as_secs_f32() * 0.45) % 1.0;
                                0.18 + 0.65 * (0.5 - 0.5 * (t * std::f32::consts::TAU).cos())
                            }
                            None => 0.0,
                        };

                        let bar_fill = match stage {
                            Stage::Failed => DANGER,
                            Stage::Cancelled => egui::Color32::from_rgb(190, 138, 52),
                            _ => ACCENT,
                        };

                        let mut pb = egui::ProgressBar::new(bar_val)
                            .fill(bar_fill)
                            .desired_height(14.0)
                            .corner_radius(7.0);
                        if let Some(p) = progress {
                            pb = pb.text(format!("{}%", (p * 100.0).round() as u32));
                        } else if is_running {
                            pb = pb.animate(true);
                        }
                        ui.add(pb);

                        if let Some(err) = &error_message {
                            ui.add_space(8.0);
                            ui.label(
                                egui::RichText::new(err)
                                    .size(12.0)
                                    .color(egui::Color32::from_rgb(252, 165, 165)),
                            );
                        }
                    });

                    ui.add_space(10.0);

                    // Live Transcript Preview Area (read-only selectable, zero per-frame cloning!)
                    let footer_reserve = if !is_running {
                        if !saved_paths.is_empty() { 112.0 } else { 88.0 }
                    } else {
                        44.0
                    };
                    let preview_height = (ui.available_height() - footer_reserve).max(95.0);

                    card_frame().show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.set_height(preview_height);

                        egui::ScrollArea::vertical()
                            .auto_shrink([false, false])
                            .stick_to_bottom(is_running)
                            .show(ui, |ui| {
                                if self.cached_live_text.is_empty() {
                                    let placeholder = match stage {
                                        Stage::Done => "No speech was detected in this file.",
                                        Stage::Failed | Stage::Cancelled => "",
                                        _ => "Transcript will appear here live as Whisper decodes...",
                                    };
                                    ui.label(
                                        egui::RichText::new(placeholder)
                                            .italics()
                                            .size(13.0)
                                            .color(TEXT_MUTED),
                                    );
                                } else {
                                    let mut text_view = self.cached_live_text.as_str();
                                    ui.add(
                                        egui::TextEdit::multiline(&mut text_view)
                                            .font(egui::TextStyle::Body)
                                            .frame(false)
                                            .desired_width(f32::INFINITY),
                                    );
                                }
                            });
                    });

                    // Quick Re-transcribe with Another Language Bar (once finished / cancelled / failed)
                    if !is_running {
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new("Wrong language? Re-run as:")
                                    .size(12.0)
                                    .color(TEXT_MUTED),
                            );
                            let mut unused = false;
                            language_combo_box(
                                ui,
                                "rerun_lang_combo",
                                &mut self.selected_language,
                                &self.quick_languages,
                                155.0,
                                &mut unused,
                            );
                            let rerun_btn = egui::Button::new(
                                egui::RichText::new("Re-transcribe")
                                    .size(12.5)
                                    .strong()
                                    .color(egui::Color32::WHITE),
                            )
                            .fill(egui::Color32::from_rgb(44, 62, 82))
                            .stroke(egui::Stroke::new(1.0_f32, CARD_STROKE))
                            .corner_radius(6.0);
                            if ui.add(rerun_btn).clicked() {
                                trigger_retranscribe = true;
                            }
                        });
                    }

                    if !saved_paths.is_empty() {
                        ui.add_space(4.0);
                        let saved_line = saved_paths
                            .iter()
                            .map(|p| p.display().to_string())
                            .collect::<Vec<_>>()
                            .join("  |  ");
                        ui.label(
                            egui::RichText::new(format!("Saved: {saved_line}"))
                                .size(11.5)
                                .color(TEXT_MUTED),
                        );
                    }

                    // Bottom Action Bar
                    ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                        ui.horizontal(|ui| {
                            let secs = finished_elapsed
                                .unwrap_or_else(|| self.started_at.elapsed().as_secs_f64());
                            ui.label(
                                egui::RichText::new(format!("Elapsed: {:.1}s", secs))
                                    .size(12.5)
                                    .color(TEXT_MUTED),
                            );

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if is_running {
                                        let cancel_label = if is_cancelling {
                                            "Cancelling..."
                                        } else {
                                            "Cancel"
                                        };
                                        let cancel_btn = egui::Button::new(
                                            egui::RichText::new(cancel_label)
                                                .color(egui::Color32::WHITE),
                                        )
                                        .fill(egui::Color32::from_rgb(72, 34, 38))
                                        .stroke(egui::Stroke::new(1.0_f32, DANGER))
                                        .corner_radius(6.0);
                                        if ui.add_enabled(!is_cancelling, cancel_btn).clicked() {
                                            self.cancel.store(true, Ordering::Relaxed);
                                        }
                                    } else {
                                        let close_btn = egui::Button::new(
                                            egui::RichText::new("Close")
                                                .color(egui::Color32::WHITE),
                                        )
                                        .fill(egui::Color32::from_rgb(48, 55, 68))
                                        .corner_radius(6.0);
                                        if ui.add(close_btn).clicked() {
                                            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                                        }

                                        if stage == Stage::Done {
                                            if let Some(first_file) = saved_paths.first() {
                                                let open_btn = egui::Button::new(
                                                    egui::RichText::new("Open Transcript")
                                                        .strong()
                                                        .color(egui::Color32::WHITE),
                                                )
                                                .fill(ACCENT)
                                                .corner_radius(6.0);
                                                if ui.add(open_btn).clicked() {
                                                    open_file_in_os(first_file);
                                                }

                                                let folder_btn =
                                                    egui::Button::new("Show in Folder")
                                                        .corner_radius(6.0);
                                                if ui.add(folder_btn).clicked() {
                                                    reveal_in_explorer(first_file);
                                                }
                                            }
                                        }

                                        // Keep Copy Text available whenever any transcript text exists
                                        // (even if saving to disk failed or the run was cancelled mid-way).
                                        if !self.cached_live_text.is_empty() {
                                            let recently_copied = self
                                                .copied_at
                                                .is_some_and(|t| {
                                                    t.elapsed() < Duration::from_secs(2)
                                                });
                                            let copy_label = if recently_copied {
                                                "Copied!"
                                            } else {
                                                "Copy Text"
                                            };
                                            let copy_btn = egui::Button::new(copy_label)
                                                .corner_radius(6.0);
                                            if ui.add(copy_btn).clicked() {
                                                let mut to_copy = self.cached_live_text.clone();
                                                if !to_copy.ends_with('\n') {
                                                    to_copy.push('\n');
                                                }
                                                ctx.copy_text(to_copy);
                                                self.copied_at = Some(Instant::now());
                                                ctx.request_repaint_after(Duration::from_secs(2));
                                            }
                                        }
                                    }
                                },
                            );
                        });
                    });
                }
            });

        if start_from_prompt {
            self.launch_transcription(ctx.clone(), true, false);
        } else if trigger_retranscribe {
            self.launch_transcription(ctx.clone(), true, true);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        // Ensure background preload/download/inference aborts cleanly if user closes the window early.
        self.preload_cancel.store(true, Ordering::Relaxed);
        self.cancel.store(true, Ordering::Relaxed);
    }
}

// ============================================================================
// Shared Language ComboBox (Recent / Quick picks pinned at top + Full Catalog)
// ============================================================================

fn language_combo_box(
    ui: &mut egui::Ui,
    id_salt: &str,
    selected: &mut String,
    quick_picks: &[String],
    width: f32,
    changed: &mut bool,
) {
    let current_label = language_label_with_code(selected);
    egui::ComboBox::from_id_salt(id_salt)
        .selected_text(current_label)
        .width(width)
        .show_ui(ui, |ui| {
            // Pin quick/recent languages at the top for fast access
            if !quick_picks.is_empty() {
                ui.label(
                    egui::RichText::new("Recent / Suggested")
                        .size(11.0)
                        .color(TEXT_MUTED),
                );
                for code in quick_picks {
                    let label = language_label_with_code(code);
                    if ui
                        .selectable_value(selected, code.clone(), label)
                        .changed()
                    {
                        *changed = true;
                    }
                }
                ui.separator();
            }

            // Full catalog of Whisper languages
            for lang in all_languages() {
                if quick_picks.iter().any(|q| q == &lang.code) {
                    continue;
                }
                let label = lang.label_with_code();
                if ui
                    .selectable_value(selected, lang.code.clone(), label)
                    .changed()
                {
                    *changed = true;
                }
            }
        });
}

// ============================================================================
// Helpers: Styling, Icon, Native OS File Actions
// ============================================================================

fn apply_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_DARK;
    visuals.panel_fill = BG_DARK;
    visuals.selection.bg_fill = ACCENT;
    visuals.widgets.hovered.bg_fill = ACCENT_HOVER;
    visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(6);
    visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(6);
    visuals.widgets.active.corner_radius = egui::CornerRadius::same(6);
    ctx.set_visuals(visuals);
}

fn card_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(CARD_BG)
        .stroke(egui::Stroke::new(1.0_f32, CARD_STROKE))
        .corner_radius(10.0)
        .inner_margin(12.0)
}

fn pill_badge(ui: &mut egui::Ui, text: &str, bg: egui::Color32, fg: egui::Color32) {
    egui::Frame::NONE
        .fill(bg)
        .corner_radius(12.0)
        .inner_margin(egui::Margin::symmetric(9, 3))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(11.5).strong().color(fg));
        });
}

/// Opens a file with its default OS handler safely (no `cmd.exe` shell parsing or injection).
fn open_file_in_os(path: &Path) {
    #[cfg(windows)]
    {
        use windows::core::{w, HSTRING};
        use windows::Win32::UI::Shell::ShellExecuteW;
        use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

        let abs = make_absolute_win_path(path);
        let file = HSTRING::from(abs.as_os_str());
        unsafe {
            let _ = ShellExecuteW(None, w!("open"), &file, None, None, SW_SHOWNORMAL);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("xdg-open").arg(path).spawn();
    }
}

/// Opens Windows Explorer and highlights `path` safely (handles spaces, commas, `&`, Unicode).
fn reveal_in_explorer(path: &Path) {
    #[cfg(windows)]
    {
        use windows::core::HSTRING;
        use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_APARTMENTTHREADED};
        use windows::Win32::UI::Shell::{
            ILFree, SHOpenFolderAndSelectItems, SHParseDisplayName,
        };

        let abs = make_absolute_win_path(path);
        let wide = HSTRING::from(abs.as_os_str());
        unsafe {
            let hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
            let should_uninit = hr.is_ok();
            let mut pidl = std::ptr::null_mut();
            if SHParseDisplayName(&wide, None, &mut pidl, 0, None).is_ok() && !pidl.is_null() {
                let _ = SHOpenFolderAndSelectItems(pidl, None, 0);
                ILFree(Some(pidl));
            }
            if should_uninit {
                CoUninitialize();
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(parent) = path.parent() {
            let _ = std::process::Command::new("xdg-open").arg(parent).spawn();
        }
    }
}

#[cfg(windows)]
fn make_absolute_win_path(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    // Strip verbatim \\?\ prefix if present, as Shell APIs expect normal Win32 paths.
    let s = abs.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        abs
    }
}

/// Generates our crisp 32x32 RGBA app icon (emerald rounded square + white waveform bars).
fn build_app_icon() -> egui::IconData {
    let size = 32u32;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    let bars = [
        (-0.48_f32, 0.24_f32),
        (-0.24, 0.46),
        (0.0, 0.62),
        (0.24, 0.46),
        (0.48, 0.24),
    ];
    let bar_w = 0.075_f32;

    for y in 0..size {
        let ny = (y as f32 + 0.5) / size as f32 * 2.0 - 1.0;
        for x in 0..size {
            let nx = (x as f32 + 0.5) / size as f32 * 2.0 - 1.0;
            let r = 0.28_f32;
            let bx = 0.92 - r;
            let by = 0.92 - r;
            let dx = (nx.abs() - bx).max(0.0);
            let dy = (ny.abs() - by).max(0.0);
            let dist = dx.hypot(dy) - r;
            let edge = 2.0 / size as f32;
            let alpha = ((0.0 - dist) / edge + 0.5).clamp(0.0, 1.0);
            if alpha <= 0.0 {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
                continue;
            }

            let t = (nx + ny + 2.0) * 0.25;
            let bg_r = (16.0 + (10.0 - 16.0) * t) as u8;
            let bg_g = (185.0 + (118.0 - 185.0) * t) as u8;
            let bg_b = (145.0 + (110.0 - 145.0) * t) as u8;

            let in_bar = bars.iter().any(|&(cx, hh)| {
                if (nx - cx).abs() <= bar_w && ny.abs() <= hh {
                    let cap_y = hh - bar_w;
                    ny.abs() <= cap_y || (nx - cx).hypot(ny.abs() - cap_y) <= bar_w
                } else {
                    false
                }
            });

            if in_bar {
                rgba.extend_from_slice(&[255, 255, 255, (alpha * 255.0).round() as u8]);
            } else {
                rgba.extend_from_slice(&[bg_r, bg_g, bg_b, (alpha * 255.0).round() as u8]);
            }
        }
    }

    egui::IconData {
        rgba,
        width: size,
        height: size,
    }
}

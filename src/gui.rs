use crate::audio::decode_to_whisper_pcm;
use crate::cli::TranscribeArgs;
use crate::config::AppConfig;
use crate::models::{ensure_model_downloaded_with_progress, format_bytes, WhisperModel};
use crate::output::{format_txt, write_outputs, OutputFormat, TranscriptSegment};
use crate::registry::{install_context_menu, query_status, uninstall_context_menu};
use crate::transcribe::{
    hardware_summary, select_accelerator, transcribe_samples, TranscribeOptions,
};
use anyhow::{anyhow, Result};
use eframe::egui;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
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
        .with_title("whisper-shell")
        .with_inner_size([470.0, 355.0])
        .with_min_inner_size([440.0, 330.0])
        .with_icon(Arc::new(build_app_icon()));

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Glow,
        centered: true,
        ..Default::default()
    };

    eframe::run_native(
        "whisper-shell",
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
    let title = format!("Transcribe — {filename}");

    let viewport = egui::ViewportBuilder::default()
        .with_title(title.clone())
        .with_inner_size([590.0, 440.0])
        .with_min_inner_size([480.0, 360.0])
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
        let config = AppConfig::load().unwrap_or_default();

        Self {
            installed_count,
            total_extensions,
            installed_version,
            hardware,
            has_gpu,
            config,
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
            && self.installed_version.as_deref() != Some(env!("CARGO_PKG_VERSION"))
    }

    fn save_config(&mut self) {
        if self.config.formats.is_empty() {
            self.config.formats.push(OutputFormat::Txt);
        }
        if let Err(err) = self.config.save() {
            self.feedback = Some((format!("Could not save settings: {err:#}"), true));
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
                        egui::RichText::new("whisper-shell")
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
                                &format!("v{prev} installed — upgrade to v{} ready", env!("CARGO_PKG_VERSION")),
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

                // Compact Defaults Card (Output Formats + Language)
                card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Output:").strong().size(13.0));
                        ui.add_space(6.0);
                        let mut changed = false;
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

                        ui.add_space(14.0);
                        ui.label(egui::RichText::new("Language:").strong().size(13.0));
                        let presets = [
                            ("auto", "Auto"),
                            ("en", "English"),
                            ("pt", "Portuguese"),
                            ("es", "Spanish"),
                            ("fr", "French"),
                            ("de", "German"),
                        ];
                        let current_label = presets
                            .iter()
                            .find(|(code, _)| *code == self.config.language)
                            .map(|(_, name)| *name)
                            .unwrap_or(&self.config.language);

                        egui::ComboBox::from_id_salt("lang_combo")
                            .selected_text(current_label)
                            .width(105.0)
                            .show_ui(ui, |ui| {
                                for (code, label) in presets {
                                    if ui
                                        .selectable_value(
                                            &mut self.config.language,
                                            code.to_string(),
                                            label,
                                        )
                                        .changed()
                                    {
                                        changed = true;
                                    }
                                }
                            });

                        if changed {
                            self.save_config();
                        }
                    });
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
                                    "Added 'Transcribe with Whisper' to Windows Explorer right-click menu!"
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
                                            "Updated to whisper-shell v{} (models & settings preserved).",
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
                                        "Removed 'Transcribe with Whisper' from right-click menu."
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
                            "Windows 11 tip: Right-click any audio/video file → Show more options (or Shift + Right-Click) → Transcribe with Whisper.",
                        )
                        .size(11.5)
                        .color(TEXT_MUTED),
                    );
                });
            });
    }
}

// ============================================================================
// Transcription Progress Window
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum Stage {
    Downloading,
    Extracting,
    LoadingModel,
    Transcribing,
    Done,
    Cancelled,
    Failed,
}

struct SharedJobState {
    stage: Stage,
    status_text: String,
    progress: Option<f32>,
    accelerator_label: String,
    is_gpu: bool,
    audio_info: Option<String>,
    detected_language: Option<String>,
    live_segments: Vec<String>,
    saved_paths: Vec<PathBuf>,
    error_message: Option<String>,
    finished_elapsed: Option<f64>,
}

struct TranscribeApp {
    file_name: String,
    parent_dir: String,
    model: WhisperModel,
    started_at: Instant,
    state: Arc<Mutex<SharedJobState>>,
    cancel: Arc<AtomicBool>,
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

        let initial_accel = select_accelerator(Some(args.model), args.cpu, args.threads);
        let state = Arc::new(Mutex::new(SharedJobState {
            stage: Stage::Downloading,
            status_text: format!("Preparing Whisper '{}' model...", args.model.display_name()),
            progress: None,
            accelerator_label: initial_accel.short_label(),
            is_gpu: initial_accel.is_gpu(),
            audio_info: None,
            detected_language: None,
            live_segments: Vec::new(),
            saved_paths: Vec::new(),
            error_message: None,
            finished_elapsed: None,
        }));

        let cancel = Arc::new(AtomicBool::new(false));
        let state_bg = Arc::clone(&state);
        let cancel_bg = Arc::clone(&cancel);
        let model = args.model;

        std::thread::spawn(move || {
            run_transcription_worker(args, state_bg, cancel_bg, ctx);
        });

        Self {
            file_name,
            parent_dir,
            model,
            started_at: Instant::now(),
            state,
            cancel,
            copied_at: None,
        }
    }
}

fn run_transcription_worker(
    args: TranscribeArgs,
    state: Arc<Mutex<SharedJobState>>,
    cancel: Arc<AtomicBool>,
    ctx: egui::Context,
) {
    let run_result = (|| -> Result<()> {
        let cfg = AppConfig::load()?;
        let formats = args
            .format
            .filter(|f| !f.is_empty())
            .unwrap_or(cfg.formats);
        let language = args.language.unwrap_or(cfg.language);
        let translate = args.translate.unwrap_or(cfg.translate);
        let threads = args.threads.or(cfg.threads);
        let started = Instant::now();

        // 1. Model check / streaming download
        let dl_start = Instant::now();
        let mut last_ui_tick = Instant::now() - Duration::from_secs(1);
        let model_path = ensure_model_downloaded_with_progress(
            args.model,
            |downloaded, total| {
                if last_ui_tick.elapsed() < Duration::from_millis(60) && Some(downloaded) != total {
                    return;
                }
                last_ui_tick = Instant::now();
                let secs = dl_start.elapsed().as_secs_f64().max(0.05);
                let speed = downloaded as f64 / secs;
                let (progress, text) = match total {
                    Some(t) if t > 0 => (
                        Some((downloaded as f32 / t as f32).clamp(0.0, 1.0)),
                        format!(
                            "Downloading Whisper '{}' model — {} / {} ({}/s)",
                            args.model.display_name(),
                            format_bytes(downloaded),
                            format_bytes(t),
                            format_bytes(speed as u64),
                        ),
                    ),
                    _ => (
                        None,
                        format!(
                            "Downloading Whisper '{}' model — {}",
                            args.model.display_name(),
                            format_bytes(downloaded)
                        ),
                    ),
                };
                if let Ok(mut s) = state.lock() {
                    s.stage = Stage::Downloading;
                    s.progress = progress;
                    s.status_text = text;
                }
                ctx.request_repaint();
            },
            &cancel,
        )?;

        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Cancelled by user"));
        }

        // 2. Audio / video extraction & resampling
        if let Ok(mut s) = state.lock() {
            s.stage = Stage::Extracting;
            s.progress = None;
            s.status_text = "Extracting & resampling audio to 16 kHz mono...".to_string();
        }
        ctx.request_repaint();

        let decoded = decode_to_whisper_pcm(&args.file)?;
        if cancel.load(Ordering::Relaxed) {
            return Err(anyhow!("Cancelled by user"));
        }

        // 3. Load model & transcribe with live progress + segment streaming
        if let Ok(mut s) = state.lock() {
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
        ctx.request_repaint();

        let state_prog = Arc::clone(&state);
        let ctx_prog = ctx.clone();
        let on_progress = Arc::new(move |pct: i32| {
            if let Ok(mut s) = state_prog.lock() {
                s.stage = Stage::Transcribing;
                s.progress = Some((pct as f32 / 100.0).clamp(0.0, 1.0));
                s.status_text = format!("Transcribing with OpenAI Whisper... {pct}%");
            }
            ctx_prog.request_repaint();
        });

        let state_seg = Arc::clone(&state);
        let ctx_seg = ctx.clone();
        let on_segment = Arc::new(move |seg: TranscriptSegment| {
            if let Ok(mut s) = state_seg.lock() {
                s.stage = Stage::Transcribing;
                s.live_segments.push(seg.text);
            }
            ctx_seg.request_repaint();
        });

        let options = TranscribeOptions {
            model: Some(args.model),
            language: Some(language),
            translate,
            threads,
            force_cpu: args.cpu,
            show_cli_progress: false,
            on_progress: Some(on_progress),
            on_segment: Some(on_segment),
            cancel: Some(Arc::clone(&cancel)),
        };

        let result = transcribe_samples(&model_path, &decoded.samples, &options)?;

        // 4. Write transcript files next to original file
        let written = write_outputs(&args.file, &result.segments, &formats)?;
        let total_elapsed = started.elapsed().as_secs_f64();

        if let Ok(mut s) = state.lock() {
            s.stage = Stage::Done;
            s.progress = Some(1.0);
            s.accelerator_label = result.accelerator.short_label();
            s.is_gpu = result.accelerator.is_gpu();
            s.detected_language = result.detected_language.clone();
            s.live_segments = result.segments.iter().map(|seg| seg.text.clone()).collect();
            s.saved_paths = written;
            s.finished_elapsed = Some(total_elapsed);
            s.status_text = match &result.detected_language {
                Some(lang) => format!(
                    "Done in {:.1}s (Whisper: {:.1}s) — Detected: {lang}",
                    total_elapsed, result.elapsed_secs
                ),
                None => format!(
                    "Done in {:.1}s (Whisper: {:.1}s)",
                    total_elapsed, result.elapsed_secs
                ),
            };
        }
        ctx.request_repaint();
        Ok(())
    })();

    if let Err(err) = run_result {
        if let Ok(mut s) = state.lock() {
            if cancel.load(Ordering::Relaxed) {
                s.stage = Stage::Cancelled;
                s.status_text = "Transcription cancelled.".to_string();
            } else {
                s.stage = Stage::Failed;
                s.status_text = "Transcription failed".to_string();
                s.error_message = Some(format!("{err:#}"));
            }
        }
        ctx.request_repaint();
    }
}

impl eframe::App for TranscribeApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let snapshot = {
            let s = self.state.lock().unwrap();
            (
                s.stage.clone(),
                s.status_text.clone(),
                s.progress,
                s.accelerator_label.clone(),
                s.is_gpu,
                s.audio_info.clone(),
                s.live_segments.clone(),
                s.saved_paths.clone(),
                s.error_message.clone(),
                s.finished_elapsed,
            )
        };

        let (
            stage,
            status_text,
            progress,
            accel_label,
            is_gpu,
            audio_info,
            live_segments,
            saved_paths,
            error_message,
            finished_elapsed,
        ) = snapshot;

        let is_running = matches!(
            stage,
            Stage::Downloading | Stage::Extracting | Stage::LoadingModel | Stage::Transcribing
        );
        if is_running {
            ctx.request_repaint_after(Duration::from_millis(120));
        }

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
                    }
                });

                ui.add_space(12.0);

                // Progress Card
                card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let status_color = match stage {
                        Stage::Done => egui::Color32::from_rgb(110, 231, 183),
                        Stage::Failed => egui::Color32::from_rgb(248, 113, 113),
                        Stage::Cancelled => egui::Color32::from_rgb(245, 194, 122),
                        _ => egui::Color32::WHITE,
                    };
                    ui.label(egui::RichText::new(&status_text).size(13.5).strong().color(status_color));
                    ui.add_space(8.0);

                    let bar_val = match progress {
                        Some(p) => p,
                        None if is_running => {
                            // Smooth pulsing progress bar during indeterminate stages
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

                ui.add_space(12.0);

                // Live Transcript Preview Area (fills remaining vertical space above footer)
                let footer_reserve = if !saved_paths.is_empty() { 70.0 } else { 44.0 };
                let preview_height = (ui.available_height() - footer_reserve).max(95.0);

                card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.set_height(preview_height);

                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .stick_to_bottom(is_running)
                        .show(ui, |ui| {
                            if live_segments.is_empty() {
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
                                let mut full_text = live_segments.join("\n");
                                ui.add(
                                    egui::TextEdit::multiline(&mut full_text)
                                        .font(egui::TextStyle::Body)
                                        .frame(false)
                                        .desired_width(f32::INFINITY)
                                        .interactive(true),
                                );
                            }
                        });
                });

                if !saved_paths.is_empty() {
                    ui.add_space(6.0);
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
                        let secs = finished_elapsed.unwrap_or_else(|| self.started_at.elapsed().as_secs_f64());
                        ui.label(
                            egui::RichText::new(format!("Elapsed: {:.1}s", secs))
                                .size(12.5)
                                .color(TEXT_MUTED),
                        );

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if is_running {
                                let cancel_btn = egui::Button::new(
                                    egui::RichText::new("Cancel").color(egui::Color32::WHITE),
                                )
                                .fill(egui::Color32::from_rgb(72, 34, 38))
                                .stroke(egui::Stroke::new(1.0_f32, DANGER))
                                .corner_radius(6.0);
                                if ui.add(cancel_btn).clicked() {
                                    self.cancel.store(true, Ordering::Relaxed);
                                }
                            } else {
                                let close_btn = egui::Button::new(
                                    egui::RichText::new("Close").color(egui::Color32::WHITE),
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

                                        let folder_btn = egui::Button::new("Show in Folder")
                                            .corner_radius(6.0);
                                        if ui.add(folder_btn).clicked() {
                                            reveal_in_explorer(first_file);
                                        }
                                    }

                                    if !live_segments.is_empty() {
                                        let recently_copied = self
                                            .copied_at
                                            .is_some_and(|t| t.elapsed() < Duration::from_secs(2));
                                        let copy_label =
                                            if recently_copied { "Copied!" } else { "Copy Text" };
                                        let copy_btn =
                                            egui::Button::new(copy_label).corner_radius(6.0);
                                        if ui.add(copy_btn).clicked() {
                                            let segs: Vec<TranscriptSegment> = live_segments
                                                .iter()
                                                .map(|t| TranscriptSegment {
                                                    start_ms: 0,
                                                    end_ms: 0,
                                                    text: t.clone(),
                                                })
                                                .collect();
                                            ctx.copy_text(format_txt(&segs));
                                            self.copied_at = Some(Instant::now());
                                        }
                                    }
                                }
                            }
                        });
                    });
                });
            });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        // Ensure background download/inference aborts cleanly if user closes the window early.
        self.cancel.store(true, Ordering::Relaxed);
    }
}

// ============================================================================
// Helpers: Styling, Icon, OS File Actions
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

fn open_file_in_os(path: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("cmd")
            .args(["/C", "start", ""])
            .arg(path)
            .creation_flags(CREATE_NO_WINDOW)
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("xdg-open").arg(path).spawn();
    }
}

fn reveal_in_explorer(path: &Path) {
    #[cfg(windows)]
    {
        let _ = Command::new("explorer")
            .arg(format!("/select,{}", path.display()))
            .spawn();
    }
    #[cfg(not(windows))]
    {
        if let Some(parent) = path.parent() {
            let _ = Command::new("xdg-open").arg(parent).spawn();
        }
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

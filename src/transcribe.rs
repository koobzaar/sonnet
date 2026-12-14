use crate::models::{format_bytes, WhisperModel};
use crate::output::TranscriptSegment;
use anyhow::{anyhow, bail, Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use whisper_rs::{
    get_lang_str, get_lang_str_full, install_logging_hooks, FullParams, SamplingStrategy,
    SegmentCallbackData, WhisperContext, WhisperContextParameters,
};

/// Describes a detected GPU device available for Whisper acceleration.
#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub id: i32,
    pub name: String,
    pub free_vram_bytes: usize,
    pub total_vram_bytes: usize,
    pub backend: &'static str,
}

/// Active execution backend chosen for a transcription run.
#[derive(Debug, Clone)]
pub enum Accelerator {
    Gpu(GpuDeviceInfo),
    Cpu { threads: usize },
}

impl Accelerator {
    pub fn short_label(&self) -> String {
        match self {
            Self::Gpu(gpu) => format!("GPU ({}) — {}", gpu.backend, gpu.name),
            Self::Cpu { threads } => format!("CPU ({threads} threads)"),
        }
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }
}

/// Enumerates compatible GPUs available at runtime.
///
/// With the `vulkan` feature enabled, `ggml` orders discrete GPUs (NVIDIA, AMD, Intel Arc)
/// before integrated GPUs.
pub fn detect_gpus() -> Vec<GpuDeviceInfo> {
    install_logging_hooks();

    #[cfg(feature = "vulkan")]
    {
        whisper_rs::vulkan::list_devices()
            .into_iter()
            .map(|dev| GpuDeviceInfo {
                id: dev.id,
                name: dev.name,
                free_vram_bytes: dev.vram.free,
                total_vram_bytes: dev.vram.total,
                backend: "Vulkan",
            })
            .collect()
    }

    #[cfg(not(feature = "vulkan"))]
    {
        Vec::new()
    }
}

/// Picks the best accelerator for the requested model, automatically falling back to CPU
/// if no compatible GPU is present or VRAM is insufficient.
pub fn select_accelerator(model: Option<WhisperModel>, force_cpu: bool, threads: Option<usize>) -> Accelerator {
    if !force_cpu {
        let min_vram = model.map(|m| m.estimated_vram_bytes()).unwrap_or(0);
        let gpus = detect_gpus();

        // Prefer the first GPU with enough free VRAM (or total VRAM if driver reports 0 free).
        if let Some(best) = gpus.into_iter().find(|gpu| {
            let available = if gpu.free_vram_bytes > 0 {
                gpu.free_vram_bytes
            } else {
                gpu.total_vram_bytes
            };
            available == 0 || available >= min_vram
        }) {
            return Accelerator::Gpu(best);
        }
    }

    Accelerator::Cpu {
        threads: threads.unwrap_or_else(default_cpu_threads).clamp(1, 64),
    }
}

/// Human-readable hardware summary for UI and `status` command.
pub fn hardware_summary() -> String {
    let gpus = detect_gpus();
    if let Some(gpu) = gpus.first() {
        if gpu.total_vram_bytes > 0 {
            format!(
                "GPU ({}) — {} ({} VRAM)",
                gpu.backend,
                gpu.name,
                format_bytes(gpu.total_vram_bytes as u64)
            )
        } else {
            format!("GPU ({}) — {}", gpu.backend, gpu.name)
        }
    } else {
        format!("CPU ({} threads)", default_cpu_threads())
    }
}

/// Options controlling Whisper inference.
#[derive(Clone)]
pub struct TranscribeOptions {
    /// Model being executed (used to size VRAM checks cleanly).
    pub model: Option<WhisperModel>,
    /// ISO-639-1 language code (e.g. `"en"`, `"pt"`), or `None` / `"auto"` for auto-detection.
    pub language: Option<String>,
    /// Translate output to English instead of transcribing in source language.
    pub translate: bool,
    /// Optional explicit CPU thread count.
    pub threads: Option<usize>,
    /// Force CPU execution even when a GPU is available.
    pub force_cpu: bool,
    /// Show terminal `indicatif` progress bar (for CLI mode).
    pub show_cli_progress: bool,
    /// Optional progress callback (`0..=100`) for GUI mode.
    pub on_progress: Option<Arc<dyn Fn(i32) + Send + Sync>>,
    /// Optional live segment callback fired as Whisper decodes each segment.
    pub on_segment: Option<Arc<dyn Fn(TranscriptSegment) + Send + Sync>>,
    /// Optional cancellation flag checked by whisper.cpp between compute steps.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            model: None,
            language: None,
            translate: false,
            threads: None,
            force_cpu: false,
            show_cli_progress: true,
            on_progress: None,
            on_segment: None,
            cancel: None,
        }
    }
}

/// Output returned by the Whisper transcription engine.
#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    pub segments: Vec<TranscriptSegment>,
    pub detected_language: Option<String>,
    pub elapsed_secs: f64,
    pub accelerator: Accelerator,
}

/// Runs OpenAI Whisper inference locally via `whisper-rs` (`whisper.cpp`) on 16 kHz mono f32 audio.
///
/// Automatically uses Vulkan GPU + Flash Attention when a compatible GPU is available,
/// falling back gracefully to multi-threaded SIMD CPU if GPU initialization fails.
pub fn transcribe_samples(
    model_path: &Path,
    samples: &[f32],
    options: &TranscribeOptions,
) -> Result<TranscriptionResult> {
    let chosen = select_accelerator(options.model, options.force_cpu, options.threads);

    if samples.is_empty() {
        return Ok(TranscriptionResult {
            segments: Vec::new(),
            detected_language: None,
            elapsed_secs: 0.0,
            accelerator: chosen,
        });
    }

    if options
        .cancel
        .as_ref()
        .is_some_and(|c| c.load(Ordering::Relaxed))
    {
        bail!("Transcription cancelled by user");
    }

    // Silence noisy whisper.cpp / GGML stderr initialization logs.
    install_logging_hooks();

    let model_path_str = model_path.to_str().ok_or_else(|| {
        anyhow!(
            "Model path contains non-UTF-8 characters: {}",
            model_path.display()
        )
    })?;

    // Initialize WhisperContext on GPU with Flash Attention if available, falling back to CPU cleanly.
    let (ctx, active_accelerator) = load_context_with_fallback(model_path_str, chosen, options.threads)?;

    let mut state = ctx
        .create_state()
        .map_err(|e| anyhow!("Failed to create Whisper inference state: {e}"))?;

    // Greedy best_of=1 avoids redundant 5x decoder evaluations while whisper.cpp still
    // applies automatic temperature fallback on ambiguous audio chunks.
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

    let n_threads = match &active_accelerator {
        Accelerator::Gpu(_) => options
            .threads
            .unwrap_or_else(|| default_cpu_threads().min(4))
            .clamp(1, 16),
        Accelerator::Cpu { threads } => *threads,
    } as i32;

    params.set_n_threads(n_threads);
    params.set_translate(options.translate);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);

    match options.language.as_deref().map(str::trim) {
        None | Some("") | Some("auto") => params.set_language(None),
        Some(lang) => params.set_language(Some(lang)),
    }

    // Wire progress updates (CLI bar and/or GUI callback).
    let cli_bar = if options.show_cli_progress {
        let pb = ProgressBar::new(100);
        pb.set_style(
            ProgressStyle::with_template(
                "  [{elapsed_precise}] [{bar:36.green/black}] {pos:>3}% transcribing...",
            )
            .unwrap()
            .progress_chars("=> "),
        );
        Some(pb)
    } else {
        None
    };

    if cli_bar.is_some() || options.on_progress.is_some() {
        let pb_clone = cli_bar.clone();
        let cb_clone = options.on_progress.clone();
        params.set_progress_callback_safe(move |progress: i32| {
            let clamped = progress.clamp(0, 100);
            if let Some(pb) = &pb_clone {
                pb.set_position(clamped as u64);
            }
            if let Some(cb) = &cb_clone {
                cb(clamped);
            }
        });
    }

    // Wire real-time segment streaming callback if provided (used by GUI live preview).
    if let Some(seg_cb) = options.on_segment.clone() {
        params.set_segment_callback_safe_lossy(move |data: SegmentCallbackData| {
            let trimmed = data.text.trim();
            if !trimmed.is_empty() {
                seg_cb(TranscriptSegment {
                    start_ms: data.start_timestamp * 10,
                    end_ms: data.end_timestamp * 10,
                    text: trimmed.to_string(),
                });
            }
        });
    }

    // Wire safe raw abort callback backed by Arc<AtomicBool> (avoids whisper-rs 0.16
    // set_abort_callback_safe trampoline type-mismatch bug).
    let _cancel_keepalive = options.cancel.as_ref().map(|flag| {
        let ptr = Arc::as_ptr(flag) as *mut c_void;
        unsafe {
            params.set_abort_callback(Some(abort_trampoline));
            params.set_abort_callback_user_data(ptr);
        }
        Arc::clone(flag)
    });

    let started = Instant::now();
    let run_res = state.full(params, samples);

    if let Some(pb) = cli_bar {
        match &run_res {
            Ok(()) => {
                pb.set_position(100);
                pb.finish_and_clear();
            }
            Err(_) => pb.abandon(),
        }
    }

    if options
        .cancel
        .as_ref()
        .is_some_and(|c| c.load(Ordering::Relaxed))
    {
        bail!("Transcription cancelled by user");
    }

    run_res.context("Whisper transcription failed")?;

    let elapsed_secs = started.elapsed().as_secs_f64();

    let lang_id = state.full_lang_id_from_state();
    let detected_language = get_lang_str_full(lang_id)
        .map(|full| match get_lang_str(lang_id) {
            Some(code) => format!("{full} ({code})"),
            None => full.to_string(),
        })
        .or_else(|| get_lang_str(lang_id).map(str::to_string));

    let mut segments = Vec::new();
    for segment in state.as_iter() {
        let text = segment
            .to_str_lossy()
            .map_err(|e| anyhow!("Failed reading segment text: {e}"))?
            .into_owned();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }
        segments.push(TranscriptSegment {
            // whisper.cpp timestamps are in centiseconds (10 ms units).
            start_ms: segment.start_timestamp() * 10,
            end_ms: segment.end_timestamp() * 10,
            text: trimmed.to_string(),
        });
    }

    Ok(TranscriptionResult {
        segments,
        detected_language,
        elapsed_secs,
        accelerator: active_accelerator,
    })
}

fn load_context_with_fallback(
    model_path: &str,
    preferred: Accelerator,
    threads_override: Option<usize>,
) -> Result<(WhisperContext, Accelerator)> {
    if let Accelerator::Gpu(ref gpu) = preferred {
        let mut gpu_params = WhisperContextParameters::default();
        gpu_params.use_gpu(true);
        gpu_params.gpu_device(gpu.id);
        gpu_params.flash_attn(true);

        if let Ok(ctx) = WhisperContext::new_with_params(model_path, gpu_params) {
            return Ok((ctx, preferred));
        }

        // Retry GPU without Flash Attention in case an older GPU driver rejects FA shaders.
        let mut gpu_no_fa = WhisperContextParameters::default();
        gpu_no_fa.use_gpu(true);
        gpu_no_fa.gpu_device(gpu.id);
        gpu_no_fa.flash_attn(false);

        if let Ok(ctx) = WhisperContext::new_with_params(model_path, gpu_no_fa) {
            return Ok((ctx, preferred));
        }
    }

    let mut cpu_params = WhisperContextParameters::default();
    cpu_params.use_gpu(false);
    cpu_params.flash_attn(false);

    let ctx = WhisperContext::new_with_params(model_path, cpu_params)
        .map_err(|e| anyhow!("Failed to load Whisper model '{model_path}': {e}"))?;

    let cpu_threads = threads_override
        .unwrap_or_else(default_cpu_threads)
        .clamp(1, 64);
    Ok((ctx, Accelerator::Cpu { threads: cpu_threads }))
}

unsafe extern "C" fn abort_trampoline(user_data: *mut c_void) -> bool {
    if user_data.is_null() {
        return false;
    }
    let flag = &*(user_data as *const AtomicBool);
    flag.load(Ordering::Relaxed)
}

/// Optimal CPU thread count for whisper.cpp SIMD kernels.
/// Using approximately physical cores avoids hyperthreading contention on AVX2 matmuls.
pub fn default_cpu_threads() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    if logical <= 4 {
        logical
    } else {
        (logical / 2).clamp(4, 12)
    }
}

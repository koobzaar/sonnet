use crate::audio::WHISPER_SAMPLE_RATE;
use crate::language::{is_supported_language, normalize_language_code};
use crate::models::{format_bytes, WhisperModel};
use crate::output::TranscriptSegment;
use anyhow::{anyhow, bail, Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(all(windows, feature = "vulkan"))]
use std::sync::OnceLock;
use std::time::Instant;
use whisper_rs::{
    get_lang_str, get_lang_str_full, install_logging_hooks, FullParams, SamplingStrategy,
    SegmentCallbackData, WhisperContext, WhisperContextParameters, WhisperSysContext,
    WhisperSysState,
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
            Self::Gpu(gpu) => format!("GPU ({}): {}", gpu.backend, gpu.name),
            Self::Cpu { threads } => format!("CPU ({threads} threads)"),
        }
    }

    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }
}

/// Checks whether `vulkan-1.dll` can be loaded at runtime on Windows (paired with
/// `/DELAYLOAD:vulkan-1.dll` in `build.rs`) so machines without a Vulkan driver never crash.
#[cfg(all(windows, feature = "vulkan"))]
fn vulkan_runtime_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| unsafe {
        use windows::core::w;
        use windows::Win32::Foundation::FreeLibrary;
        use windows::Win32::System::LibraryLoader::LoadLibraryW;
        match LoadLibraryW(w!("vulkan-1.dll")) {
            Ok(module) => {
                let _ = FreeLibrary(module);
                true
            }
            Err(_) => false,
        }
    })
}

/// Enumerates compatible GPUs available at runtime.
///
/// With the `vulkan` feature enabled, `ggml` orders discrete GPUs (NVIDIA, AMD, Intel Arc)
/// before integrated GPUs.
pub fn detect_gpus() -> Vec<GpuDeviceInfo> {
    install_logging_hooks();

    #[cfg(feature = "vulkan")]
    {
        #[cfg(windows)]
        if !vulkan_runtime_available() {
            return Vec::new();
        }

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

    #[cfg(all(not(feature = "vulkan"), feature = "cuda"))]
    {
        vec![GpuDeviceInfo {
            id: 0,
            name: "CUDA Device 0".to_string(),
            free_vram_bytes: 0,
            total_vram_bytes: 0,
            backend: "CUDA",
        }]
    }

    #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
    {
        Vec::new()
    }
}

/// Picks the best accelerator for the requested model, automatically falling back to CPU
/// if no compatible GPU is present or VRAM is insufficient.
pub fn select_accelerator(
    model: Option<WhisperModel>,
    force_cpu: bool,
    threads: Option<usize>,
) -> Accelerator {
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
                "GPU ({}): {} ({} VRAM)",
                gpu.backend,
                gpu.name,
                format_bytes(gpu.total_vram_bytes as u64)
            )
        } else {
            format!("GPU ({}): {}", gpu.backend, gpu.name)
        }
    } else {
        format!("CPU ({} threads)", default_cpu_threads())
    }
}

/// A loaded Whisper model context ready for one or more inference runs.
///
/// Caching this across GUI re-transcriptions avoids re-reading gigabytes of weights from disk
/// and recompiling Vulkan compute pipelines when switching languages.
pub struct LoadedWhisperModel {
    ctx: WhisperContext,
    pub accelerator: Accelerator,
    pub model_path: PathBuf,
}

impl LoadedWhisperModel {
    pub fn load(
        model_path: &Path,
        model: Option<WhisperModel>,
        force_cpu: bool,
        threads: Option<usize>,
    ) -> Result<Self> {
        install_logging_hooks();

        let model_path_str = model_path.to_str().ok_or_else(|| {
            anyhow!(
                "Model path contains non-UTF-8 characters: {}",
                model_path.display()
            )
        })?;

        let chosen = select_accelerator(model, force_cpu, threads);
        let (ctx, active_accelerator) =
            load_context_with_fallback(model_path_str, chosen, threads)?;

        Ok(Self {
            ctx,
            accelerator: active_accelerator,
            model_path: model_path.to_path_buf(),
        })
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
    pub detected_language_code: Option<String>,
    pub elapsed_secs: f64,
    pub accelerator: Accelerator,
}

/// Loads the Whisper model and runs transcription in one call.
pub fn transcribe_samples(
    model_path: &Path,
    samples: &[f32],
    options: &TranscribeOptions,
) -> Result<TranscriptionResult> {
    if samples.is_empty() {
        let chosen = select_accelerator(options.model, options.force_cpu, options.threads);
        return Ok(TranscriptionResult {
            segments: Vec::new(),
            detected_language: None,
            detected_language_code: None,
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

    let loaded = LoadedWhisperModel::load(
        model_path,
        options.model,
        options.force_cpu,
        options.threads,
    )?;

    transcribe_with_loaded_model(&loaded, samples, options)
}

/// Runs OpenAI Whisper inference using an already-loaded [`LoadedWhisperModel`].
pub fn transcribe_with_loaded_model(
    loaded: &LoadedWhisperModel,
    samples: &[f32],
    options: &TranscribeOptions,
) -> Result<TranscriptionResult> {
    if samples.is_empty() {
        return Ok(TranscriptionResult {
            segments: Vec::new(),
            detected_language: None,
            detected_language_code: None,
            elapsed_secs: 0.0,
            accelerator: loaded.accelerator.clone(),
        });
    }

    if samples.len() > i32::MAX as usize {
        bail!("Audio recording is too long for a single Whisper pass (> 37 hours)");
    }

    if options
        .cancel
        .as_ref()
        .is_some_and(|c| c.load(Ordering::Relaxed))
    {
        bail!("Transcription cancelled by user");
    }

    // Validate requested language early so invalid codes never silently corrupt SOT tokens.
    let requested_lang = match options.language.as_deref() {
        None => "auto".to_string(),
        Some(raw) => {
            if !is_supported_language(raw) {
                bail!(
                    "Unsupported Whisper language '{}'. Use 'auto' or an ISO-639-1 code such as 'en', 'pt', 'es', 'fr', 'de'.",
                    raw.trim()
                );
            }
            normalize_language_code(raw)
        }
    };

    let mut state = loaded
        .ctx
        .create_state()
        .map_err(|e| anyhow!("Failed to create Whisper inference state: {e}"))?;

    // Greedy best_of=1 avoids redundant 5x decoder evaluations while whisper.cpp still
    // applies automatic temperature fallback on ambiguous audio chunks.
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

    let n_threads = match &loaded.accelerator {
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

    // When auto-detecting on a multilingual model, probe 30s active-speech windows (skipping
    // leading silence/intro music and aggregating multiple windows when confidence is low)
    // instead of letting whisper.cpp blindly probe only offset 0ms.
    let resolved_auto_lang: Option<String> =
        if requested_lang == "auto" && loaded.ctx.is_multilingual() {
            detect_language_multi_window(
                &mut state,
                samples,
                n_threads as usize,
                options.cancel.as_ref(),
            )?
        } else {
            None
        };

    if options
        .cancel
        .as_ref()
        .is_some_and(|c| c.load(Ordering::Relaxed))
    {
        bail!("Transcription cancelled by user");
    }

    if requested_lang == "auto" {
        match resolved_auto_lang.as_deref() {
            Some(code) => params.set_language(Some(code)),
            None => params.set_language(None),
        }
    } else {
        params.set_language(Some(&requested_lang));
    }

    // Wire progress updates via stack-owned raw C trampoline (avoids whisper-rs 0.16 closure leak).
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

    let progress_ctx = ProgressBridge {
        cli_bar: cli_bar.clone(),
        callback: options.on_progress.clone(),
    };
    if progress_ctx.cli_bar.is_some() || progress_ctx.callback.is_some() {
        let ptr = (&progress_ctx as *const ProgressBridge) as *mut c_void;
        unsafe {
            params.set_progress_callback(Some(progress_trampoline));
            params.set_progress_callback_user_data(ptr);
        }
    }

    // Wrap segment callback in a clearable slot so even though whisper-rs 0.16 does not free
    // its internal closure box on Drop, all captured GUI/Arc state is released immediately on return.
    let _segment_guard = options.on_segment.clone().map(|cb| {
        let slot: Arc<Mutex<Option<Arc<dyn Fn(TranscriptSegment) + Send + Sync>>>> =
            Arc::new(Mutex::new(Some(cb)));
        let slot_for_cb = Arc::clone(&slot);
        params.set_segment_callback_safe_lossy(move |data: SegmentCallbackData| {
            let trimmed = data.text.trim();
            if trimmed.is_empty() {
                return;
            }
            let cb_opt = slot_for_cb.lock().ok().and_then(|g| g.clone());
            if let Some(seg_cb) = cb_opt {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    seg_cb(TranscriptSegment {
                        start_ms: data.start_timestamp * 10,
                        end_ms: data.end_timestamp * 10,
                        text: trimmed.to_string(),
                    });
                }));
            }
        });
        ClearOnDrop(slot)
    });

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

    // Avoid reporting a misleading default "english (en)" when ultra-short (<100ms) audio
    // skipped decoding and yielded zero segments under auto-detect.
    let (detected_language, detected_language_code) =
        if segments.is_empty() && requested_lang == "auto" && resolved_auto_lang.is_none() {
            (None, None)
        } else {
            let lang_id = state.full_lang_id_from_state();
            let code = get_lang_str(lang_id).map(str::to_string);
            let full = get_lang_str_full(lang_id)
                .map(|name| match &code {
                    Some(c) => format!("{name} ({c})"),
                    None => name.to_string(),
                })
                .or_else(|| code.clone());
            (full, code)
        };

    Ok(TranscriptionResult {
        segments,
        detected_language,
        detected_language_code,
        elapsed_secs,
        accelerator: loaded.accelerator.clone(),
    })
}

/// Selects up to 3 active-speech probe offsets (in milliseconds) for Whisper language detection.
///
/// Skipping leading silence/quiet intros and probing multiple speech-bearing windows avoids
/// whisper.cpp's common failure mode of defaulting to English when offset `0ms` is quiet or noisy.
pub fn select_speech_probe_offsets_ms(samples: &[f32], sample_rate: u32) -> Vec<usize> {
    if samples.is_empty() || sample_rate == 0 {
        return vec![0];
    }

    let sr = sample_rate as usize;
    let total_secs = samples.len() / sr;
    if total_secs <= 5 {
        return vec![0];
    }

    // Compute per-second RMS energy across the audio.
    let frame_rms: Vec<f32> = (0..total_secs)
        .map(|sec| {
            let start = sec * sr;
            let end = ((sec + 1) * sr).min(samples.len());
            let slice = &samples[start..end];
            if slice.is_empty() {
                return 0.0;
            }
            let sum_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
            (sum_sq / slice.len() as f64).sqrt() as f32
        })
        .collect();

    let mut sorted_rms = frame_rms.clone();
    sorted_rms.sort_by(|a, b| a.total_cmp(b));
    let p90_idx = ((sorted_rms.len() as f64 * 0.90).floor() as usize).min(sorted_rms.len() - 1);
    let p90 = sorted_rms[p90_idx];
    if p90 < 0.0015 {
        // Effectively silent audio; fall back to offset 0.
        return vec![0];
    }

    // Adaptive threshold that never exceeds p90 even on quiet microphone recordings.
    let threshold = (p90 * 0.25).clamp(0.001, p90 * 0.5);
    let is_active = |sec: usize| frame_rms.get(sec).copied().unwrap_or(0.0) >= threshold;

    // Find the earliest second >= min_sec (up to max_sec inclusive) that starts a
    // sustained active segment (>= 2 active seconds in a 5-second lookahead).
    let find_active_start = |min_sec: usize, max_sec: usize| -> Option<usize> {
        if min_sec > max_sec || min_sec >= total_secs {
            return None;
        }
        let upper = max_sec.min(total_secs - 1);
        for s in min_sec..=upper {
            if !is_active(s) {
                continue;
            }
            let lookahead_end = (s + 5).min(total_secs);
            let active_count = (s..lookahead_end).filter(|&k| is_active(k)).count();
            if active_count >= 2 {
                return Some(s);
            }
        }
        (min_sec..=upper).find(|&s| is_active(s))
    };

    let last_valid_sec = total_secs.saturating_sub(5);
    let first_sec = find_active_start(0, last_valid_sec).unwrap_or(0);
    let mut offsets_sec = vec![first_sec];

    // Add up to two more well-spaced windows on longer recordings so ambiguous intros do not dominate.
    if total_secs >= 45 {
        let min_second = (first_sec + 25).max((total_secs * 35) / 100);
        if let Some(sec2) = find_active_start(min_second, last_valid_sec) {
            offsets_sec.push(sec2);

            if total_secs >= 90 {
                let min_third = (sec2 + 25).max((total_secs * 65) / 100);
                if let Some(sec3) = find_active_start(min_third, last_valid_sec) {
                    offsets_sec.push(sec3);
                }
            }
        }
    }

    offsets_sec.into_iter().map(|s| s * 1_000).collect()
}

/// Runs Whisper's language detector across 1 to 3 sliced 30-second active-speech windows.
///
/// Slicing only 30 seconds per probe avoids running `pcm_to_mel` across an entire multi-hour
/// recording twice.
fn detect_language_multi_window(
    state: &mut whisper_rs::WhisperState,
    samples: &[f32],
    threads: usize,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Option<String>> {
    const WINDOW_SAMPLES: usize = (WHISPER_SAMPLE_RATE as usize) * 30;
    const MIN_PROBE_SAMPLES: usize = (WHISPER_SAMPLE_RATE as usize) / 2; // 0.5s minimum

    if samples.len() < MIN_PROBE_SAMPLES {
        return Ok(None);
    }

    let threads = threads.max(1);
    let offsets_ms = select_speech_probe_offsets_ms(samples, WHISPER_SAMPLE_RATE);

    let mut accumulated_probs: Vec<f32> = Vec::new();
    let mut probes_succeeded = 0usize;

    for (idx, offset_ms) in offsets_ms.into_iter().enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("Transcription cancelled by user");
        }

        let start_sample = (offset_ms / 10) * (WHISPER_SAMPLE_RATE as usize / 100);
        if start_sample >= samples.len() {
            continue;
        }
        let end_sample = (start_sample + WINDOW_SAMPLES).min(samples.len());
        let window = &samples[start_sample..end_sample];
        if window.len() < MIN_PROBE_SAMPLES {
            continue;
        }

        if state.pcm_to_mel(window, threads).is_err() {
            continue;
        }
        let Ok((best_id, probs)) = state.lang_detect(0, threads) else {
            continue;
        };

        let best_prob = probs.get(best_id as usize).copied().unwrap_or(0.0);

        // Fast path: if the first active-speech window is already high-confidence (>= 85%),
        // skip extra encoder passes.
        if idx == 0 && best_prob >= 0.85 {
            return Ok(get_lang_str(best_id).map(str::to_string));
        }

        if accumulated_probs.len() < probs.len() {
            accumulated_probs.resize(probs.len(), 0.0);
        }
        for (acc, &p) in accumulated_probs.iter_mut().zip(probs.iter()) {
            *acc += p;
        }
        probes_succeeded += 1;
    }

    if probes_succeeded == 0 || accumulated_probs.is_empty() {
        return Ok(None);
    }

    let best_id = accumulated_probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(id, _)| id as i32);

    Ok(best_id.and_then(get_lang_str).map(str::to_string))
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

    let ctx = WhisperContext::new_with_params(model_path, cpu_params).map_err(|e| {
        anyhow!(
            "Failed to load Whisper model '{model_path}': {e}. If the model file is corrupted, delete it with `sonnet models remove <model>` and retry."
        )
    })?;

    let cpu_threads = threads_override
        .unwrap_or_else(default_cpu_threads)
        .clamp(1, 64);
    Ok((ctx, Accelerator::Cpu { threads: cpu_threads }))
}

struct ProgressBridge {
    cli_bar: Option<ProgressBar>,
    callback: Option<Arc<dyn Fn(i32) + Send + Sync>>,
}

unsafe extern "C" fn progress_trampoline(
    _ctx: *mut WhisperSysContext,
    _state: *mut WhisperSysState,
    progress: c_int,
    user_data: *mut c_void,
) {
    if user_data.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let bridge = &*(user_data as *const ProgressBridge);
        let clamped = progress.clamp(0, 100);
        if let Some(pb) = &bridge.cli_bar {
            pb.set_position(clamped as u64);
        }
        if let Some(cb) = &bridge.callback {
            cb(clamped);
        }
    }));
}

struct ClearOnDrop<T>(Arc<Mutex<Option<T>>>);
impl<T> Drop for ClearOnDrop<T> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.0.lock() {
            *guard = None;
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_leading_silence_when_selecting_probe_offsets() {
        let sr = WHISPER_SAMPLE_RATE as usize;
        // 15s silence followed by 20s speech-level sine wave
        let mut samples = vec![0.0_f32; 15 * sr];
        for i in 0..(20 * sr) {
            samples.push((i as f32 * 0.08).sin() * 0.25);
        }

        let offsets = select_speech_probe_offsets_ms(&samples, WHISPER_SAMPLE_RATE);
        assert_eq!(offsets, vec![15_000]);
    }

    #[test]
    fn handles_quiet_recordings_without_falling_back_to_leading_silence() {
        let sr = WHISPER_SAMPLE_RATE as usize;
        // 12s silence followed by 20s quiet speech (~0.005 RMS, previously broken by 0.008 clamp)
        let mut samples = vec![0.0_f32; 12 * sr];
        for i in 0..(20 * sr) {
            samples.push((i as f32 * 0.08).sin() * 0.007);
        }

        let offsets = select_speech_probe_offsets_ms(&samples, WHISPER_SAMPLE_RATE);
        assert_eq!(offsets, vec![12_000]);
    }

    #[test]
    fn selects_multiple_spaced_windows_for_long_audio() {
        let sr = WHISPER_SAMPLE_RATE as usize;
        // 120s audio: 10s silence + 110s speech
        let mut samples = vec![0.0_f32; 10 * sr];
        for i in 0..(110 * sr) {
            samples.push((i as f32 * 0.08).sin() * 0.25);
        }

        let offsets = select_speech_probe_offsets_ms(&samples, WHISPER_SAMPLE_RATE);
        assert_eq!(offsets.len(), 3);
        assert_eq!(offsets[0], 10_000);
        assert!(offsets[1] >= 35_000, "second offset too early: {:?}", offsets);
        assert!(offsets[2] >= 75_000, "third offset too early: {:?}", offsets);
    }

    #[test]
    fn falls_back_to_zero_for_short_or_silent_audio() {
        let sr = WHISPER_SAMPLE_RATE as usize;
        assert_eq!(
            select_speech_probe_offsets_ms(&vec![0.0_f32; 30 * sr], WHISPER_SAMPLE_RATE),
            vec![0]
        );
        assert_eq!(
            select_speech_probe_offsets_ms(&vec![0.2_f32; 3 * sr], WHISPER_SAMPLE_RATE),
            vec![0]
        );
    }
}

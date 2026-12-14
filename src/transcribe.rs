use crate::output::TranscriptSegment;
use anyhow::{anyhow, Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use std::path::Path;
use std::time::Instant;
use whisper_rs::{
    get_lang_str, get_lang_str_full, install_logging_hooks, FullParams, SamplingStrategy,
    WhisperContext, WhisperContextParameters,
};

/// Options controlling Whisper inference.
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    /// ISO-639-1 language code (e.g. `"en"`, `"pt"`), or `None` / `"auto"` for auto-detection.
    pub language: Option<String>,
    /// Translate output to English instead of transcribing in source language.
    pub translate: bool,
    /// Optional explicit CPU thread count (defaults to logical cores capped sensibly).
    pub threads: Option<usize>,
    /// Show interactive progress bar during transcription.
    pub show_progress: bool,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            translate: false,
            threads: None,
            show_progress: true,
        }
    }
}

/// Output returned by the Whisper transcription engine.
#[derive(Debug, Clone)]
pub struct TranscriptionResult {
    pub segments: Vec<TranscriptSegment>,
    pub detected_language: Option<String>,
    pub elapsed_secs: f64,
}

/// Runs OpenAI Whisper inference locally via `whisper-rs` (`whisper.cpp`) on 16 kHz mono f32 audio.
pub fn transcribe_samples(
    model_path: &Path,
    samples: &[f32],
    options: &TranscribeOptions,
) -> Result<TranscriptionResult> {
    if samples.is_empty() {
        return Ok(TranscriptionResult {
            segments: Vec::new(),
            detected_language: None,
            elapsed_secs: 0.0,
        });
    }

    // Silence noisy whisper.cpp / GGML stderr initialization logs.
    install_logging_hooks();

    let model_path_str = model_path
        .to_str()
        .ok_or_else(|| anyhow!("Model path contains non-UTF-8 characters: {}", model_path.display()))?;

    let ctx_params = WhisperContextParameters::default();
    let ctx = WhisperContext::new_with_params(model_path_str, ctx_params)
        .map_err(|e| anyhow!("Failed to load Whisper model '{}': {e}", model_path.display()))?;

    let mut state = ctx
        .create_state()
        .map_err(|e| anyhow!("Failed to create Whisper inference state: {e}"))?;

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 5 });

    let n_threads = options
        .threads
        .unwrap_or_else(default_thread_count)
        .clamp(1, 64) as i32;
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

    let progress_bar = if options.show_progress {
        let pb = ProgressBar::new(100);
        pb.set_style(
            ProgressStyle::with_template(
                "  [{elapsed_precise}] [{bar:36.green/black}] {pos:>3}% transcribing...",
            )
            .unwrap()
            .progress_chars("=> "),
        );
        let pb_clone = pb.clone();
        params.set_progress_callback_safe(move |progress: i32| {
            pb_clone.set_position(progress.clamp(0, 100) as u64);
        });
        Some(pb)
    } else {
        None
    };

    let started = Instant::now();
    let run_res = state
        .full(params, samples)
        .context("Whisper transcription failed");

    if let Some(pb) = progress_bar {
        match &run_res {
            Ok(()) => {
                pb.set_position(100);
                pb.finish_and_clear();
            }
            Err(_) => pb.abandon(),
        }
    }
    run_res?;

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
    })
}

fn default_thread_count() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    // Use up to physical-like concurrency without oversubscribing on huge CPUs.
    if cores <= 4 {
        cores
    } else {
        (cores - 1).min(12)
    }
}

use anyhow::{anyhow, bail, Context, Result};
use std::f64::consts::PI;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Target sample rate required by OpenAI Whisper (16 kHz mono f32 PCM).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Number of fractional phases in the precomputed polyphase FIR filter table.
const POLYPHASE_PHASES: usize = 256;

/// Metadata returned alongside decoded 16 kHz mono PCM samples.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub duration_secs: f64,
    pub backend: &'static str,
}

/// Decodes any supported audio or video file into 16 kHz mono `f32` PCM samples.
pub fn decode_to_whisper_pcm(path: &Path) -> Result<DecodedAudio> {
    decode_to_whisper_pcm_with_cancel(path, None)
}

/// Decodes any supported audio or video file into 16 kHz mono `f32` PCM samples,
/// supporting cooperative cancellation.
///
/// Strategy on Windows:
/// 1. Windows Media Foundation (`IMFSourceReader`): native OS decoder for MP4, MOV,
///    M4A, MP3, WAV, WMA, WMV, AVI, AAC, FLAC, MKV, etc. (zero external tools).
/// 2. Pure-Rust Symphonia: decodes OGG Vorbis, FLAC, MP3, WAV, AAC, MP4, MKV/WebM.
/// 3. Optional `ffmpeg` on PATH: fallback for exotic formats/codecs (Opus, AC-3, FLV, TS).
pub fn decode_to_whisper_pcm_with_cancel(
    path: &Path,
    cancel: Option<&AtomicBool>,
) -> Result<DecodedAudio> {
    if !path.is_file() {
        bail!("Input file does not exist: {}", path.display());
    }

    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if is_cancelled() {
        bail!("Cancelled by user");
    }

    let mut errors: Vec<String> = Vec::new();

    #[cfg(windows)]
    {
        match decode_with_media_foundation(path, cancel) {
            Ok(samples) if !samples.is_empty() => {
                let duration_secs = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;
                return Ok(DecodedAudio {
                    samples,
                    duration_secs,
                    backend: "Windows Media Foundation",
                });
            }
            Ok(_) => errors.push("Windows Media Foundation: decoded 0 audio samples".to_string()),
            Err(err) => {
                if is_cancelled() {
                    return Err(err);
                }
                errors.push(format!("Windows Media Foundation: {err:#}"));
            }
        }
    }

    if is_cancelled() {
        bail!("Cancelled by user");
    }

    match decode_with_symphonia(path, cancel) {
        Ok(samples) if !samples.is_empty() => {
            let duration_secs = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;
            return Ok(DecodedAudio {
                samples,
                duration_secs,
                backend: "Symphonia (pure Rust)",
            });
        }
        Ok(_) => errors.push("Symphonia: decoded 0 audio samples".to_string()),
        Err(err) => {
            if is_cancelled() {
                return Err(err);
            }
            errors.push(format!("Symphonia: {err:#}"));
        }
    }

    if is_cancelled() {
        bail!("Cancelled by user");
    }

    match decode_with_ffmpeg(path, cancel) {
        Ok(samples) if !samples.is_empty() => {
            let duration_secs = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;
            return Ok(DecodedAudio {
                samples,
                duration_secs,
                backend: "FFmpeg",
            });
        }
        Ok(_) => errors.push("FFmpeg: decoded 0 audio samples".to_string()),
        Err(err) => {
            if is_cancelled() {
                return Err(err);
            }
            errors.push(format!("FFmpeg: {err:#}"));
        }
    }

    bail!(
        "Could not decode audio from '{}'.\nTried backends:\n  - {}\nTip: For uncommon codecs (like Opus, AC-3, or FLV), install FFmpeg (e.g. `winget install Gyan.FFmpeg`).",
        path.display(),
        errors.join("\n  - ")
    );
}

/// Mixes interleaved multi-channel f32 audio into mono f32 samples.
pub fn downmix_interleaved_to_mono(interleaved: &[f32], channels: usize, out: &mut Vec<f32>) {
    if channels == 0 {
        return;
    }
    if channels == 1 {
        out.extend_from_slice(interleaved);
        return;
    }
    let inv = 1.0_f32 / channels as f32;
    out.reserve(interleaved.len() / channels);
    if channels == 2 {
        for frame in interleaved.chunks_exact(2) {
            out.push((frame[0] + frame[1]) * 0.5);
        }
        return;
    }
    for frame in interleaved.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        out.push(sum * inv);
    }
}

/// Mixes raw little-endian 32-bit float interleaved bytes directly into mono f32 samples
/// without allocating an intermediate interleaved Vec.
#[cfg(windows)]
fn downmix_f32le_bytes_to_mono(bytes: &[u8], channels: usize, out: &mut Vec<f32>) {
    if channels == 0 || bytes.len() < channels * 4 {
        return;
    }
    let frame_bytes = channels * 4;
    out.reserve(bytes.len() / frame_bytes);
    if channels == 1 {
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
    } else if channels == 2 {
        for f in bytes.chunks_exact(8) {
            let l = f32::from_le_bytes([f[0], f[1], f[2], f[3]]);
            let r = f32::from_le_bytes([f[4], f[5], f[6], f[7]]);
            out.push((l + r) * 0.5);
        }
    } else {
        let inv = 1.0_f32 / channels as f32;
        for frame in bytes.chunks_exact(frame_bytes) {
            let mut sum = 0.0_f32;
            for c in frame.chunks_exact(4) {
                sum += f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            out.push(sum * inv);
        }
    }
}

/// Precomputed polyphase Hann-windowed sinc FIR resampler for streaming mono f32 speech audio.
///
/// Precomputing the filter kernel(s) once turns resampling from per-sample `sin()`/`cos()` calls
/// into tight SIMD-vectorizable `f32` multiply-accumulate loops (~50x-150x faster on long files)
/// while keeping peak memory bounded during streaming decode.
struct StreamingResampler {
    src_rate: u32,
    dst_rate: u32,
    ratio: f64,
    inv_ratio: f64,
    half_taps: usize,
    taps: usize,
    integer_step: Option<usize>,
    /// Either 1 kernel (when `integer_step.is_some()`) or `POLYPHASE_PHASES + 1` rows of `taps` weights.
    kernels: Vec<f32>,
    /// Sliding input window buffer with `buf_base_index` tracking the global input index of `buf[0]`.
    buf: Vec<f32>,
    buf_base_index: i64,
    total_input_samples: i64,
    next_output_index: u64,
}

impl StreamingResampler {
    fn new(src_rate: u32, dst_rate: u32) -> Self {
        if src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
            return Self {
                src_rate,
                dst_rate,
                ratio: 1.0,
                inv_ratio: 1.0,
                half_taps: 0,
                taps: 0,
                integer_step: None,
                kernels: Vec::new(),
                buf: Vec::new(),
                buf_base_index: 0,
                total_input_samples: 0,
                next_output_index: 0,
            };
        }

        let ratio = dst_rate as f64 / src_rate as f64;
        let inv_ratio = src_rate as f64 / dst_rate as f64;
        let cutoff = ratio.min(1.0) * 0.95;
        let half_taps = if ratio < 1.0 {
            ((12.0 / ratio).ceil() as usize).clamp(12, 48)
        } else {
            12
        };
        let taps = half_taps * 2;
        let integer_step = if src_rate % dst_rate == 0 {
            Some((src_rate / dst_rate) as usize)
        } else {
            None
        };

        let kernels = if integer_step.is_some() {
            build_sinc_kernel(0.0, half_taps, cutoff)
        } else {
            let mut table = Vec::with_capacity((POLYPHASE_PHASES + 1) * taps);
            for phase in 0..=POLYPHASE_PHASES {
                let frac = phase as f64 / POLYPHASE_PHASES as f64;
                table.extend_from_slice(&build_sinc_kernel(frac, half_taps, cutoff));
            }
            table
        };

        Self {
            src_rate,
            dst_rate,
            ratio,
            inv_ratio,
            half_taps,
            taps,
            integer_step,
            kernels,
            buf: Vec::with_capacity(taps * 4 + 8192),
            buf_base_index: 0,
            total_input_samples: 0,
            next_output_index: 0,
        }
    }

    fn src_rate(&self) -> u32 {
        self.src_rate
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if input.is_empty() || self.src_rate == 0 || self.dst_rate == 0 {
            return;
        }
        if self.src_rate == self.dst_rate {
            out.extend_from_slice(input);
            return;
        }

        self.buf.extend_from_slice(input);
        self.total_input_samples += input.len() as i64;
        self.drain_available(out, false);
    }

    fn finish(&mut self, out: &mut Vec<f32>) {
        if self.src_rate == 0 || self.dst_rate == 0 || self.src_rate == self.dst_rate {
            return;
        }
        if self.total_input_samples == 0 {
            return;
        }
        self.drain_available(out, true);
        self.buf.clear();
    }

    fn drain_available(&mut self, out: &mut Vec<f32>, flushing: bool) {
        let half = self.half_taps as i64;
        let taps = self.taps;
        let max_output_count = if flushing {
            ((self.total_input_samples as f64) * self.ratio)
                .round()
                .max(1.0) as u64
        } else {
            u64::MAX
        };

        let mut min_needed_global: i64 = self.buf_base_index;

        while self.next_output_index < max_output_count {
            let (center, phase_offset) = if let Some(step) = self.integer_step {
                ((self.next_output_index as i64) * (step as i64), 0usize)
            } else {
                let src_pos = (self.next_output_index as f64) * self.inv_ratio;
                let center = src_pos.floor() as i64;
                let frac = src_pos - center as f64;
                let phase = ((frac * POLYPHASE_PHASES as f64).round() as usize)
                    .min(POLYPHASE_PHASES);
                (center, phase * taps)
            };

            let first_global = center - half + 1;
            let last_global = center + half;

            if !flushing && last_global >= self.total_input_samples {
                min_needed_global = first_global;
                break;
            }

            let kernel = &self.kernels[phase_offset..phase_offset + taps];
            let sample = if first_global >= self.buf_base_index
                && last_global < self.total_input_samples
            {
                // Fast interior path: all taps in-bounds, tight SIMD-friendly f32 dot product.
                let start = (first_global - self.buf_base_index) as usize;
                let window = &self.buf[start..start + taps];
                let mut acc = 0.0_f32;
                for (&s, &w) in window.iter().zip(kernel.iter()) {
                    acc += s * w;
                }
                acc
            } else {
                // Boundary path (start/end of stream): re-normalize over available in-bounds taps.
                let mut acc = 0.0_f32;
                let mut weight_sum = 0.0_f32;
                for (tap_idx, &w) in kernel.iter().enumerate() {
                    let global_idx = first_global + tap_idx as i64;
                    if global_idx < self.buf_base_index || global_idx >= self.total_input_samples {
                        continue;
                    }
                    let local_idx = (global_idx - self.buf_base_index) as usize;
                    acc += self.buf[local_idx] * w;
                    weight_sum += w;
                }
                if weight_sum.abs() > 1e-6 {
                    acc / weight_sum
                } else {
                    0.0
                }
            };

            out.push(sample.clamp(-1.0, 1.0));
            self.next_output_index += 1;
            min_needed_global = first_global;
        }

        // Discard input samples that are strictly before what any future output sample needs.
        if !flushing && min_needed_global > self.buf_base_index {
            let drop_count = (min_needed_global - self.buf_base_index) as usize;
            if drop_count >= 2048 || drop_count * 2 >= self.buf.len() {
                let actual_drop = drop_count.min(self.buf.len());
                self.buf.drain(0..actual_drop);
                self.buf_base_index += actual_drop as i64;
            }
        }
    }
}

fn build_sinc_kernel(frac: f64, half_taps: usize, cutoff: f64) -> Vec<f32> {
    let taps = half_taps * 2;
    let half_f = half_taps as f64;
    let mut weights = Vec::with_capacity(taps);
    let mut sum = 0.0_f64;

    for idx in 0..taps {
        // Offset relative to center: k_offset in [-(half_taps-1) ..= half_taps]
        let k_offset = (idx as isize) - (half_taps as isize) + 1;
        let x = frac - (k_offset as f64);
        let u = x / half_f;
        let w = if u.abs() >= 1.0 {
            0.0
        } else {
            let window = 0.5 * (1.0 + (PI * u).cos());
            let sinc_arg = PI * cutoff * x;
            let sinc = if sinc_arg.abs() < 1e-12 {
                1.0
            } else {
                sinc_arg.sin() / sinc_arg
            };
            window * sinc
        };
        weights.push(w);
        sum += w;
    }

    let inv_sum = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
    weights.into_iter().map(|w| (w * inv_sum) as f32).collect()
}

/// Anti-aliased Hann-windowed sinc resampler for mono f32 speech audio.
pub fn resample_mono(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }

    let est_len = ((input.len() as f64) * (dst_rate as f64 / src_rate as f64))
        .round()
        .max(1.0) as usize;
    let mut out = Vec::with_capacity(est_len);
    let mut resampler = StreamingResampler::new(src_rate, dst_rate);
    resampler.push(input, &mut out);
    resampler.finish(&mut out);
    out
}

fn decode_with_symphonia(path: &Path, cancel: Option<&AtomicBool>) -> Result<Vec<f32>> {
    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("Unsupported container format")?;

    let mut format = probed.format;

    // Pick the first track for which Symphonia actually has a working decoder
    // (handles multi-track containers where track 0 is an unsupported codec like AC-3).
    let (track_id, mut decoder, initial_rate) = format
        .tracks()
        .iter()
        .filter(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .find_map(|t| {
            symphonia::default::get_codecs()
                .make(&t.codec_params, &DecoderOptions::default())
                .ok()
                .map(|dec| (t.id, dec, t.codec_params.sample_rate.unwrap_or(0)))
        })
        .ok_or_else(|| anyhow!("No supported audio track found"))?;

    let mut output = Vec::new();
    let mut mono_chunk = Vec::with_capacity(4096);
    let mut resampler: Option<StreamingResampler> = if initial_rate > 0 {
        Some(StreamingResampler::new(initial_rate, WHISPER_SAMPLE_RATE))
    } else {
        None
    };
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("Cancelled by user");
        }

        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(err).context("Error reading audio packet"),
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                let rate = spec.rate;
                if rate == 0 {
                    continue;
                }
                if resampler.as_ref().is_none_or(|r| r.src_rate() != rate) {
                    if let Some(mut prev) = resampler.take() {
                        prev.finish(&mut output);
                    }
                    resampler = Some(StreamingResampler::new(rate, WHISPER_SAMPLE_RATE));
                }

                let channels = spec.channels.count().max(1);
                let needed_frames = decoded.capacity() as u64;
                let buf = match &mut sample_buf {
                    Some(existing) if existing.capacity() >= decoded.frames() * channels => {
                        existing
                    }
                    _ => {
                        sample_buf = Some(SampleBuffer::<f32>::new(needed_frames, spec));
                        sample_buf.as_mut().unwrap()
                    }
                };
                buf.copy_interleaved_ref(decoded);
                mono_chunk.clear();
                downmix_interleaved_to_mono(buf.samples(), channels, &mut mono_chunk);
                if let Some(ref mut rs) = resampler {
                    rs.push(&mono_chunk, &mut output);
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(err) => return Err(err).context("Error decoding audio frame"),
        }
    }

    if let Some(mut rs) = resampler {
        rs.finish(&mut output);
    }

    Ok(output)
}

fn decode_with_ffmpeg(path: &Path, cancel: Option<&AtomicBool>) -> Result<Vec<f32>> {
    // Canonicalize or make absolute so filenames starting with '-' or containing ':'
    // are never misinterpreted by FFmpeg as flags or protocol prefixes.
    let abs_path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut input_arg = std::ffi::OsString::from("file:");
    input_arg.push(abs_path.as_os_str());

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-nostdin", "-i"])
        .arg(&input_arg)
        .args([
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .context("ffmpeg executable not found on PATH")?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Failed capturing ffmpeg stdout"))?;
    let stderr_handle = child.stderr.take().map(|mut err| {
        std::thread::spawn(move || {
            let mut s = String::new();
            let _ = err.read_to_string(&mut s);
            s
        })
    });

    // Stream decoded f32le PCM directly into Vec<f32> without double-buffering raw bytes.
    let mut samples = Vec::new();
    let mut buf = [0u8; 64 * 1024];
    let mut rem = [0u8; 4];
    let mut rem_len = 0usize;

    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            let _ = child.kill();
            let _ = child.wait();
            bail!("Cancelled by user");
        }
        let read = stdout
            .read(&mut buf)
            .context("Failed reading PCM stream from ffmpeg")?;
        if read == 0 {
            break;
        }
        let mut slice = &buf[..read];
        if rem_len > 0 {
            let need = 4 - rem_len;
            if slice.len() < need {
                rem[rem_len..rem_len + slice.len()].copy_from_slice(slice);
                rem_len += slice.len();
                continue;
            }
            rem[rem_len..4].copy_from_slice(&slice[..need]);
            samples.push(f32::from_le_bytes(rem));
            slice = &slice[need..];
            rem_len = 0;
        }
        let full_bytes = (slice.len() / 4) * 4;
        samples.reserve(full_bytes / 4);
        for chunk in slice[..full_bytes].chunks_exact(4) {
            samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let leftover = slice.len() - full_bytes;
        if leftover > 0 {
            rem[..leftover].copy_from_slice(&slice[full_bytes..]);
            rem_len = leftover;
        }
    }

    let status = child.wait().context("Failed waiting for ffmpeg process")?;
    let stderr_msg = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !status.success() {
        bail!("ffmpeg exited with {}: {}", status, stderr_msg.trim());
    }

    Ok(samples)
}

#[cfg(windows)]
fn decode_with_media_foundation(path: &Path, cancel: Option<&AtomicBool>) -> Result<Vec<f32>> {
    use windows::core::HSTRING;
    use windows::Win32::Foundation::RPC_E_CHANGED_MODE;
    use windows::Win32::Media::MediaFoundation::{
        MFAudioFormat_Float, MFCreateMediaType, MFCreateSourceReaderFromURL, MFMediaType_Audio,
        MFShutdown, MFStartup, IMFMediaType, MFSTARTUP_NOSOCKET, MF_MT_AUDIO_BITS_PER_SAMPLE,
        MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_MAJOR_TYPE,
        MF_MT_SUBTYPE, MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED, MF_SOURCE_READERF_ENDOFSTREAM,
        MF_SOURCE_READER_ALL_STREAMS, MF_SOURCE_READER_FIRST_AUDIO_STREAM, MF_VERSION,
    };
    use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};

    struct ComGuard(bool);
    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    struct MfGuard;
    impl Drop for MfGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = MFShutdown();
            }
        }
    }

    unsafe {
        let com_hr = CoInitializeEx(None, COINIT_MULTITHREADED);
        let should_uninit = if com_hr.is_ok() {
            true
        } else if com_hr == RPC_E_CHANGED_MODE {
            false
        } else {
            return Err(anyhow!("CoInitializeEx failed: {com_hr:?}"));
        };
        let _com_guard = ComGuard(should_uninit);

        MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET).context("MFStartup failed")?;
        let _mf_guard = MfGuard;

        let url = HSTRING::from(path.as_os_str());
        let reader = MFCreateSourceReaderFromURL(&url, None)
            .context("MFCreateSourceReaderFromURL failed")?;

        let all_streams = MF_SOURCE_READER_ALL_STREAMS.0 as u32;
        let first_audio = MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32;

        reader
            .SetStreamSelection(all_streams, false)
            .context("Failed to deselect Media Foundation streams")?;
        reader
            .SetStreamSelection(first_audio, true)
            .context("No audio stream found in media file")?;

        let partial_type: IMFMediaType =
            MFCreateMediaType().context("MFCreateMediaType failed")?;
        partial_type
            .SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)
            .context("Failed setting MF_MT_MAJOR_TYPE")?;
        partial_type
            .SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_Float)
            .context("Failed setting MFAudioFormat_Float")?;
        partial_type
            .SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 32)
            .context("Failed setting 32-bit float audio format")?;

        reader
            .SetCurrentMediaType(first_audio, None, &partial_type)
            .context("Media Foundation could not decode audio track to float PCM")?;

        let mut current_type = reader
            .GetCurrentMediaType(first_audio)
            .context("Failed querying negotiated audio media type")?;
        let mut sample_rate = current_type
            .GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND)
            .context("Missing audio sample rate")?;
        let mut channels = current_type
            .GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS)
            .context("Missing audio channel count")? as usize;

        let mut output = Vec::new();
        let mut mono_chunk = Vec::with_capacity(8192);
        let mut resampler = StreamingResampler::new(sample_rate, WHISPER_SAMPLE_RATE);

        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                bail!("Cancelled by user");
            }

            let mut flags: u32 = 0;
            let mut sample = None;
            reader
                .ReadSample(
                    first_audio,
                    0,
                    None,
                    Some(&mut flags),
                    None,
                    Some(&mut sample),
                )
                .context("Media Foundation ReadSample failed")?;

            if (flags & (MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32)) != 0 {
                current_type = reader
                    .GetCurrentMediaType(first_audio)
                    .context("Failed querying updated audio media type")?;
                let new_rate = current_type.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND)?;
                channels = current_type.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS)? as usize;
                if new_rate != sample_rate {
                    resampler.finish(&mut output);
                    sample_rate = new_rate;
                    resampler = StreamingResampler::new(sample_rate, WHISPER_SAMPLE_RATE);
                }
            }

            if let Some(sample) = sample {
                let buffer = sample
                    .ConvertToContiguousBuffer()
                    .context("ConvertToContiguousBuffer failed")?;
                let mut ptr = std::ptr::null_mut();
                let mut cur_len: u32 = 0;
                buffer
                    .Lock(&mut ptr, None, Some(&mut cur_len))
                    .context("IMFMediaBuffer::Lock failed")?;

                if !ptr.is_null() && cur_len >= 4 {
                    let bytes = std::slice::from_raw_parts(ptr, cur_len as usize);
                    mono_chunk.clear();
                    downmix_f32le_bytes_to_mono(bytes, channels.max(1), &mut mono_chunk);
                    resampler.push(&mono_chunk, &mut output);
                }

                let _ = buffer.Unlock();
            }

            if (flags & (MF_SOURCE_READERF_ENDOFSTREAM.0 as u32)) != 0 {
                break;
            }
        }

        resampler.finish(&mut output);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn downmix_stereo_averages_channels() {
        let stereo = vec![1.0_f32, -1.0, 0.5, 0.5, 0.0, 1.0];
        let mut mono = Vec::new();
        downmix_interleaved_to_mono(&stereo, 2, &mut mono);
        assert_eq!(mono, vec![0.0, 0.5, 0.5]);
    }

    #[test]
    fn resample_48k_to_16k_preserves_duration_and_tone() {
        let src_rate = 48_000u32;
        let duration = 1.0_f64;
        let n = (src_rate as f64 * duration) as usize;
        let freq = 440.0_f64;
        let input: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * freq * (i as f64 / src_rate as f64)).sin() as f32)
            .collect();

        let out = resample_mono(&input, src_rate, WHISPER_SAMPLE_RATE);
        assert_eq!(out.len(), WHISPER_SAMPLE_RATE as usize);

        let mut max_err = 0.0_f32;
        for i in 100..(out.len() - 100) {
            let expected =
                (2.0 * PI * freq * (i as f64 / WHISPER_SAMPLE_RATE as f64)).sin() as f32;
            max_err = max_err.max((out[i] - expected).abs());
        }
        assert!(max_err < 0.02, "max resampling error too high: {max_err}");
    }

    #[test]
    fn resample_44100_to_16k_streaming_matches_batch() {
        let src_rate = 44_100u32;
        let n = src_rate as usize;
        let freq = 440.0_f64;
        let input: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * freq * (i as f64 / src_rate as f64)).sin() as f32)
            .collect();

        let batch = resample_mono(&input, src_rate, WHISPER_SAMPLE_RATE);
        let mut streamed = Vec::new();
        let mut rs = StreamingResampler::new(src_rate, WHISPER_SAMPLE_RATE);
        for chunk in input.chunks(1024) {
            rs.push(chunk, &mut streamed);
        }
        rs.finish(&mut streamed);

        assert_eq!(batch.len(), streamed.len());
        let mut max_diff = 0.0_f32;
        for (a, b) in batch.iter().zip(streamed.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 1e-6, "streaming diverged from batch: {max_diff}");

        let mut max_err = 0.0_f32;
        for i in 100..(streamed.len() - 100) {
            let expected =
                (2.0 * PI * freq * (i as f64 / WHISPER_SAMPLE_RATE as f64)).sin() as f32;
            max_err = max_err.max((streamed[i] - expected).abs());
        }
        assert!(
            max_err < 0.02,
            "44.1k->16k max resampling error too high: {max_err}"
        );
    }

    #[test]
    fn decode_synthetic_wav_file() {
        let temp_path = std::env::temp_dir().join("sonnet_test_sine.wav");
        write_test_wav(&temp_path, 44_100, 2, 0.5);

        let decoded = decode_to_whisper_pcm(&temp_path).expect("should decode WAV");
        let _ = std::fs::remove_file(&temp_path);

        assert!(
            (decoded.duration_secs - 0.5).abs() < 0.05,
            "unexpected duration: {}",
            decoded.duration_secs
        );
        assert!(decoded.samples.len() > 7_000 && decoded.samples.len() < 9_000);
    }

    fn write_test_wav(path: &Path, sample_rate: u32, channels: u16, duration_secs: f64) {
        let num_frames = (sample_rate as f64 * duration_secs) as u32;
        let bits_per_sample: u16 = 16;
        let byte_rate = sample_rate * channels as u32 * (bits_per_sample as u32 / 8);
        let block_align = channels * (bits_per_sample / 8);
        let data_size = num_frames * block_align as u32;
        let riff_size = 36 + data_size;

        let mut f = File::create(path).unwrap();
        f.write_all(b"RIFF").unwrap();
        f.write_all(&riff_size.to_le_bytes()).unwrap();
        f.write_all(b"WAVE").unwrap();
        f.write_all(b"fmt ").unwrap();
        f.write_all(&16u32.to_le_bytes()).unwrap();
        f.write_all(&1u16.to_le_bytes()).unwrap(); // PCM
        f.write_all(&channels.to_le_bytes()).unwrap();
        f.write_all(&sample_rate.to_le_bytes()).unwrap();
        f.write_all(&byte_rate.to_le_bytes()).unwrap();
        f.write_all(&block_align.to_le_bytes()).unwrap();
        f.write_all(&bits_per_sample.to_le_bytes()).unwrap();
        f.write_all(b"data").unwrap();
        f.write_all(&data_size.to_le_bytes()).unwrap();

        for i in 0..num_frames {
            let t = i as f64 / sample_rate as f64;
            let sample = ((2.0 * PI * 440.0 * t).sin() * 16_000.0) as i16;
            for _ in 0..channels {
                f.write_all(&sample.to_le_bytes()).unwrap();
            }
        }
    }
}

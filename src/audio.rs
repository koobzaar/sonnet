use anyhow::{anyhow, bail, Context, Result};
use std::f64::consts::PI;
use std::fs::File;
use std::path::Path;
use std::process::{Command, Stdio};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Target sample rate required by OpenAI Whisper (16 kHz mono f32 PCM).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;

/// Metadata returned alongside decoded 16 kHz mono PCM samples.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub duration_secs: f64,
    pub backend: &'static str,
}

/// Decodes any supported audio or video file into 16 kHz mono `f32` PCM samples.
///
/// Strategy on Windows:
/// 1. Windows Media Foundation (`IMFSourceReader`) — native OS decoder for MP4, MOV,
///    M4A, MP3, WAV, WMA, WMV, AVI, AAC, FLAC, MKV, etc. (zero external tools).
/// 2. Pure-Rust Symphonia — decodes OGG Vorbis, FLAC, MP3, WAV, AAC, MP4, MKV/WebM.
/// 3. Optional `ffmpeg` on PATH — fallback for exotic formats/codecs (Opus, AC-3, FLV, TS).
pub fn decode_to_whisper_pcm(path: &Path) -> Result<DecodedAudio> {
    if !path.is_file() {
        bail!("Input file does not exist: {}", path.display());
    }

    let mut errors: Vec<String> = Vec::new();

    #[cfg(windows)]
    {
        match decode_with_media_foundation(path) {
            Ok((mono, rate)) if !mono.is_empty() => {
                let resampled = resample_mono(&mono, rate, WHISPER_SAMPLE_RATE);
                let duration_secs = resampled.len() as f64 / WHISPER_SAMPLE_RATE as f64;
                return Ok(DecodedAudio {
                    samples: resampled,
                    duration_secs,
                    backend: "Windows Media Foundation",
                });
            }
            Ok(_) => errors.push("Windows Media Foundation: decoded 0 audio samples".to_string()),
            Err(err) => errors.push(format!("Windows Media Foundation: {err:#}")),
        }
    }

    match decode_with_symphonia(path) {
        Ok((mono, rate)) if !mono.is_empty() => {
            let resampled = resample_mono(&mono, rate, WHISPER_SAMPLE_RATE);
            let duration_secs = resampled.len() as f64 / WHISPER_SAMPLE_RATE as f64;
            return Ok(DecodedAudio {
                samples: resampled,
                duration_secs,
                backend: "Symphonia (pure Rust)",
            });
        }
        Ok(_) => errors.push("Symphonia: decoded 0 audio samples".to_string()),
        Err(err) => errors.push(format!("Symphonia: {err:#}")),
    }

    match decode_with_ffmpeg(path) {
        Ok(samples) if !samples.is_empty() => {
            let duration_secs = samples.len() as f64 / WHISPER_SAMPLE_RATE as f64;
            return Ok(DecodedAudio {
                samples,
                duration_secs,
                backend: "FFmpeg",
            });
        }
        Ok(_) => errors.push("FFmpeg: decoded 0 audio samples".to_string()),
        Err(err) => errors.push(format!("FFmpeg: {err:#}")),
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
    for frame in interleaved.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        out.push(sum * inv);
    }
}

/// Anti-aliased Hann-windowed sinc resampler for mono f32 speech audio.
pub fn resample_mono(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }

    let ratio = dst_rate as f64 / src_rate as f64;
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    let mut output = Vec::with_capacity(out_len);

    // Cutoff frequency <= Nyquist of the lower sample rate to prevent aliasing.
    let cutoff = ratio.min(1.0) * 0.95;
    let half_taps: isize = if ratio < 1.0 {
        ((12.0 / ratio).ceil() as isize).clamp(12, 48)
    } else {
        12
    };
    let half_taps_f = half_taps as f64;
    let len_isize = input.len() as isize;

    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let center = src_pos.floor() as isize;
        let mut acc = 0.0_f64;
        let mut weight_sum = 0.0_f64;

        let start = (center - half_taps + 1).max(0);
        let end = (center + half_taps).min(len_isize - 1);

        for k in start..=end {
            let x = src_pos - k as f64;
            let u = x / half_taps_f;
            if u.abs() >= 1.0 {
                continue;
            }
            // Hann window * sinc(cutoff * x)
            let window = 0.5 * (1.0 + (PI * u).cos());
            let sinc_arg = PI * cutoff * x;
            let sinc = if sinc_arg.abs() < 1e-12 {
                1.0
            } else {
                sinc_arg.sin() / sinc_arg
            };
            let w = window * sinc;
            acc += (input[k as usize] as f64) * w;
            weight_sum += w;
        }

        let sample = if weight_sum.abs() > 1e-12 {
            (acc / weight_sum) as f32
        } else {
            0.0
        };
        output.push(sample.clamp(-1.0, 1.0));
    }

    output
}

fn decode_with_symphonia(path: &Path) -> Result<(Vec<f32>, u32)> {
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
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != symphonia::core::codecs::CODEC_TYPE_NULL)
        .ok_or_else(|| anyhow!("No supported audio track found"))?;

    let track_id = track.id;
    let codec_params = track.codec_params.clone();
    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .context("Unsupported audio codec")?;

    let mut mono = Vec::new();
    let mut sample_rate = codec_params.sample_rate.unwrap_or(0);
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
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
            Err(err) => {
                if !mono.is_empty() {
                    break;
                }
                return Err(err).context("Error reading audio packet");
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                if sample_rate == 0 {
                    sample_rate = spec.rate;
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
                downmix_interleaved_to_mono(buf.samples(), channels, &mut mono);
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

    if sample_rate == 0 {
        bail!("Could not determine audio sample rate");
    }

    Ok((mono, sample_rate))
}

fn decode_with_ffmpeg(path: &Path) -> Result<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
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
        .stderr(Stdio::piped())
        .output()
        .context("ffmpeg executable not found on PATH")?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!("ffmpeg exited with {}: {}", output.status, stderr.trim());
    }

    let mut samples = Vec::with_capacity(output.stdout.len() / 4);
    for chunk in output.stdout.chunks_exact(4) {
        samples.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(samples)
}

#[cfg(windows)]
fn decode_with_media_foundation(path: &Path) -> Result<(Vec<f32>, u32)> {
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

        let mut mono = Vec::new();
        let mut interleaved = Vec::new();

        loop {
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
                sample_rate = current_type.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND)?;
                channels = current_type.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS)? as usize;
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
                    interleaved.clear();
                    interleaved.reserve(bytes.len() / 4);
                    for chunk in bytes.chunks_exact(4) {
                        interleaved.push(f32::from_le_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3],
                        ]));
                    }
                    downmix_interleaved_to_mono(&interleaved, channels.max(1), &mut mono);
                }

                let _ = buffer.Unlock();
            }

            if (flags & (MF_SOURCE_READERF_ENDOFSTREAM.0 as u32)) != 0 {
                break;
            }
        }

        Ok((mono, sample_rate))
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

        // Verify the resampled 440 Hz sine wave closely matches an ideal 16 kHz 440 Hz sine wave
        // away from the boundary taps.
        let mut max_err = 0.0_f32;
        for i in 100..(out.len() - 100) {
            let expected = (2.0 * PI * freq * (i as f64 / WHISPER_SAMPLE_RATE as f64)).sin() as f32;
            max_err = max_err.max((out[i] - expected).abs());
        }
        assert!(max_err < 0.02, "max resampling error too high: {max_err}");
    }

    #[test]
    fn decode_synthetic_wav_file() {
        let temp_path = std::env::temp_dir().join("whisper_shell_test_sine.wav");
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

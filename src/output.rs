use anyhow::{Context, Result};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};

/// Supported transcript output formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputFormat {
    /// Plain text transcript (.txt)
    Txt,
    /// SubRip subtitle file (.srt)
    Srt,
    /// WebVTT subtitle file (.vtt)
    Vtt,
}

impl OutputFormat {
    pub fn extension(&self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
        }
    }
}

impl fmt::Display for OutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.extension())
    }
}

/// A single timestamped Whisper transcript segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptSegment {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

/// Computes the output path right next to the input audio/video file,
/// preserving non-UTF-8 OS filenames cleanly.
pub fn output_path_for(input_path: &Path, format: OutputFormat) -> PathBuf {
    let parent = input_path.parent().unwrap_or_else(|| Path::new("."));
    let mut name = match input_path.file_stem() {
        Some(stem) if !stem.is_empty() => stem.to_os_string(),
        _ => OsString::from("transcript"),
    };
    name.push(".");
    name.push(format.extension());
    parent.join(name)
}

/// Formats segments into a clean plain-text transcript.
pub fn format_txt(segments: &[TranscriptSegment]) -> String {
    let mut out = String::new();
    for seg in segments {
        let trimmed = seg.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push_str(trimmed);
        out.push('\n');
    }
    out
}

/// Formats segments into SubRip (.srt) subtitle syntax.
pub fn format_srt(segments: &[TranscriptSegment]) -> String {
    let mut out = String::new();
    let mut index = 1usize;
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        let start = seg.start_ms.max(0);
        let end = seg.end_ms.max(start);
        let _ = writeln!(out, "{index}");
        write_timestamp(&mut out, start, ',');
        out.push_str(" --> ");
        write_timestamp(&mut out, end, ',');
        out.push('\n');
        out.push_str(text);
        out.push_str("\n\n");
        index += 1;
    }
    out
}

/// Formats segments into WebVTT (.vtt) subtitle syntax.
pub fn format_vtt(segments: &[TranscriptSegment]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        let start = seg.start_ms.max(0);
        let end = seg.end_ms.max(start);
        write_timestamp(&mut out, start, '.');
        out.push_str(" --> ");
        write_timestamp(&mut out, end, '.');
        out.push('\n');
        // WebVTT cues cannot contain blank lines or raw "-->" sequences.
        let mut wrote_line = false;
        for line in text.lines() {
            let trimmed_line = line.trim();
            if trimmed_line.is_empty() {
                continue;
            }
            if wrote_line {
                out.push('\n');
            }
            if trimmed_line.contains("-->") {
                out.push_str(&trimmed_line.replace("-->", "->"));
            } else {
                out.push_str(trimmed_line);
            }
            wrote_line = true;
        }
        out.push_str("\n\n");
    }
    out
}

/// Formats milliseconds as `HH:MM:SS<sep>mmm`.
pub fn format_timestamp(ms: i64, decimal_sep: char) -> String {
    let mut out = String::with_capacity(12);
    write_timestamp(&mut out, ms, decimal_sep);
    out
}

fn write_timestamp(out: &mut String, ms: i64, decimal_sep: char) {
    let clamped = ms.max(0);
    let hours = clamped / 3_600_000;
    let minutes = (clamped % 3_600_000) / 60_000;
    let seconds = (clamped % 60_000) / 1_000;
    let millis = clamped % 1_000;
    let _ = write!(
        out,
        "{hours:02}:{minutes:02}:{seconds:02}{decimal_sep}{millis:03}"
    );
}

/// Writes all requested transcript formats next to `input_path` and returns their paths.
pub fn write_outputs(
    input_path: &Path,
    segments: &[TranscriptSegment],
    formats: &[OutputFormat],
) -> Result<Vec<PathBuf>> {
    let mut written = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for &format in formats {
        if !seen.insert(format) {
            continue;
        }
        let path = output_path_for(input_path, format);
        let content = match format {
            OutputFormat::Txt => format_txt(segments),
            OutputFormat::Srt => format_srt(segments),
            OutputFormat::Vtt => format_vtt(segments),
        };
        fs::write(&path, content.as_bytes())
            .with_context(|| format!("Failed to write transcript to {}", path.display()))?;
        written.push(path);
    }

    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_timestamps_accurately() {
        assert_eq!(format_timestamp(0, ','), "00:00:00,000");
        assert_eq!(format_timestamp(3_723_456, ','), "01:02:03,456");
        assert_eq!(format_timestamp(3_723_456, '.'), "01:02:03.456");
        assert_eq!(format_timestamp(-50, ','), "00:00:00,000");
    }

    #[test]
    fn formats_txt_srt_and_vtt() {
        let segments = vec![
            TranscriptSegment {
                start_ms: 0,
                end_ms: 2_500,
                text: " Hello world. ".to_string(),
            },
            TranscriptSegment {
                start_ms: 2_500,
                end_ms: 5_120,
                text: "   ".to_string(),
            },
            TranscriptSegment {
                start_ms: 5_120,
                end_ms: 8_900,
                text: "Second line.".to_string(),
            },
        ];

        assert_eq!(format_txt(&segments), "Hello world.\nSecond line.\n");
        assert_eq!(
            format_srt(&segments),
            "1\n00:00:00,000 --> 00:00:02,500\nHello world.\n\n2\n00:00:05,120 --> 00:00:08,900\nSecond line.\n\n"
        );
        assert_eq!(
            format_vtt(&segments),
            "WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nHello world.\n\n00:00:05.120 --> 00:00:08.900\nSecond line.\n\n"
        );
    }

    #[test]
    fn computes_sibling_output_path() {
        let input = Path::new(r"C:\Videos\demo.clip.mp4");
        assert_eq!(
            output_path_for(input, OutputFormat::Txt),
            PathBuf::from(r"C:\Videos\demo.clip.txt")
        );
        assert_eq!(
            output_path_for(input, OutputFormat::Srt),
            PathBuf::from(r"C:\Videos\demo.clip.srt")
        );
    }
}

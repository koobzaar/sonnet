use anyhow::{bail, Context, Result};
use clap::ValueEnum;
use directories::BaseDirs;
use indicatif::{ProgressBar, ProgressStyle};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const HF_MODEL_BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";

/// Supported OpenAI Whisper precision tiers (GGML format).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WhisperModel {
    /// Fastest, lowest memory (~75 MB)
    Tiny,
    /// Fast everyday precision (~142 MB)
    Base,
    /// Balanced speed and accuracy (~466 MB)
    Small,
    /// High precision (~1.5 GB)
    Medium,
    /// Near-maximum precision with much faster inference (~1.6 GB)
    #[value(name = "large-v3-turbo")]
    LargeV3Turbo,
    /// Maximum OpenAI Whisper precision (~3.1 GB)
    #[value(name = "large-v3")]
    LargeV3,
}

impl WhisperModel {
    pub const ALL: &'static [WhisperModel] = &[
        WhisperModel::Tiny,
        WhisperModel::Base,
        WhisperModel::Small,
        WhisperModel::Medium,
        WhisperModel::LargeV3Turbo,
        WhisperModel::LargeV3,
    ];

    /// Canonical CLI identifier for the model.
    pub fn id(&self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Base => "base",
            Self::Small => "small",
            Self::Medium => "medium",
            Self::LargeV3Turbo => "large-v3-turbo",
            Self::LargeV3 => "large-v3",
        }
    }

    /// Sort-prefixed registry subkey name to keep Windows Explorer submenu ordered.
    pub fn registry_subkey(&self) -> &'static str {
        match self {
            Self::Tiny => "01_tiny",
            Self::Base => "02_base",
            Self::Small => "03_small",
            Self::Medium => "04_medium",
            Self::LargeV3Turbo => "05_large_v3_turbo",
            Self::LargeV3 => "06_large_v3",
        }
    }

    /// Human-readable label shown inside the Windows right-click cascading menu.
    pub fn menu_label(&self) -> &'static str {
        match self {
            Self::Tiny => "Tiny (Fastest — ~75 MB)",
            Self::Base => "Base (Fast — ~142 MB)",
            Self::Small => "Small (Balanced — ~466 MB)",
            Self::Medium => "Medium (High Precision — ~1.5 GB)",
            Self::LargeV3Turbo => "Large v3 Turbo (Best Speed/Quality — ~1.6 GB)",
            Self::LargeV3 => "Large v3 (Maximum Precision — ~3.1 GB)",
        }
    }

    /// Short description for CLI tables and setup menu.
    pub fn description(&self) -> &'static str {
        match self {
            Self::Tiny => "Fastest draft transcription",
            Self::Base => "Fast everyday transcription",
            Self::Small => "Balanced speed and accuracy",
            Self::Medium => "High accuracy across languages",
            Self::LargeV3Turbo => "Near-top precision, much faster than Large v3",
            Self::LargeV3 => "Maximum OpenAI Whisper accuracy",
        }
    }

    /// Approximate download size shown in UI.
    pub fn size_hint(&self) -> &'static str {
        match self {
            Self::Tiny => "~75 MB",
            Self::Base => "~142 MB",
            Self::Small => "~466 MB",
            Self::Medium => "~1.5 GB",
            Self::LargeV3Turbo => "~1.6 GB",
            Self::LargeV3 => "~3.1 GB",
        }
    }

    /// GGML file name on Hugging Face.
    pub fn filename(&self) -> &'static str {
        match self {
            Self::Tiny => "ggml-tiny.bin",
            Self::Base => "ggml-base.bin",
            Self::Small => "ggml-small.bin",
            Self::Medium => "ggml-medium.bin",
            Self::LargeV3Turbo => "ggml-large-v3-turbo.bin",
            Self::LargeV3 => "ggml-large-v3.bin",
        }
    }

    /// Full Hugging Face download URL.
    pub fn download_url(&self) -> String {
        format!("{HF_MODEL_BASE_URL}/{}", self.filename())
    }

    /// Expected path on disk in the local cache directory.
    pub fn local_path(&self) -> Result<PathBuf> {
        Ok(models_dir()?.join(self.filename()))
    }

    /// Returns whether this model file is already downloaded locally.
    pub fn is_downloaded(&self) -> Result<bool> {
        let path = self.local_path()?;
        Ok(path.is_file() && fs::metadata(&path).map(|m| m.len() > 0).unwrap_or(false))
    }

    /// Returns file size in bytes if downloaded.
    pub fn local_size_bytes(&self) -> Result<Option<u64>> {
        let path = self.local_path()?;
        if path.is_file() {
            Ok(Some(fs::metadata(&path)?.len()))
        } else {
            Ok(None)
        }
    }
}

impl fmt::Display for WhisperModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// Returns the base data directory (`%LOCALAPPDATA%\whisper-shell` on Windows),
/// optionally overridden by `WHISPER_SHELL_DATA_DIR`.
pub fn data_dir() -> Result<PathBuf> {
    if let Ok(custom) = std::env::var("WHISPER_SHELL_DATA_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let base_dirs =
        BaseDirs::new().context("Could not determine local application data directory")?;
    Ok(base_dirs.data_local_dir().join("whisper-shell"))
}

/// Returns the models cache directory (`%LOCALAPPDATA%\whisper-shell\models`).
pub fn models_dir() -> Result<PathBuf> {
    Ok(data_dir()?.join("models"))
}

/// Ensures the requested Whisper model is downloaded locally, downloading it with
/// a progress bar on first use.
pub fn ensure_model_downloaded(model: WhisperModel) -> Result<PathBuf> {
    let dest_path = model.local_path()?;
    if dest_path.is_file() && fs::metadata(&dest_path)?.len() > 0 {
        return Ok(dest_path);
    }

    download_model(model, &dest_path)?;
    Ok(dest_path)
}

/// Downloads the specified model into `dest_path` atomically using a `.part` temp file.
pub fn download_model(model: WhisperModel, dest_path: &Path) -> Result<()> {
    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create models directory {}", parent.display()))?;
    }

    let url = model.download_url();
    println!(
        "Downloading OpenAI Whisper '{}' model ({})...",
        model.id(),
        model.size_hint()
    );
    println!("  Source: {url}");

    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .user_agent(concat!("whisper-shell/", env!("CARGO_PKG_VERSION")))
        .build()
        .context("Failed to create HTTP client")?;

    let mut response = client
        .get(&url)
        .send()
        .with_context(|| format!("Failed to connect to {url}"))?;

    if !response.status().is_success() {
        bail!(
            "Failed to download model '{}': HTTP {}",
            model.id(),
            response.status()
        );
    }

    let total_size = response.content_length();
    let pb = match total_size {
        Some(len) => {
            let pb = ProgressBar::new(len);
            pb.set_style(
                ProgressStyle::with_template(
                    "  [{elapsed_precise}] [{bar:36.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
                )
                .unwrap()
                .progress_chars("=> "),
            );
            pb
        }
        None => {
            let pb = ProgressBar::new_spinner();
            pb.set_style(
                ProgressStyle::with_template("  [{elapsed_precise}] {spinner} {bytes} downloaded")
                    .unwrap(),
            );
            pb
        }
    };

    let part_path = dest_path.with_extension("bin.part");
    let download_result = (|| -> Result<u64> {
        let mut out = File::create(&part_path)
            .with_context(|| format!("Failed to create temp file {}", part_path.display()))?;
        let mut buffer = [0u8; 64 * 1024];
        let mut downloaded: u64 = 0;

        loop {
            let read = response
                .read(&mut buffer)
                .context("Network error while downloading model")?;
            if read == 0 {
                break;
            }
            out.write_all(&buffer[..read])
                .context("Failed writing model data to disk")?;
            downloaded += read as u64;
            pb.set_position(downloaded);
        }

        out.flush().context("Failed flushing model file")?;
        Ok(downloaded)
    })();

    let downloaded = match download_result {
        Ok(bytes) => {
            pb.finish_and_clear();
            bytes
        }
        Err(err) => {
            pb.abandon();
            let _ = fs::remove_file(&part_path);
            return Err(err);
        }
    };

    if let Some(expected) = total_size {
        if downloaded != expected {
            let _ = fs::remove_file(&part_path);
            bail!(
                "Incomplete download for '{}': received {} of {} bytes",
                model.id(),
                downloaded,
                expected
            );
        }
    }

    if downloaded == 0 {
        let _ = fs::remove_file(&part_path);
        bail!("Downloaded model file for '{}' was empty", model.id());
    }

    if dest_path.exists() {
        let _ = fs::remove_file(dest_path);
    }
    fs::rename(&part_path, dest_path).with_context(|| {
        format!(
            "Failed moving downloaded model from {} to {}",
            part_path.display(),
            dest_path.display()
        )
    })?;

    println!(
        "  Saved model to {} ({})",
        dest_path.display(),
        format_bytes(downloaded)
    );
    Ok(())
}

/// Removes a cached model file from disk. Returns `true` if a file was removed.
pub fn remove_model(model: WhisperModel) -> Result<bool> {
    let path = model.local_path()?;
    if path.exists() {
        fs::remove_file(&path)
            .with_context(|| format!("Failed to remove model {}", path.display()))?;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Formats a byte count in human-readable units (B, KB, MB, GB).
pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn all_models_have_unique_ids_filenames_and_registry_keys() {
        let mut ids = HashSet::new();
        let mut files = HashSet::new();
        let mut reg_keys = HashSet::new();

        for model in WhisperModel::ALL {
            assert!(ids.insert(model.id()), "duplicate id {}", model.id());
            assert!(
                files.insert(model.filename()),
                "duplicate filename {}",
                model.filename()
            );
            assert!(
                reg_keys.insert(model.registry_subkey()),
                "duplicate registry subkey {}",
                model.registry_subkey()
            );
            assert!(model.filename().starts_with("ggml-"));
            assert!(model.filename().ends_with(".bin"));
            assert!(model.download_url().starts_with("https://huggingface.co/"));
        }

        assert_eq!(WhisperModel::ALL.len(), 6);
    }

    #[test]
    fn format_bytes_human_readable() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2.0 KB");
        assert_eq!(format_bytes(75 * 1024 * 1024), "75.0 MB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GB");
    }
}

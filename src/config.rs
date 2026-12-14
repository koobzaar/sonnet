use crate::models::data_dir;
use crate::output::OutputFormat;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

/// Persistent user configuration stored at `%LOCALAPPDATA%\whisper-shell\config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppConfig {
    /// Transcript formats generated when transcribing from the context menu.
    #[serde(default = "default_formats")]
    pub formats: Vec<OutputFormat>,
    /// Default language code (`"auto"` for automatic language detection, or e.g. `"en"`, `"pt"`).
    #[serde(default = "default_language")]
    pub language: String,
    /// Whether to translate non-English speech into English by default.
    #[serde(default)]
    pub translate: bool,
    /// Optional fixed CPU thread count (`None` = automatic).
    #[serde(default)]
    pub threads: Option<usize>,
}

fn default_formats() -> Vec<OutputFormat> {
    vec![OutputFormat::Txt]
}

fn default_language() -> String {
    "auto".to_string()
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            formats: default_formats(),
            language: default_language(),
            translate: false,
            threads: None,
        }
    }
}

impl AppConfig {
    pub fn config_path() -> Result<PathBuf> {
        Ok(data_dir()?.join("config.toml"))
    }

    pub fn load() -> Result<Self> {
        let path = Self::config_path()?;
        if !path.is_file() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed reading config at {}", path.display()))?;
        let mut cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("Invalid TOML in config at {}", path.display()))?;
        if cfg.formats.is_empty() {
            cfg.formats = default_formats();
        }
        if cfg.language.trim().is_empty() {
            cfg.language = default_language();
        }
        Ok(cfg)
    }

    pub fn save(&self) -> Result<PathBuf> {
        let path = Self::config_path()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed creating config directory {}", parent.display())
            })?;
        }
        let serialized = toml::to_string_pretty(self).context("Failed serializing config")?;
        fs::write(&path, serialized)
            .with_context(|| format!("Failed writing config to {}", path.display()))?;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_config_toml() {
        let cfg = AppConfig {
            formats: vec![OutputFormat::Txt, OutputFormat::Srt],
            language: "pt".to_string(),
            translate: false,
            threads: Some(6),
        };
        let toml_str = toml::to_string_pretty(&cfg).unwrap();
        let parsed: AppConfig = toml::from_str(&toml_str).unwrap();
        assert_eq!(parsed, cfg);
    }
}

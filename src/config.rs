use crate::language::{detect_system_language, is_supported_language, normalize_language_code};
use crate::models::data_dir;
use crate::output::OutputFormat;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_CONFIG_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Maximum number of recent language choices retained to compute the adaptive default.
const MAX_RECENT_LANGUAGES: usize = 12;

/// Persistent user configuration stored at `%LOCALAPPDATA%\sonnet\config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppConfig {
    /// Transcript formats generated when transcribing from the context menu.
    #[serde(default = "default_formats")]
    pub formats: Vec<OutputFormat>,
    /// Default language code (`"auto"` for automatic language detection, or e.g. `"pt"`, `"en"`).
    #[serde(default = "default_language")]
    pub language: String,
    /// Whether to ask/confirm the language in the transcription window before starting.
    #[serde(default = "default_ask_language")]
    pub ask_language: bool,
    /// Chronological list of recent language choices (oldest -> newest, capped at 12).
    #[serde(default)]
    pub recent_languages: Vec<String>,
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

fn default_ask_language() -> bool {
    true
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            formats: default_formats(),
            language: default_language(),
            ask_language: default_ask_language(),
            recent_languages: Vec::new(),
            translate: false,
            threads: None,
        }
    }
}

impl AppConfig {
    pub fn config_path() -> Result<PathBuf> {
        Ok(data_dir()?.join("config.toml"))
    }

    /// Returns whether a saved `config.toml` already exists on disk.
    pub fn exists() -> Result<bool> {
        Ok(Self::config_path()?.is_file())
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
        let norm_lang = normalize_language_code(&cfg.language);
        cfg.language = if is_supported_language(&norm_lang) {
            norm_lang
        } else {
            default_language()
        };
        cfg.recent_languages = cfg
            .recent_languages
            .into_iter()
            .map(|l| normalize_language_code(&l))
            .filter(|l| !l.is_empty() && is_supported_language(l))
            .collect();
        if cfg.recent_languages.len() > MAX_RECENT_LANGUAGES {
            let excess = cfg.recent_languages.len() - MAX_RECENT_LANGUAGES;
            cfg.recent_languages.drain(0..excess);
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
        // Atomic temp-file write + rename prevents partial/truncated TOML under concurrent launches.
        let seq = TEMP_CONFIG_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!("config.toml.{}.{}.tmp", std::process::id(), seq);
        let tmp_path = path.with_file_name(tmp_name);
        fs::write(&tmp_path, serialized)
            .with_context(|| format!("Failed writing temp config to {}", tmp_path.display()))?;
        if let Err(err) = fs::rename(&tmp_path, &path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err)
                .with_context(|| format!("Failed committing config to {}", path.display()));
        }
        Ok(path)
    }

    /// Returns the best pre-selected language for the interactive GUI:
    /// 1. If the user has recent usage history, picks the most frequent recent language
    ///    (breaking ties in favor of the most recently used one).
    /// 2. Else if an explicit non-auto language is configured, uses it.
    /// 3. Else on cold start (no explicit config), suggests the OS locale language if supported,
    ///    falling back to `"auto"`.
    pub fn suggested_language(&self, config_existed: bool) -> String {
        if let Some(learned) = dominant_recent_language(&self.recent_languages) {
            return learned;
        }
        let configured = normalize_language_code(&self.language);
        if configured != "auto" {
            return configured;
        }
        if !config_existed {
            if let Some(sys) = detect_system_language() {
                return sys;
            }
        }
        "auto".to_string()
    }

    /// Records a language chosen by the user for a transcription run and updates the
    /// default `language` based on recent usage frequency (with recency tie-break).
    pub fn record_language_usage(&mut self, language: &str) {
        let norm = normalize_language_code(language);
        self.recent_languages.push(norm);
        if self.recent_languages.len() > MAX_RECENT_LANGUAGES {
            let excess = self.recent_languages.len() - MAX_RECENT_LANGUAGES;
            self.recent_languages.drain(0..excess);
        }
        if let Some(default_lang) = dominant_recent_language(&self.recent_languages) {
            self.language = default_lang;
        }
    }

    /// Returns up to `max_items` quick-pick language codes ordered by recent frequency/recency,
    /// seeded with the OS language, English, and `"auto"`.
    pub fn quick_pick_languages(&self, config_existed: bool, max_items: usize) -> Vec<String> {
        let mut picks: Vec<String> = Vec::new();
        let mut push_unique = |code: String| {
            if !code.is_empty() && !picks.contains(&code) {
                picks.push(code);
            }
        };

        // 1. Pre-selected smart default first
        push_unique(self.suggested_language(config_existed));

        // 2. Other languages ranked by recent usage (frequency desc, recency desc)
        for lang in ranked_recent_languages(&self.recent_languages) {
            push_unique(lang);
        }

        // 3. Configured language (if set explicitly)
        push_unique(normalize_language_code(&self.language));

        // 4. OS detected language (great first-run UX)
        if let Some(sys) = detect_system_language() {
            push_unique(sys);
        }

        // 5. English & Auto-detect as universal fallbacks
        push_unique("en".to_string());
        push_unique("auto".to_string());

        if picks.len() > max_items {
            picks.truncate(max_items);
            if max_items >= 2 && !picks.iter().any(|l| l == "auto") {
                picks[max_items - 1] = "auto".to_string();
            }
        }

        picks
    }
}

/// Computes the most frequently used language in `recent`, breaking ties by most recent index.
pub fn dominant_recent_language(recent: &[String]) -> Option<String> {
    ranked_recent_languages(recent).into_iter().next()
}

/// Ranks unique languages in `recent` by `(count desc, last_used_index desc)`.
pub fn ranked_recent_languages(recent: &[String]) -> Vec<String> {
    let mut stats: HashMap<String, (usize, usize)> = HashMap::new();
    for (idx, lang) in recent.iter().enumerate() {
        let norm = normalize_language_code(lang);
        let entry = stats.entry(norm).or_insert((0, idx));
        entry.0 += 1;
        entry.1 = idx;
    }

    let mut items: Vec<(String, usize, usize)> = stats
        .into_iter()
        .map(|(lang, (count, last_idx))| (lang, count, last_idx))
        .collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
    items.into_iter().map(|(lang, _, _)| lang).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_config_toml() {
        let cfg = AppConfig {
            formats: vec![OutputFormat::Txt, OutputFormat::Srt],
            language: "pt".to_string(),
            ask_language: true,
            recent_languages: vec!["pt".to_string(), "en".to_string(), "pt".to_string()],
            translate: false,
            threads: Some(6),
        };
        let toml_str = toml::to_string_pretty(&cfg).unwrap();
        let parsed: AppConfig = toml::from_str(&toml_str).unwrap();
        assert_eq!(parsed, cfg);
    }

    #[test]
    fn loads_legacy_config_without_new_fields() {
        let legacy = r#"
formats = ["txt"]
language = "auto"
translate = false
"#;
        let parsed: AppConfig = toml::from_str(legacy).unwrap();
        assert!(parsed.ask_language);
        assert!(parsed.recent_languages.is_empty());
        assert_eq!(parsed.language, "auto");
    }

    #[test]
    fn recent_usage_updates_default_by_frequency_with_recency_tiebreak() {
        let mut cfg = AppConfig::default();

        cfg.record_language_usage("pt");
        assert_eq!(cfg.language, "pt");

        cfg.record_language_usage("pt");
        assert_eq!(cfg.language, "pt");

        // A single English video does not flip the Portuguese default
        cfg.record_language_usage("en");
        assert_eq!(cfg.language, "pt");

        // Tie (2 pt vs 2 en) breaks in favor of most recently used ("en")
        cfg.record_language_usage("en");
        assert_eq!(cfg.language, "en");

        // Returning to Portuguese tips it back
        cfg.record_language_usage("pt");
        assert_eq!(cfg.language, "pt");
    }

    #[test]
    fn recent_history_is_capped_to_window() {
        let mut cfg = AppConfig::default();
        for _ in 0..20 {
            cfg.record_language_usage("en");
        }
        assert_eq!(cfg.recent_languages.len(), MAX_RECENT_LANGUAGES);
        assert_eq!(cfg.language, "en");
    }

    #[test]
    fn quick_picks_always_include_default_and_auto() {
        let mut cfg = AppConfig::default();
        cfg.record_language_usage("pt");
        cfg.record_language_usage("es");
        cfg.record_language_usage("fr");
        cfg.record_language_usage("de");

        let picks = cfg.quick_pick_languages(true, 4);
        assert_eq!(picks.len(), 4);
        assert!(picks.contains(&"auto".to_string()));
        assert_eq!(picks[0], "de");
    }
}

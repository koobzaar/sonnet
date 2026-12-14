use std::sync::OnceLock;
use whisper_rs::{get_lang_id, get_lang_max_id, get_lang_str, get_lang_str_full};

/// A Whisper-supported language option for UI selectors and CLI validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageOption {
    /// Canonical code (`"auto"` or ISO-639-1 code supported by Whisper, e.g. `"pt"`, `"en"`).
    pub code: String,
    /// Human-readable display label (e.g. `"Portuguese"`, `"Auto-detect"`).
    pub name: String,
}

impl LanguageOption {
    /// Formatted label including the language code for non-auto languages (e.g. `"Portuguese (pt)"`).
    pub fn label_with_code(&self) -> String {
        if self.code == "auto" {
            self.name.clone()
        } else {
            format!("{} ({})", self.name, self.code)
        }
    }
}

/// Returns the full sorted list of languages supported by Whisper, starting with `"auto"`.
pub fn all_languages() -> &'static [LanguageOption] {
    static CACHE: OnceLock<Vec<LanguageOption>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut langs = Vec::new();
        let max_id = get_lang_max_id();
        for id in 0..=max_id {
            if let Some(code) = get_lang_str(id) {
                let raw_name = get_lang_str_full(id).unwrap_or(code);
                langs.push(LanguageOption {
                    code: code.to_string(),
                    name: title_case_language(raw_name),
                });
            }
        }
        langs.sort_by(|a, b| a.name.cmp(&b.name));

        let mut all = Vec::with_capacity(langs.len() + 1);
        all.push(LanguageOption {
            code: "auto".to_string(),
            name: "Auto-detect".to_string(),
        });
        all.extend(langs);
        all
    })
}

/// Normalizes a raw language or locale string (e.g. `"pt-BR"`, `"Portuguese"`, `" auto "`) into a
/// canonical Whisper language code (`"auto"` or a valid ISO-639-1 code like `"pt"`).
///
/// If an explicit non-empty code is not recognized by Whisper (or contains NUL), returns it
/// trimmed/lowercased (with NULs stripped) so callers can validate via [`is_supported_language`].
pub fn normalize_language_code(input: &str) -> String {
    let trimmed = input.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return "auto".to_string();
    }

    let cleaned: String = trimmed
        .chars()
        .filter(|&c| c != '\0')
        .collect::<String>()
        .to_ascii_lowercase();
    if cleaned.is_empty() || cleaned == "auto" {
        return "auto".to_string();
    }

    // Strip locale region/script suffix first (e.g. "pt-BR", "en_US.UTF-8", "zh-Hans-CN")
    // because Whisper language codes are pure lowercase letters and probing raw locales
    // causes whisper.cpp to log noisy "unknown language" warnings to stderr.
    let base = cleaned
        .split(['-', '_', '.', '@'])
        .next()
        .unwrap_or(&cleaned)
        .trim();
    if !base.is_empty() {
        if let Some(id) = get_lang_id(base) {
            return get_lang_str(id).unwrap_or(base).to_string();
        }
    }
    if base != cleaned {
        if let Some(id) = get_lang_id(&cleaned) {
            return get_lang_str(id).unwrap_or(&cleaned).to_string();
        }
    }

    cleaned
}

/// Returns `true` if `code` is `"auto"` or a language supported by `whisper.cpp`.
pub fn is_supported_language(code: &str) -> bool {
    if code.contains('\0') {
        return false;
    }
    let norm = normalize_language_code(code);
    norm == "auto" || get_lang_id(&norm).is_some()
}

/// Returns the human-readable name for a language code (e.g. `"pt"` -> `"Portuguese"`, `"auto"` -> `"Auto-detect"`).
pub fn language_display_name(code: &str) -> String {
    let norm = normalize_language_code(code);
    if norm == "auto" {
        return "Auto-detect".to_string();
    }
    if let Some(id) = get_lang_id(&norm) {
        if let Some(full) = get_lang_str_full(id) {
            return title_case_language(full);
        }
    }
    norm
}

/// Returns a display label with code when not `"auto"` (e.g. `"Portuguese (pt)"` or `"Auto-detect"`).
pub fn language_label_with_code(code: &str) -> String {
    let norm = normalize_language_code(code);
    if norm == "auto" {
        "Auto-detect".to_string()
    } else {
        format!("{} ({})", language_display_name(&norm), norm)
    }
}

/// Detects the user's preferred spoken language from the operating system locale.
///
/// On Windows, prioritizes the user's regional format locale (`GetUserDefaultLocaleName`, e.g.
/// `pt-BR` even when Windows UI is set to English) and falls back to the Windows UI language
/// (`GetUserDefaultUILanguage`).
pub fn detect_system_language() -> Option<String> {
    #[cfg(windows)]
    {
        if let Some(code) = detect_windows_locale_name().and_then(|l| locale_to_whisper_lang(&l)) {
            return Some(code);
        }
        if let Some(code) = detect_windows_ui_language().and_then(|l| locale_to_whisper_lang(&l)) {
            return Some(code);
        }
        None
    }

    #[cfg(not(windows))]
    {
        for var in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = std::env::var(var) {
                if let Some(code) = locale_to_whisper_lang(&val) {
                    return Some(code);
                }
            }
        }
        None
    }
}

/// Converts a raw OS locale string (e.g. `"pt-BR"`, `"en_US.UTF-8"`) into a validated
/// Whisper ISO-639-1 language code.
pub fn locale_to_whisper_lang(locale: &str) -> Option<String> {
    let trimmed = locale.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("c")
        || trimmed.eq_ignore_ascii_case("posix")
    {
        return None;
    }

    let lower = trimmed.to_ascii_lowercase();
    let base = lower.split(['-', '_', '.', '@']).next()?.trim();
    if base.is_empty() || base == "c" || base == "posix" {
        return None;
    }

    if get_lang_id(base).is_some() {
        Some(base.to_string())
    } else {
        None
    }
}

#[cfg(windows)]
fn detect_windows_locale_name() -> Option<String> {
    use windows::Win32::Globalization::GetUserDefaultLocaleName;

    let mut buf = [0u16; 85]; // LOCALE_NAME_MAX_LENGTH
    let len = unsafe { GetUserDefaultLocaleName(&mut buf) };
    if len <= 1 {
        return None;
    }
    let slice = &buf[..(len as usize - 1)];
    Some(String::from_utf16_lossy(slice))
}

#[cfg(windows)]
fn detect_windows_ui_language() -> Option<String> {
    use windows::Win32::Globalization::{GetUserDefaultUILanguage, LCIDToLocaleName};

    let lang_id = unsafe { GetUserDefaultUILanguage() };
    if lang_id == 0 {
        return None;
    }
    let mut buf = [0u16; 85];
    let len = unsafe { LCIDToLocaleName(lang_id as u32, Some(&mut buf), 0) };
    if len <= 1 {
        return None;
    }
    let slice = &buf[..(len as usize - 1)];
    Some(String::from_utf16_lossy(slice))
}

fn title_case_language(raw: &str) -> String {
    let mut chars = raw.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_locales_and_auto() {
        assert_eq!(normalize_language_code(""), "auto");
        assert_eq!(normalize_language_code("  AUTO "), "auto");
        assert_eq!(normalize_language_code("pt-BR"), "pt");
        assert_eq!(normalize_language_code("Portuguese"), "pt");
        assert_eq!(normalize_language_code("en_US.UTF-8"), "en");
        assert_eq!(normalize_language_code("ES"), "es");
        assert!(is_supported_language("pt"));
        assert!(is_supported_language("Portuguese"));
        assert!(is_supported_language("auto"));
        assert!(!is_supported_language("ptbr"));
        assert!(!is_supported_language("en\0"));
    }

    #[test]
    fn maps_locale_strings_to_supported_whisper_languages() {
        assert_eq!(locale_to_whisper_lang("pt-BR").as_deref(), Some("pt"));
        assert_eq!(locale_to_whisper_lang("en-US").as_deref(), Some("en"));
        assert_eq!(locale_to_whisper_lang("C.UTF-8"), None);
        assert_eq!(locale_to_whisper_lang(""), None);
    }

    #[test]
    fn enumerates_whisper_languages_with_auto_first() {
        let langs = all_languages();
        assert!(langs.len() > 50, "expected full Whisper language catalog");
        assert_eq!(langs[0].code, "auto");
        assert!(langs.iter().any(|l| l.code == "pt" && l.name == "Portuguese"));
        assert!(langs.iter().any(|l| l.code == "en" && l.name == "English"));
    }

    #[test]
    fn formats_display_names_cleanly() {
        assert_eq!(language_display_name("pt"), "Portuguese");
        assert_eq!(language_display_name("auto"), "Auto-detect");
        assert_eq!(language_label_with_code("pt"), "Portuguese (pt)");
        assert_eq!(language_label_with_code("auto"), "Auto-detect");
    }
}

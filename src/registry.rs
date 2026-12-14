use crate::models::{data_dir, WhisperModel};
use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};

/// Registry key name used under `HKCU\Software\Classes\SystemFileAssociations\<ext>\shell\`.
pub const MENU_KEY_NAME: &str = "Sonnet";
/// Legacy registry key name from earlier versions, cleaned up automatically on install/uninstall.
const LEGACY_MENU_KEY_NAME: &str = "WhisperShell";
/// Label displayed in Windows Explorer's right-click context menu.
pub const MENU_LABEL: &str = "Transcribe with Sonnet";

/// Audio extensions registered for the right-click context menu.
pub const AUDIO_EXTENSIONS: &[&str] = &[
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma", ".aiff", ".amr",
];

/// Video extensions registered for the right-click context menu.
pub const VIDEO_EXTENSIONS: &[&str] = &[
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".wmv", ".m4v", ".flv", ".ts", ".mpeg", ".mpg",
    ".3gp",
];

/// Returns all supported media extensions (audio + video).
pub fn all_supported_extensions() -> Vec<&'static str> {
    let mut exts = Vec::with_capacity(AUDIO_EXTENSIONS.len() + VIDEO_EXTENSIONS.len());
    exts.extend_from_slice(AUDIO_EXTENSIONS);
    exts.extend_from_slice(VIDEO_EXTENSIONS);
    exts
}

/// Builds the command line invoked by Windows Explorer when the user clicks a precision tier.
pub fn build_command_line(exe_path: &Path, model: WhisperModel) -> String {
    format!(
        "\"{}\" transcribe \"%1\" --model {} --gui",
        exe_path.display(),
        model.id()
    )
}

/// Current installation status of the Windows context menu.
#[derive(Debug, Clone)]
pub struct InstallStatus {
    pub registered_extensions: usize,
    pub total_extensions: usize,
    pub installed_version: Option<String>,
    pub registered_command: Option<String>,
    pub installed_exe_path: PathBuf,
    pub installed_exe_exists: bool,
}

/// Default stable installation path for `sonnet.exe` (`%LOCALAPPDATA%\sonnet\sonnet.exe`).
pub fn installed_binary_path() -> Result<PathBuf> {
    Ok(data_dir()?.join("sonnet.exe"))
}

/// Installs the cascading "Transcribe with Sonnet" right-click context menu for the current user
/// (no Administrator privileges required).
///
/// Unless `in_place` is true, copies the current executable to
/// `%LOCALAPPDATA%\sonnet\sonnet.exe` so moving or deleting the original download
/// does not break the right-click menu.
#[cfg(windows)]
pub fn install_context_menu(in_place: bool) -> Result<PathBuf> {
    use winreg::enums::HKEY_CURRENT_USER;
    use winreg::RegKey;

    let current_exe =
        std::env::current_exe().context("Could not determine path to current executable")?;

    let target_exe = if in_place {
        current_exe
    } else {
        let dest = installed_binary_path()?;
        copy_self_if_needed(&current_exe, &dest)?;
        dest
    };

    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let icon_value = format!("\"{}\",0", target_exe.display());
    let version = env!("CARGO_PKG_VERSION");

    for ext in all_supported_extensions() {
        let base_path = format!(
            r"Software\Classes\SystemFileAssociations\{ext}\shell\{MENU_KEY_NAME}"
        );
        // Clean previous version's subkeys/values (including legacy WhisperShell key) so upgrades never leave stale entries behind.
        let _ = hkcu.delete_subkey_all(&base_path);
        let legacy_path = format!(
            r"Software\Classes\SystemFileAssociations\{ext}\shell\{LEGACY_MENU_KEY_NAME}"
        );
        let _ = hkcu.delete_subkey_all(&legacy_path);

        let (menu_key, _) = hkcu
            .create_subkey(&base_path)
            .with_context(|| format!("Failed creating registry key HKCU\\{base_path}"))?;

        menu_key.set_value("MUIVerb", &MENU_LABEL)?;
        menu_key.set_value("SubCommands", &"")?;
        menu_key.set_value("Icon", &icon_value)?;
        menu_key.set_value("Version", &version)?;

        let (shell_key, _) = menu_key
            .create_subkey("shell")
            .context("Failed creating nested shell subkey")?;

        for &model in WhisperModel::ALL {
            let (item_key, _) = shell_key
                .create_subkey(model.registry_subkey())
                .with_context(|| format!("Failed creating subkey for model {}", model.id()))?;
            let label = model.menu_label();
            item_key.set_value("", &label)?;
            item_key.set_value("MUIVerb", &label)?;

            let (cmd_key, _) = item_key
                .create_subkey("command")
                .context("Failed creating command subkey")?;
            let cmd = build_command_line(&target_exe, model);
            cmd_key.set_value("", &cmd)?;
        }
    }

    notify_shell_associations_changed();
    Ok(target_exe)
}

#[cfg(not(windows))]
pub fn install_context_menu(_in_place: bool) -> Result<PathBuf> {
    anyhow::bail!("Windows Explorer context menu installation is only supported on Windows.");
}

/// Removes all "Transcribe with Sonnet" right-click context menu entries for the current user.
#[cfg(windows)]
pub fn uninstall_context_menu() -> Result<usize> {
    use winreg::enums::HKEY_CURRENT_USER;
    use winreg::RegKey;

    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let mut removed = 0usize;

    for ext in all_supported_extensions() {
        let base_path = format!(
            r"Software\Classes\SystemFileAssociations\{ext}\shell\{MENU_KEY_NAME}"
        );
        match hkcu.delete_subkey_all(&base_path) {
            Ok(()) => removed += 1,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("Failed removing registry key HKCU\\{base_path}"));
            }
        }
        let legacy_path = format!(
            r"Software\Classes\SystemFileAssociations\{ext}\shell\{LEGACY_MENU_KEY_NAME}"
        );
        let _ = hkcu.delete_subkey_all(&legacy_path);
    }

    notify_shell_associations_changed();
    Ok(removed)
}

#[cfg(not(windows))]
pub fn uninstall_context_menu() -> Result<usize> {
    anyhow::bail!("Windows Explorer context menu uninstallation is only supported on Windows.");
}

/// Inspects the current user's Windows registry to report installation status.
#[cfg(windows)]
pub fn query_status() -> Result<InstallStatus> {
    use winreg::enums::HKEY_CURRENT_USER;
    use winreg::RegKey;

    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let extensions = all_supported_extensions();
    let mut registered = 0usize;
    let mut sample_cmd: Option<String> = None;
    let mut installed_version: Option<String> = None;

    for ext in &extensions {
        let base_path = format!(
            r"Software\Classes\SystemFileAssociations\{ext}\shell\{MENU_KEY_NAME}"
        );
        let legacy_path = format!(
            r"Software\Classes\SystemFileAssociations\{ext}\shell\{LEGACY_MENU_KEY_NAME}"
        );
        if let Ok(key) = hkcu.open_subkey(&base_path) {
            registered += 1;
            if installed_version.is_none() {
                if let Ok(ver) = key.get_value::<String, _>("Version") {
                    installed_version = Some(ver);
                }
            }
            if sample_cmd.is_none() {
                let cmd_path = format!(r"shell\{}\command", WhisperModel::Tiny.registry_subkey());
                if let Ok(cmd_key) = key.open_subkey(&cmd_path) {
                    if let Ok(val) = cmd_key.get_value::<String, _>("") {
                        sample_cmd = Some(val);
                    }
                }
            }
        } else if let Ok(key) = hkcu.open_subkey(&legacy_path) {
            registered += 1;
            if installed_version.is_none() {
                let ver = key
                    .get_value::<String, _>("Version")
                    .unwrap_or_else(|_| "0.1.0".to_string());
                installed_version = Some(format!("{ver} (legacy)"));
            }
            if sample_cmd.is_none() {
                let cmd_path = format!(r"shell\{}\command", WhisperModel::Tiny.registry_subkey());
                if let Ok(cmd_key) = key.open_subkey(&cmd_path) {
                    if let Ok(val) = cmd_key.get_value::<String, _>("") {
                        sample_cmd = Some(val);
                    }
                }
            }
        }
    }

    let installed_exe_path = installed_binary_path()?;
    let installed_exe_exists = installed_exe_path.is_file();

    Ok(InstallStatus {
        registered_extensions: registered,
        total_extensions: extensions.len(),
        installed_version,
        registered_command: sample_cmd,
        installed_exe_path,
        installed_exe_exists,
    })
}

#[cfg(not(windows))]
pub fn query_status() -> Result<InstallStatus> {
    let installed_exe_path = installed_binary_path()?;
    Ok(InstallStatus {
        registered_extensions: 0,
        total_extensions: all_supported_extensions().len(),
        installed_version: None,
        registered_command: None,
        installed_exe_exists: installed_exe_path.is_file(),
        installed_exe_path,
    })
}

#[cfg(windows)]
fn copy_self_if_needed(src: &Path, dest: &Path) -> Result<()> {
    let same_file = match (fs::canonicalize(src), fs::canonicalize(dest)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    };
    if same_file {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed creating install directory {}", parent.display()))?;
    }

    // Atomic Windows-safe binary replacement:
    // 1. Copy new exe to `.new`
    // 2. Rename existing `.exe` to `.old` (allowed on Windows even if locked/running)
    // 3. Rename `.new` into place, then best-effort remove `.old`
    let pid = std::process::id();
    let staging = dest.with_file_name(format!("sonnet.exe.{pid}.new"));
    let backup = dest.with_file_name(format!("sonnet.exe.{pid}.old"));
    let _ = fs::remove_file(&backup);
    let _ = fs::remove_file(&staging);

    fs::copy(src, &staging).with_context(|| {
        format!(
            "Failed staging executable from {} to {}",
            src.display(),
            staging.display()
        )
    })?;

    let had_existing = dest.exists();
    if had_existing {
        if let Err(err) = fs::rename(dest, &backup) {
            let _ = fs::remove_file(&staging);
            return Err(err).with_context(|| {
                format!(
                    "Failed moving previous version {} aside during upgrade",
                    dest.display()
                )
            });
        }
    }

    if let Err(err) = fs::rename(&staging, dest) {
        if had_existing {
            let _ = fs::rename(&backup, dest);
        }
        let _ = fs::remove_file(&staging);
        return Err(err).with_context(|| {
            format!(
                "Failed placing upgraded executable at {}",
                dest.display()
            )
        });
    }

    let _ = fs::remove_file(&backup);
    Ok(())
}

#[cfg(windows)]
fn notify_shell_associations_changed() {
    use windows::Win32::UI::Shell::{SHChangeNotify, SHCNE_ASSOCCHANGED, SHCNF_IDLIST};
    unsafe {
        SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, None, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn supported_extensions_are_unique_and_dot_prefixed() {
        let all = all_supported_extensions();
        let mut seen = HashSet::new();
        for ext in &all {
            assert!(ext.starts_with('.'), "extension must start with '.': {ext}");
            assert_eq!(*ext, ext.to_lowercase(), "extension must be lowercase: {ext}");
            assert!(seen.insert(*ext), "duplicate extension: {ext}");
        }
        assert!(all.contains(&".mp4"));
        assert!(all.contains(&".mp3"));
        assert!(all.contains(&".wav"));
        assert!(all.contains(&".mkv"));
    }

    #[test]
    fn builds_valid_explorer_command_line() {
        let exe = Path::new(r"C:\Users\Test\AppData\Local\sonnet\sonnet.exe");
        let cmd = build_command_line(exe, WhisperModel::LargeV3Turbo);
        assert_eq!(
            cmd,
            r#""C:\Users\Test\AppData\Local\sonnet\sonnet.exe" transcribe "%1" --model large-v3-turbo --gui"#
        );
    }
}

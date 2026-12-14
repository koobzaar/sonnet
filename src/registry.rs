use crate::models::{data_dir, WhisperModel};
use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};

/// Registry key name used under `HKCU\Software\Classes\SystemFileAssociations\<ext>\shell\`.
pub const MENU_KEY_NAME: &str = "WhisperShell";
/// Label displayed in Windows Explorer's right-click context menu.
pub const MENU_LABEL: &str = "Transcribe with Whisper";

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
        "\"{}\" transcribe \"%1\" --model {} --pause",
        exe_path.display(),
        model.id()
    )
}

/// Current installation status of the Windows context menu.
#[derive(Debug, Clone)]
pub struct InstallStatus {
    pub registered_extensions: usize,
    pub total_extensions: usize,
    pub registered_command: Option<String>,
    pub installed_exe_path: PathBuf,
    pub installed_exe_exists: bool,
}

/// Default stable installation path for `whisper-shell.exe` (`%LOCALAPPDATA%\whisper-shell\whisper-shell.exe`).
pub fn installed_binary_path() -> Result<PathBuf> {
    Ok(data_dir()?.join("whisper-shell.exe"))
}

/// Installs the cascading "Transcribe with Whisper" right-click context menu for the current user
/// (no Administrator privileges required).
///
/// Unless `in_place` is true, copies the current executable to
/// `%LOCALAPPDATA%\whisper-shell\whisper-shell.exe` so moving or deleting the original download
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
    let icon_value = format!("{},0", target_exe.display());

    for ext in all_supported_extensions() {
        let base_path = format!(
            r"Software\Classes\SystemFileAssociations\{ext}\shell\{MENU_KEY_NAME}"
        );
        let (menu_key, _) = hkcu
            .create_subkey(&base_path)
            .with_context(|| format!("Failed creating registry key HKCU\\{base_path}"))?;

        menu_key.set_value("MUIVerb", &MENU_LABEL)?;
        menu_key.set_value("SubCommands", &"")?;
        menu_key.set_value("Icon", &icon_value)?;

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

/// Removes all "Transcribe with Whisper" right-click context menu entries for the current user.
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

    for ext in &extensions {
        let base_path = format!(
            r"Software\Classes\SystemFileAssociations\{ext}\shell\{MENU_KEY_NAME}"
        );
        if let Ok(key) = hkcu.open_subkey(&base_path) {
            registered += 1;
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
    fs::copy(src, dest).with_context(|| {
        format!(
            "Failed copying executable from {} to {}",
            src.display(),
            dest.display()
        )
    })?;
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
        let exe = Path::new(r"C:\Users\Test\AppData\Local\whisper-shell\whisper-shell.exe");
        let cmd = build_command_line(exe, WhisperModel::LargeV3Turbo);
        assert_eq!(
            cmd,
            r#""C:\Users\Test\AppData\Local\whisper-shell\whisper-shell.exe" transcribe "%1" --model large-v3-turbo --pause"#
        );
    }
}

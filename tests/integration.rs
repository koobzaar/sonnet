use std::path::PathBuf;
use std::process::Command;
use whisper_shell::output::{write_outputs, OutputFormat, TranscriptSegment};

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_whisper-shell"))
}

#[test]
fn cli_help_and_version_succeed() {
    let help = Command::new(bin_path())
        .arg("--help")
        .output()
        .expect("failed running whisper-shell --help");
    assert!(help.status.success());
    let stdout = String::from_utf8_lossy(&help.stdout);
    assert!(stdout.contains("transcribe"));
    assert!(stdout.contains("install"));
    assert!(stdout.contains("uninstall"));

    let version = Command::new(bin_path())
        .arg("--version")
        .output()
        .expect("failed running whisper-shell --version");
    assert!(version.status.success());
}

#[test]
fn cli_config_set_and_show_in_isolated_data_dir() {
    let temp_dir = std::env::temp_dir().join(format!(
        "whisper_shell_int_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&temp_dir);

    let set_out = Command::new(bin_path())
        .env("WHISPER_SHELL_DATA_DIR", &temp_dir)
        .args(["config", "set", "--formats", "txt,srt", "--language", "en"])
        .output()
        .expect("failed running config set");
    assert!(
        set_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&set_out.stderr)
    );

    let show_out = Command::new(bin_path())
        .env("WHISPER_SHELL_DATA_DIR", &temp_dir)
        .args(["config", "show"])
        .output()
        .expect("failed running config show");
    assert!(show_out.status.success());
    let stdout = String::from_utf8_lossy(&show_out.stdout);
    assert!(stdout.contains("txt, srt"), "unexpected stdout: {stdout}");
    assert!(stdout.contains("Language    : en"), "unexpected stdout: {stdout}");

    let models_out = Command::new(bin_path())
        .env("WHISPER_SHELL_DATA_DIR", &temp_dir)
        .args(["models", "list"])
        .output()
        .expect("failed running models list");
    assert!(models_out.status.success());
    let models_stdout = String::from_utf8_lossy(&models_out.stdout);
    assert!(models_stdout.contains("large-v3-turbo"));
    assert!(models_stdout.contains("tiny"));

    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn writes_sibling_txt_srt_and_vtt_files() {
    let temp_dir = std::env::temp_dir().join(format!(
        "whisper_shell_out_test_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&temp_dir);
    let fake_media = temp_dir.join("sample.mp4");

    let segments = vec![TranscriptSegment {
        start_ms: 1_250,
        end_ms: 4_500,
        text: "Testing output files.".to_string(),
    }];

    let written = write_outputs(
        &fake_media,
        &segments,
        &[OutputFormat::Txt, OutputFormat::Srt, OutputFormat::Vtt],
    )
    .expect("should write output files");

    assert_eq!(written.len(), 3);
    assert_eq!(
        std::fs::read_to_string(temp_dir.join("sample.txt")).unwrap(),
        "Testing output files.\n"
    );
    assert!(std::fs::read_to_string(temp_dir.join("sample.srt"))
        .unwrap()
        .contains("00:00:01,250 --> 00:00:04,500"));
    assert!(std::fs::read_to_string(temp_dir.join("sample.vtt"))
        .unwrap()
        .starts_with("WEBVTT"));

    let _ = std::fs::remove_dir_all(&temp_dir);
}

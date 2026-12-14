# whisper-shell

A lightweight, single-executable **Windows** tool written in **Rust** that adds a **Transcribe with Whisper** right-click context menu to audio and video files — letting you pick your desired **OpenAI Whisper** precision level and generate transcripts completely locally.

No Python runtime, no API key, no cloud upload, and no Administrator privileges required.

---

## Features

- **Native Windows Explorer Right-Click Menu** — Right-click any audio or video file and choose **Transcribe with Whisper** → pick your precision level (`Tiny`, `Base`, `Small`, `Medium`, `Large v3 Turbo`, or `Large v3`).
- **100% Local & Private** — Powered by OpenAI Whisper models via `whisper.cpp` (`whisper-rs`) compiled directly into a single ~9 MB native executable.
- **Zero External Dependencies** — Uses built-in **Windows Media Foundation** (`IMFSourceReader`) plus pure-Rust **Symphonia** to extract and resample audio from video and audio files out of the box (with automatic `ffmpeg` fallback for uncommon codecs if installed).
- **Automatic Model Management** — Downloads the chosen OpenAI Whisper GGML model automatically on first use with a progress bar and caches it under `%LOCALAPPDATA%\whisper-shell\models\`.
- **Flexible Output Formats** — Saves `<filename>.txt` right next to the media file by default, and optionally `.srt` / `.vtt` subtitles.
- **No Admin Required** — Installs per-user under `HKCU\Software\Classes\SystemFileAssociations` and uninstalls cleanly in one click.

---

## Quick Start

1. Download **`whisper-shell.exe`** (or `whisper-shell-windows-x86_64.zip`) from the [Latest Release](https://github.com/koobzaar/whisper-shell/releases/latest).
2. Double-click `whisper-shell.exe` and press **`1`** to install the right-click context menu (or run `whisper-shell.exe install` in PowerShell/Terminal).
3. Right-click any supported audio or video file in Windows Explorer → **Transcribe with Whisper** → choose a precision level.
4. Your transcript (`<filename>.txt`) is saved right next to the original file!

> **Windows 11 Tip:** In Windows 11's compact context menu, click **Show more options** (or press **Shift + Right-Click**) to see **Transcribe with Whisper**.

---

## Precision Levels

| Precision Level | CLI Name | Approx. Size | Best For |
| --- | --- | --- | --- |
| **Tiny** | `tiny` | ~75 MB | Fastest draft transcription |
| **Base** | `base` | ~142 MB | Fast everyday notes |
| **Small** | `small` | ~466 MB | Balanced speed & accuracy |
| **Medium** | `medium` | ~1.5 GB | High accuracy across languages |
| **Large v3 Turbo** | `large-v3-turbo` | ~1.6 GB | Near-top precision, much faster than Large v3 |
| **Large v3** | `large-v3` | ~3.1 GB | Maximum OpenAI Whisper precision |

Models are downloaded from [`ggerganov/whisper.cpp`](https://huggingface.co/ggerganov/whisper.cpp) on Hugging Face on first use and cached locally at `%LOCALAPPDATA%\whisper-shell\models\`.

---

## Supported Media Formats

- **Audio:** `.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, `.opus`, `.aac`, `.wma`, `.aiff`, `.amr`
- **Video:** `.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, `.wmv`, `.m4v`, `.flv`, `.ts`, `.mpeg`, `.mpg`, `.3gp`

> Most common formats (`.mp4`, `.mov`, `.m4a`, `.mp3`, `.wav`, `.wma`, `.wmv`, `.avi`, `.flac`, `.mkv`, `.ogg`, `.aac`) work natively with zero extra software. For uncommon codecs (such as `.opus`, `.flv`, or AC-3 audio), installing `ffmpeg` (`winget install Gyan.FFmpeg`) enables automatic fallback decoding.

---

## CLI Usage

Running `whisper-shell.exe` with no arguments opens the interactive setup wizard. You can also use it directly from the command line:

```powershell
# Install / uninstall Windows Explorer right-click menu
whisper-shell install
whisper-shell uninstall
whisper-shell status

# Transcribe a video or audio file directly
whisper-shell transcribe .\meeting.mp4 --model small
whisper-shell transcribe .\interview.mp3 --model large-v3-turbo --format txt,srt,vtt --language auto

# Change default output formats or language used by the right-click menu
whisper-shell config set --formats txt,srt --language auto
whisper-shell config show

# Manage cached Whisper models
whisper-shell models list
whisper-shell models download small
whisper-shell models remove tiny
```

---

## Building from Source (Windows)

### Prerequisites

- [Rust](https://rustup.rs/) (stable MSVC toolchain)
- Visual Studio Build Tools with **Desktop development with C++**
- [CMake](https://cmake.org/)
- LLVM `libclang.dll` (either full [LLVM](https://releases.llvm.org/) or `pip install libclang`, with `LIBCLANG_PATH` pointing to the directory containing `libclang.dll`)

### Build & Test

```powershell
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
cargo test
cargo build --release
```

The standalone binary will be at `target\release\whisper-shell.exe`.

---

## License

MIT — see [LICENSE](LICENSE).

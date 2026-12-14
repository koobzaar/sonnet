<div align="center">

# Sonnet

**Turn any audio or video file into clean text, right from your Windows right-click menu.**

100% local. Powered by OpenAI Whisper. No cloud, no Python, no admin rights required.

[![Latest Release](https://img.shields.io/github/v/release/koobzaar/sonnet?style=flat-square&color=10A37F&label=Download)](https://github.com/koobzaar/sonnet/releases/latest)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-2b313a?style=flat-square)](https://github.com/koobzaar/sonnet/releases/latest)
[![Built with Rust](https://img.shields.io/badge/Built%20with-Rust-2b313a?style=flat-square)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2b313a?style=flat-square)](LICENSE)

<br>

<img src="assets/preview-hero.jpg" alt="Right-clicking a video in Windows Explorer to transcribe with Sonnet" width="840">

</div>

---

## Download and Install (New to GitHub?)

If you have never downloaded an app from GitHub before, just follow these simple steps:

<p align="center">
  <a href="https://github.com/koobzaar/sonnet/releases/latest">
    <img src="https://img.shields.io/badge/Download%20Sonnet%20for%20Windows-Latest%20Release-10A37F?style=for-the-badge" alt="Download Sonnet for Windows">
  </a>
</p>

1. **Click the green button above** (or click **Releases** on the right side of this page) to open the latest release.
2. Scroll down to the **Assets** list at the bottom of the release notes.
3. Click **`sonnet.exe`** to download it. It is a single standalone file, so you do not need to unzip anything.
4. Double-click **`sonnet.exe`** to open it.
   > **Note about Windows SmartScreen:** Because Sonnet is a free, independent open-source app without a paid Microsoft signing certificate, Windows may show a blue *"Windows protected your PC"* popup the first time you run it. Click **More info**, then click **Run anyway**.
5. Click **Add to Right-Click Menu**. You are ready to go!

### How to Transcribe a File

1. Right-click any audio or video file in Windows Explorer.
   > **Windows 11 tip:** Click **Show more options** (or hold **Shift + Right-Click**) to see **Transcribe with Sonnet**.
2. Hover over **Transcribe with Sonnet** and pick a precision level (for most files, **Small** or **Large v3 Turbo** is the sweet spot).
3. Confirm the spoken language (or press **Enter**), wait a few seconds, and your transcript (`.txt`, `.srt`, or `.vtt`) is saved right next to the original file.

<div align="center">
  <img src="assets/preview-window.jpg" alt="Sonnet transcription window with live preview and one-click actions" width="800">
</div>

---

## Why Sonnet?

- **One-click right-click integration:** Works directly inside Windows Explorer across 22 audio and video formats. No terminal window popping up.
- **Completely private and offline:** Runs OpenAI Whisper models locally on your machine via `whisper.cpp`. Your recordings never leave your computer.
- **Fast on GPU or CPU:** Automatically accelerates with Vulkan GPU + Flash Attention when available, and falls back smoothly to multi-threaded CPU.
- **Smart language handling:** Detects your Windows locale on first launch, remembers your most-used recent languages as quick 1-click pills, improves auto-detection by skipping leading silence, and lets you switch language and re-transcribe instantly without re-extracting audio.
- **Zero extra software required:** Built-in Windows Media Foundation + Symphonia decoding handles MP4, MOV, MKV, MP3, M4A, WAV, FLAC, OGG, and more out of the box (with automatic FFmpeg fallback if installed).
- **Clean install and uninstall:** Installs per-user under `%LOCALAPPDATA%\sonnet` with zero Administrator privileges, and removes itself in one click.

---

## Precision Levels

Models download automatically from [Hugging Face (`ggerganov/whisper.cpp`)](https://huggingface.co/ggerganov/whisper.cpp) the first time you pick a tier and are cached locally for instant reuse.

| Precision | Size | Best For |
| :--- | :--- | :--- |
| **Tiny** | ~75 MB | Instant rough drafts |
| **Base** | ~142 MB | Quick everyday voice notes |
| **Small** | ~466 MB | Balanced speed and accuracy |
| **Medium** | ~1.5 GB | High accuracy across languages |
| **Large v3 Turbo** | ~1.6 GB | Best overall speed-to-quality ratio |
| **Large v3** | ~3.1 GB | Maximum transcription accuracy |

---

## Supported Formats

- **Audio:** `.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, `.opus`, `.aac`, `.wma`, `.aiff`, `.amr`
- **Video:** `.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, `.wmv`, `.m4v`, `.flv`, `.ts`, `.mpeg`, `.mpg`, `.3gp`
- **Outputs:** Plain text (`.txt`), SubRip subtitles (`.srt`), WebVTT subtitles (`.vtt`)

For uncommon codecs (such as Opus, AC-3, or FLV), installing FFmpeg (`winget install Gyan.FFmpeg`) enables automatic fallback decoding.

---

<details>
<summary><strong>Command Line Usage (Optional)</strong></summary>

<br>

Running `sonnet.exe` with no arguments opens the native GUI. You can also script everything from PowerShell or Terminal:

```powershell
# Install, inspect, or remove the Windows Explorer right-click menu
sonnet install
sonnet status
sonnet uninstall

# Transcribe any audio or video file directly
sonnet transcribe .\meeting.mp4 --model large-v3-turbo
sonnet transcribe .\interview.mp3 --model small --format txt,srt,vtt --language pt

# Update default formats, language, or prompt behavior
sonnet config set --formats txt,srt --language pt --ask-language true
sonnet config show

# Manage locally cached Whisper models
sonnet models list
sonnet models download large-v3-turbo
sonnet models remove tiny
```

</details>

<details>
<summary><strong>Building from Source (Developers)</strong></summary>

<br>

**Prerequisites (Windows):**
- [Rust](https://rustup.rs/) (stable MSVC toolchain)
- Visual Studio Build Tools with **Desktop development with C++**
- [CMake](https://cmake.org/)
- LLVM `libclang.dll` (set `LIBCLANG_PATH` to `C:\Program Files\LLVM\bin`)
- Optional: [Vulkan SDK](https://vulkan.lunarg.com/) for GPU acceleration (or pass `--no-default-features` for a CPU-only build)

```powershell
$env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"
cargo test
cargo build --release
```

The standalone executable will be at `target\release\sonnet.exe`.

</details>

---

## License

MIT. See [LICENSE](LICENSE) for details.

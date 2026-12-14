fn main() {
    println!("cargo:rerun-if-changed=assets/whisper-shell.ico");

    #[cfg(target_os = "windows")]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/whisper-shell.ico");
        res.set("ProductName", "Whisper Shell");
        res.set(
            "FileDescription",
            "Windows right-click audio & video transcription with OpenAI Whisper",
        );
        if let Err(err) = res.compile() {
            println!("cargo:warning=Could not embed Windows icon resource: {err}");
        }
    }
}

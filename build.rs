fn main() {
    println!("cargo:rerun-if-changed=assets/sonnet.ico");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    // Delay-load vulkan-1.dll on Windows MSVC so sonnet.exe still launches cleanly and
    // falls back to CPU on PCs/VMs without a Vulkan runtime installed.
    if target_os == "windows"
        && target_env == "msvc"
        && std::env::var_os("CARGO_FEATURE_VULKAN").is_some()
    {
        println!("cargo:rustc-link-lib=delayimp");
        println!("cargo:rustc-link-arg=/DELAYLOAD:vulkan-1.dll");
    }

    #[cfg(target_os = "windows")]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/sonnet.ico");
        res.set("ProductName", "Sonnet");
        res.set(
            "FileDescription",
            "Right-click local audio & video transcription for Windows powered by OpenAI Whisper",
        );
        res.set_manifest(
            r#"<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
    </windowsSettings>
  </application>
</assembly>"#,
        );
        if let Err(err) = res.compile() {
            println!("cargo:warning=Could not embed Windows icon/manifest resource: {err}");
        }
    }
}

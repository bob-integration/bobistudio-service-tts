# Bobi.Studio text-to-speech

*[Version française](README.md)*

Optional text-to-speech for the voice ident of the [audio console](https://github.com/bob-integration/bobistudio-plugin-audio_console): a strip or a bus announces its name in a loop.
Submodule of [bobi.studio](https://github.com/bob-integration/bobistudio), mounted on `services/tts/`.

## What it does

- **Nothing is installed by default.** The "Install" button in its Settings tab creates a separate
  environment and downloads the Kokoro-82M model (Apache-2.0), checked by hash: about 370 MB, on the
  controller only. "Uninstall" removes everything.
- French and English voices.
- Synthesis runs in a low-priority subprocess, and each announcement is cached.

In high availability, the standby controller needs its own installation.

## License

GNU GPL v3 or later — see `LICENSE`.

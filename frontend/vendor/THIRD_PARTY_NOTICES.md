# Third-party assets

Vendored so the presentation works without a network connection. Licence texts sit beside each library.

| Asset | Version | Licence | Source |
|---|---|---|---|
| three.js (`vendor/three/`, only the files TalkingHead imports) | 0.186 | MIT | https://github.com/mrdoob/three.js |
| TalkingHead (`vendor/talkinghead/`) | 1.8.2 | MIT | https://github.com/met4citizen/TalkingHead |
| HeadAudio (`vendor/headaudio/`, incl. `model-en-mixed.bin`) | 1.1.0 | MIT | https://github.com/met4citizen/HeadAudio |
| Human avatar `avatar/brunette.glb` | TalkingHead repo, `avatars/brunette.glb` | CC BY-NC 4.0 — non-commercial use only, with attribution | Created at Ready Player Me; see the TalkingHead README licence notes |
| Capybara portrait `avatar/capybara.jpg` | — | Supplied by the presenter for this project | Animated at runtime by `frontend/avatar-capybara.js`; the file is unmodified |

Attribution for the human avatar: "Avatar created at Ready Player Me, distributed with TalkingHead by Mika Suominen, CC BY-NC 4.0."

# Models NOVA downloads

`nova setup` (or `make models`) downloads these from their official pages, pinned to the revisions in `nova_avatar/models.py`. NOVA does not redistribute them: each one is fetched to your machine under its own licence.

| Model | Used for | Licence | Source |
|---|---|---|---|
| Kokoro-82M (ONNX int8 build by kokoro-onnx) | English voice | Apache-2.0 (model); MIT (kokoro-onnx build) | https://huggingface.co/hexgrad/Kokoro-82M, https://github.com/thewh1teagle/kokoro-onnx |
| Piper `ne_NP-google-medium` | Nepali voice | Trained on OpenSLR 43, **CC BY-SA 4.0**: attribution required | https://huggingface.co/rhasspy/piper-voices, http://www.openslr.org/43/ |
| Piper `ne_NP-chitwan-medium` | Nepali voice (male) | CC0 | https://huggingface.co/rhasspy/piper-voices |
| Whisper large-v3-turbo (whisper.cpp q5_0) | Offline speech recognition | MIT | https://huggingface.co/ggerganov/whisper.cpp |
| Qwen3.5-4B (MLX 4-bit) | Offline answers and camera vision | Apache-2.0 | https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit |

Attribution for the Nepali google voice: "Nepali speech data from Google, OpenSLR 43 (Sodimana et al., 2018), CC BY-SA 4.0; voice trained by the Piper project."

Kokoro's phonemes come from espeak-ng (GPL-3.0), installed from PyPI by `kokoro-onnx` through `espeakng-loader`. NOVA uses it as a separate dependency and does not include its code.

Gemini (Google) and Groq are online services, used with your own API keys under those providers' terms.

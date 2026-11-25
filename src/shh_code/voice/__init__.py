"""Local push-to-talk voice: speech-to-text and text-to-speech that run entirely on this machine.

Nothing here talks to the model provider. A recording lives in memory only (no temp files, nothing saved);
what reaches the model is the transcript, sent as an ordinary typed message would be. The only thing voice
writes to disk is the model files, downloaded once into the voice cache (models.py) and checked against
SHA-256 pins in the code before every load. Incognito runs use models that are already there and write
nothing at all.

Layout, one small module per job:

  base.py        the interfaces (SpeechToText, TextToSpeech, AudioIO), Audio and the errors
  models.py      the pinned model table, the cache and the checked download
  whisper_stt.py WhisperCppSTT (whisper.cpp through pywhispercpp)
  kokoro_tts.py  KokoroTTS (Kokoro on onnxruntime, espeak-ng from the espeakng-loader wheel; the default)
  piper_tts.py   PiperTTS (Piper voices on onnxruntime)
  say_tts.py     SayTTS (macOS /usr/bin/say and Apple's on-device voices; no download)
  audio_io.py    SoundDeviceIO (microphone and speaker through PortAudio)
  speechtext.py  streamed Markdown -> sentences worth saying aloud
  speaker.py     the playback worker and ReplySpeech, the gate that only lets verified text through
  session.py     VoiceMode: push-to-talk at the prompt, transcription, speaking the replies
  tinfoil.py     a placeholder for Tinfoil's speech enclaves, which cannot be selected

The engines' packages (numpy, pywhispercpp, kokoro-onnx, onnxruntime, piper-tts, sounddevice) come with the
optional `voice` extra and are only imported when voice is switched on, so the rest of shh-code neither needs
nor loads them.
"""

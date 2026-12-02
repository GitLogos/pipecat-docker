# Pipecat Docker (OpenAI-Compatible Full-Duplex Voice Agent)

A lightweight, ready-to-run Docker image for [Pipecat](https://github.com/pipecat-ai/pipecat) using WebRTC (`SmallWebRTCTransport` + prebuilt browser UI) and Silero VAD, wired entirely through environment variables to external OpenAI-compatible **STT**, **LLM**, and **TTS** endpoints (such as `whisper.cpp`, `llama.cpp` / Ollama, and `audio.cpp`).

No inference engines or model weights are bundled in the image.

## Image

Published automatically to GitHub Container Registry via GitHub Actions (`linux/amd64`, `linux/arm64`):

```text
ghcr.io/gitlogos/pipecat-docker:latest
```

## Quick Start

Copy `docker-compose.example.yml` to `compose.yaml`, update the endpoint URLs/models, and run:

```bash
docker compose up -d
```

Open `http://<host>:7860/client` (or put it behind HTTPS via Caddy/Nginx — browsers require HTTPS or `localhost` to grant microphone access).

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `STT_BASE_URL` | Yes | — | OpenAI-compatible STT base URL (e.g. `http://host:11242/v1`) |
| `STT_API_KEY` | No | `not-needed` | API key for STT endpoint |
| `STT_MODEL` | No | `whisper-1` | STT model ID |
| `STT_LANGUAGE` | No | `en` | Language code (e.g. `it`, `en`) |
| `STT_PROMPT` | No | — | Optional STT prompt |
| `LLM_BASE_URL` | Yes | — | OpenAI-compatible LLM base URL |
| `LLM_API_KEY` | No | `not-needed` | API key for LLM endpoint |
| `LLM_MODEL` | No | `gpt-4o-mini` | LLM model ID |
| `LLM_SYSTEM_PROMPT` | No | Voice-friendly default | System instruction for the LLM |
| `TTS_BASE_URL` | Yes | — | OpenAI-compatible TTS base URL (e.g. `http://host:11343/v1`) |
| `TTS_API_KEY` | No | `not-needed` | API key for TTS endpoint |
| `TTS_MODEL` | No | `tts-1` | TTS model ID (e.g. `zonos3`, `kokoro`) |
| `TTS_VOICE` | No | `alloy` | Any voice name supported by your backend (e.g. `italian2`, `english2`, `if_sara`) |
| `TTS_RESPONSE_FORMAT` | No | `wav` | `wav` (auto-detects sample rate from header) or `pcm` |
| `TTS_STREAM_FORMAT` | No | — | Optional stream format (e.g. `audio` with `pcm` for `audio.cpp` raw PCM streaming) |
| `TTS_SAMPLE_RATE` | No | `24000` | Sample rate in Hz when `TTS_RESPONSE_FORMAT=pcm` (e.g. `44100` for Zonos3) |
| `TTS_EXTRA_BODY` | No | — | Optional JSON object merged into TTS request body (e.g. `'{"options":{"language":"it"}}'`) |
| `TTS_SPEED` | No | — | Optional speech speed multiplier |
| `TTS_INSTRUCTIONS` | No | — | Optional TTS instructions |
| `BOT_GREETING` | No | — | Optional user prompt injected when a client connects |
| `PIPECAT_HOST` | No | `0.0.0.0` | Bind host |
| `PIPECAT_PORT` | No | `7860` | Bind port |
| `PIPECAT_ICE_SERVERS` | No | — | Optional custom STUN/TURN servers for WebRTC |

## Notes for WebRTC in Docker

- On Linux, `network_mode: host` is recommended so WebRTC ICE/UDP works cleanly on your LAN.
- Browsers block microphone access over plain HTTP on non-localhost addresses; terminate HTTPS with a reverse proxy such as Caddy.

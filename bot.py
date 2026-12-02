import json
import os
import struct
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from loguru import logger
from openai import AsyncOpenAI

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMRunFrame,
    TTSAudioRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker, ProcessorUnusablePolicy
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant in a real-time voice conversation. "
    "Keep responses concise and natural for speech; avoid markdown, bullet points, or emojis."
)


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def _env_float(name: str) -> float | None:
    raw = _env_str(name)
    return float(raw) if raw is not None else None


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    return int(raw) if raw is not None else default


def _env_json(name: str) -> dict[str, Any] | None:
    raw = _env_str(name)
    if raw is None:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} must be a JSON object")
    return parsed


def _parse_language(code: str | None) -> Language | str:
    if not code:
        return Language.EN
    normalized = code.strip().replace("_", "-").lower()
    for lang in Language:
        if lang.value.lower() == normalized:
            return lang
    base = normalized.split("-")[0]
    for lang in Language:
        if lang.value.lower() == base:
            return lang
    return code.strip()


def _parse_wav_header(buf: bytes) -> tuple[int, int, int, int] | None:
    """Parse a RIFF/WAVE header. Returns (sample_rate, channels, bits_per_sample, data_offset) or None if incomplete."""
    if len(buf) < 12 or buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        return None
    pos = 12
    sample_rate = None
    channels = None
    bits_per_sample = None
    while pos + 8 <= len(buf):
        chunk_id = buf[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", buf, pos + 4)[0]
        pos += 8
        if chunk_id == b"fmt ":
            if pos + 16 > len(buf):
                return None
            _, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from("<HHIIHH", buf, pos)
            pos += chunk_size + (chunk_size % 2)
        elif chunk_id == b"data":
            if sample_rate is None or channels is None or bits_per_sample is None:
                return None
            return sample_rate, channels, bits_per_sample, pos
        else:
            if pos + chunk_size > len(buf):
                return None
            pos += chunk_size + (chunk_size % 2)
    return None


@dataclass
class OpenAICompatibleTTSSettings(TTSSettings):
    instructions: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class OpenAICompatibleTTSService(TTSService):
    """OpenAI-compatible TTS service without OpenAI's hardcoded voice allowlist.

    Works with audio.cpp, Kokoro-FastAPI, LocalAI, Speaches, and OpenAI.
    Supports custom voices, extra_body JSON, raw PCM streaming, and WAV (auto-detecting sample rate).
    """

    Settings = OpenAICompatibleTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        voice: str,
        response_format: str = "wav",
        stream_format: str | None = None,
        sample_rate: int = 24000,
        instructions: str | None = None,
        speed: float | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs,
    ):
        settings = self.Settings(
            model=model,
            voice=voice,
            language=None,
            instructions=instructions,
            speed=speed,
        )
        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=settings,
            **kwargs,
        )
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._response_format = response_format.lower()
        self._stream_format = stream_format
        self._extra_body = dict(extra_body) if extra_body else None

    def can_generate_metrics(self) -> bool:
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        create_params: dict[str, Any] = {
            "input": text,
            "model": self._settings.model,
            "voice": self._settings.voice,
            "response_format": self._response_format,
        }
        if self._settings.instructions:
            create_params["instructions"] = self._settings.instructions
        if self._settings.speed is not None:
            create_params["speed"] = self._settings.speed

        extra_body = dict(self._extra_body) if self._extra_body else {}
        if self._stream_format and "stream_format" not in extra_body:
            extra_body["stream_format"] = self._stream_format
        if extra_body:
            create_params["extra_body"] = extra_body

        try:
            async with self._client.audio.speech.with_streaming_response.create(**create_params) as r:
                if r.status_code != 200:
                    error = await r.text()
                    logger.error(f"TTS error (status {r.status_code}): {error}")
                    yield ErrorFrame(error=f"TTS error (status {r.status_code}): {error}")
                    return

                await self.start_tts_usage_metrics(text)

                if self._response_format == "wav":
                    header_buf = bytearray()
                    parsed_wav: tuple[int, int, int, int] | None = None
                    remainder = bytearray()
                    async for chunk in r.iter_bytes(self.chunk_size):
                        if not chunk:
                            continue
                        if parsed_wav is None:
                            header_buf.extend(chunk)
                            parsed_wav = _parse_wav_header(bytes(header_buf))
                            if parsed_wav is None:
                                continue
                            wav_rate, wav_channels, bits_per_sample, data_offset = parsed_wav
                            frame_bytes = max(1, (bits_per_sample // 8) * wav_channels)
                            pcm = bytes(header_buf[data_offset:])
                            header_buf.clear()
                        else:
                            wav_rate, wav_channels, bits_per_sample, _ = parsed_wav
                            frame_bytes = max(1, (bits_per_sample // 8) * wav_channels)
                            pcm = chunk

                        if remainder:
                            pcm = bytes(remainder) + pcm
                            remainder.clear()
                        usable = len(pcm) - (len(pcm) % frame_bytes)
                        if usable < len(pcm):
                            remainder.extend(pcm[usable:])
                        if usable > 0:
                            await self.stop_ttfb_metrics()
                            yield TTSAudioRawFrame(
                                pcm[:usable], wav_rate, wav_channels, context_id=context_id
                            )
                else:
                    remainder = bytearray()
                    frame_bytes = 2  # 16-bit mono PCM
                    async for chunk in r.iter_bytes(self.chunk_size):
                        if not chunk:
                            continue
                        pcm = bytes(remainder) + chunk if remainder else chunk
                        remainder.clear()
                        usable = len(pcm) - (len(pcm) % frame_bytes)
                        if usable < len(pcm):
                            remainder.extend(pcm[usable:])
                        if usable > 0:
                            await self.stop_ttfb_metrics()
                            yield TTSAudioRawFrame(
                                pcm[:usable], self.sample_rate, 1, context_id=context_id
                            )
        except Exception as e:
            logger.exception(f"TTS request failed: {e}")
            yield ErrorFrame(error=f"TTS request failed: {e}")


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    stt_base_url = _env_str("STT_BASE_URL")
    llm_base_url = _env_str("LLM_BASE_URL")
    tts_base_url = _env_str("TTS_BASE_URL")

    if not stt_base_url or not llm_base_url or not tts_base_url:
        raise RuntimeError(
            "STT_BASE_URL, LLM_BASE_URL, and TTS_BASE_URL environment variables must all be set."
        )

    stt = OpenAISTTService(
        api_key=_env_str("STT_API_KEY", "not-needed"),
        base_url=stt_base_url,
        settings=OpenAISTTService.Settings(
            model=_env_str("STT_MODEL", "whisper-1"),
            language=_parse_language(_env_str("STT_LANGUAGE", "en")),
            prompt=_env_str("STT_PROMPT"),
        ),
    )

    llm = OpenAILLMService(
        api_key=_env_str("LLM_API_KEY", "not-needed"),
        base_url=llm_base_url,
        settings=OpenAILLMService.Settings(
            model=_env_str("LLM_MODEL", "gpt-4o-mini"),
            system_instruction=_env_str("LLM_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
        ),
    )

    tts = OpenAICompatibleTTSService(
        api_key=_env_str("TTS_API_KEY", "not-needed"),
        base_url=tts_base_url,
        model=_env_str("TTS_MODEL", "tts-1"),
        voice=_env_str("TTS_VOICE", "alloy"),
        response_format=_env_str("TTS_RESPONSE_FORMAT", "wav"),
        stream_format=_env_str("TTS_STREAM_FORMAT"),
        sample_rate=_env_int("TTS_SAMPLE_RATE", 24000),
        instructions=_env_str("TTS_INSTRUCTIONS"),
        speed=_env_float("TTS_SPEED"),
        extra_body=_env_json("TTS_EXTRA_BODY"),
    )

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    greeting = _env_str("BOT_GREETING")

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        if greeting:
            context.add_message({"role": "user", "content": greeting})
            await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    webrtc_connection: SmallWebRTCConnection = runner_args.webrtc_connection
    transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
    )
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()

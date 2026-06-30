"""FastAPI WebSocket endpoint for the Hybrid Diarization pipeline.

Bridges browser-captured PCM16 audio → DiarizationOrchestrator.

WebSocket protocol (JSON):
  Client → Server:  binary frames (raw PCM16, 16000 Hz, mono, 16-bit)
  Server → Client:  {"type": "partial", "text": "..."}
                    {"type": "language", "code": "en-IN"}
                    {"type": "final", "transcript": "Doctor: ...\\nPatient: ..."}
                    {"type": "error", "message": "..."}
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncGenerator

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from api.auth import decode_token
from client.llm_client import LLMClient
from speechtospeech.hybrid.orchestrator import DiarizationOrchestrator
from speechtospeech.hybrid.stt_provider import HybridSTTProvider
from speechtospeech.webvad import VoiceActivityDetector

logger = logging.getLogger(__name__)

router = APIRouter()


@router.websocket("/diarize")
async def diarized_consultation(ws: WebSocket) -> None:
    """Hybrid streaming + diarization consultation endpoint.

    Accepts binary PCM16 audio frames and returns partial streaming
    transcripts followed by a final speaker-attributed transcript.
    The session auto-ends on VAD silence timeout, and the diarized
    result is sent while the WebSocket is still open.
    """
    token = _extract_token(ws)

    if not token:
        logger.warning("WebSocket handshake rejected: missing auth token.")
        await ws.close(code=1008)
        return

    try:
        user = decode_token(token)
        ws.state.user = user
    except Exception as exc:
        logger.error("WebSocket auth failed: %s", exc)
        await ws.close(code=1008)
        return

    await ws.accept()
    user_id = str(user.get("id", "unknown_user"))
    session_id = f"{user_id}_{hex(id(ws))}"
    logger.info("Diarization session started — user=%s session=%s", user_id, session_id)

    config = ws.app.state.config
    connection_open = True
    ws_write_lock = asyncio.Lock()

    async def safe_send_json(data: dict[str, Any]) -> None:
        nonlocal connection_open
        async with ws_write_lock:
            if not connection_open:
                return
            try:
                await ws.send_json(data)
            except WebSocketDisconnect:
                connection_open = False
                raise
            except Exception as exc:
                connection_open = False
                logger.error("WebSocket send failed: %s", exc)
                raise

    async def safe_close(code: int = 1000, reason: str = "") -> None:
        nonlocal connection_open
        async with ws_write_lock:
            if not connection_open:
                return
            try:
                await ws.close(code=code, reason=reason)
            except Exception as exc:
                logger.debug("WebSocket close failed: %s", exc)
            finally:
                connection_open = False

    # Build LLM client for role mapping (reuses existing config credentials)
    llm_client = LLMClient(config) if config.api_key else None

    session_client = None
    if config.api_key and config.base_url:
        from openai import AsyncOpenAI
        session_client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )

    provider = HybridSTTProvider(
        api_key=config.sarvam_api_key,
        streaming_model=config.sarvam_stt_model,
        batch_model=getattr(config, "hybrid_batch_model", None) or config.sarvam_stt_model,
        language_code="unknown",
        sample_rate=16000,
        num_speakers=2,
        llm_client=llm_client,
        llm_model=config.model_name,
        session_id=session_id,
    )

    vad = VoiceActivityDetector(threshold=0.01, silence_duration=2.5)

    async def ws_on_partial(transcript: dict[str, Any]) -> None:
        """Callback that forwards live transcripts to the WebSocket client."""
        text = transcript.get("text", "").strip()
        if not text:
            return

        language = transcript.get("language")
        if language and language not in ("unknown", "en-IN", "en"):
            try:
                await safe_send_json({"type": "language", "code": language})
            except WebSocketDisconnect:
                pass

        if transcript.get("is_final") and text:
            try:
                await safe_send_json({"type": "partial", "text": text})
            except WebSocketDisconnect:
                pass

    orchestrator = DiarizationOrchestrator(
        provider=provider,
        vad=vad,
        silence_timeout=2.5,
        max_session_duration=600.0,
        on_partial=ws_on_partial,
    )

    try:
        await provider.connect()
        logger.info("Diarization provider connected — session=%s", session_id)

        async def audio_source() -> AsyncGenerator[bytes, None]:
            """Bridge WebSocket binary frames → async byte generator.

            Polls with a short timeout so VAD silence events can interrupt
            the blocking receive and trigger session finalization.
            """
            while connection_open and not orchestrator._session_done.is_set():
                try:
                    chunk = await asyncio.wait_for(
                        ws.receive_bytes(), timeout=0.5
                    )
                    yield chunk
                except asyncio.TimeoutError:
                    continue
                except WebSocketDisconnect:
                    logger.info("Client disconnected — session=%s", session_id)
                    break
                except Exception as exc:
                    logger.error("audio_source error: %s", exc)
                    break

        final_transcript = await orchestrator.run(audio_source())

        try:
            await safe_send_json({
                "type": "final",
                "transcript": final_transcript,
            })
        except WebSocketDisconnect:
            pass

    except WebSocketDisconnect:
        logger.info("Client disconnected — session=%s", session_id)
    except Exception as exc:
        logger.exception("Diarization session error: %s", exc)
        try:
            await safe_send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        try:
            await provider.close()
        except Exception:
            logger.exception("Provider close error")

        if session_client:
            try:
                await session_client.close()
            except Exception:
                pass

        try:
            await safe_close()
        except Exception:
            pass

        logger.info("Diarization session ended — session=%s", session_id)


def _extract_token(ws: WebSocket) -> str | None:
    auth_header = ws.headers.get("Authorization")
    if auth_header and auth_header.startswith("Bearer "):
        return auth_header.split(" ")[1]
    return ws.query_params.get("token")

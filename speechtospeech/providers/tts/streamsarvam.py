from __future__ import annotations
import asyncio
from sarvamai import AsyncSarvamAI

class SarvamStreamingTTSProvider:

    def __init__(
        self,
        api_key: str,
        language_code: str = "en-IN",
        speaker: str = "neha",
        model: str = "bulbul:v3",
    ):
        self.client = AsyncSarvamAI(api_subscription_key=api_key)
        self.language_code = language_code
        self.speaker = speaker
        self.model = model

        self.ctx = None
        self.socket = None
        # Prevent race conditions when background tasks interrupt each other
        self.lock = asyncio.Lock()

    async def _connect_with_retry(self, retries: int = 3, delay: float = 1.0) -> bool:
        """Try to connect up to `retries` times with delay between attempts."""
        for attempt in range(retries):
            try:
                print(f"Connecting to Sarvam TTS WebSocket (attempt {attempt + 1}/{retries})...")
                await self._cleanup()
                self.ctx = self.client.text_to_speech_streaming.connect(
                    model=self.model,
                    send_completion_event=True
                )
                self.socket = await self.ctx.__aenter__()
                await self.socket.configure(
                    target_language_code=self.language_code,
                    speaker=self.speaker,
                    speech_sample_rate=24000,
                    output_audio_codec="wav",
                )
                print("TTS Connected & Configured")
                return True
            except Exception as e:
                print(f"TTS connection attempt {attempt + 1} failed: {e}")
                await self._cleanup()
                if attempt < retries - 1:
                    await asyncio.sleep(delay)
        return False

    async def connect(self):
        """Establishes a clean connection state, closing old contexts safely."""
        async with self.lock:
            await self._connect_with_retry()

    async def update_config(self, language_code: str, speaker: str):
        self.language_code = language_code
        self.speaker = speaker
        if self.socket:
            await self.socket.configure(
                target_language_code=self.language_code,
                speaker=self.speaker,
                speech_sample_rate=24000,
                output_audio_codec="wav",
            )

    async def ensure_connected(self):
        """Lazy connection guard — reconnects if socket is None or dead."""
        if self.socket is None:
            async with self.lock:
                if self.socket is None:
                    await self._connect_with_retry()

    async def send_text(self, text: str):
        if not text.strip():
            return

        for attempt in range(2):
            try:
                await self.ensure_connected()
                if self.socket:
                    await self.socket.convert(text)
                return
            except Exception as e:
                print(f"TTS convert error (attempt {attempt + 1}): {e}")
                async with self.lock:
                    await self._cleanup()
                if attempt == 0:
                    await asyncio.sleep(0.5)
                else:
                    print("TTS convert failed after retry, giving up for this chunk.")

    async def receive_audio(self):
        try:
            await self.ensure_connected()
            if not self.socket:
                return None

            res = await self.socket.recv()

            # Catch raw API error drops gracefully
            if res and getattr(res, "type", None) == "error":
                code = getattr(res.data, "code", None) if hasattr(res, "data") else None
                if code == 408:
                    print("TTS idle timeout (408) — will reconnect on next send.")
                    async with self.lock:
                        await self._cleanup()
            return res
        except Exception as e:
            print(f"TTS recv error: {e}")
            async with self.lock:
                await self._cleanup()
            return None

    async def flush(self):
        if self.socket:
            try:
                await self.socket.flush()
            except Exception:
                pass

    async def _cleanup(self):
        """Internal low-level resetting utility."""
        if self.ctx:
            try:
                await self.ctx.__aexit__(None, None, None)
            except Exception:
                pass
        self.ctx = None
        self.socket = None

    async def close(self):
        """Safely cleans up execution variables and exits active connection contexts."""
        async with self.lock:
            await self._cleanup()
            print("TTS Connection Reference Cleared")


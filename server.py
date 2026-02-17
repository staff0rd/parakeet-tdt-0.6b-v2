import asyncio
import logging
import pathlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from aiohttp import web

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MAX_BUFFER_SECONDS = 30
MAX_BUFFER_SAMPLES = MAX_BUFFER_SECONDS * SAMPLE_RATE

STATIC_DIR = pathlib.Path(__file__).parent / "static"

model = None
executor = ThreadPoolExecutor(max_workers=1)


def load_model():
    import nemo.collections.asr as nemo_asr

    log.info("Loading Parakeet TDT 0.6B v2 model...")
    asr_model = nemo_asr.models.ASRModel.from_pretrained(
        model_name="nvidia/parakeet-tdt-0.6b-v2"
    )
    asr_model.eval()

    log.info("Running warmup inference...")
    dummy = np.zeros(SAMPLE_RATE, dtype=np.float32)
    asr_model.transcribe([dummy])
    log.info("Model ready.")

    return asr_model


def _transcribe(audio: np.ndarray) -> str:
    output = model.transcribe([audio])
    result = output[0]
    return result.text if hasattr(result, "text") else str(result)


async def index_handler(request):
    return web.FileResponse(STATIC_DIR / "index.html")


async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    log.info("Client connected")

    loop = asyncio.get_event_loop()
    audio_buffer = bytearray()
    committed_text = ""
    running = True

    async def transcription_loop():
        nonlocal audio_buffer, committed_text, running

        while running:
            await asyncio.sleep(1.0)

            if not audio_buffer or ws.closed:
                continue

            # Snapshot the buffer so new data arriving during inference is safe
            snapshot = bytes(audio_buffer)
            samples = np.frombuffer(snapshot, dtype=np.float32)
            n = len(samples)

            if n < SAMPLE_RATE // 4:  # skip if < 250 ms
                continue

            # Buffer exceeds 30 s -> commit and trim
            if n > MAX_BUFFER_SAMPLES:
                try:
                    text = await loop.run_in_executor(
                        executor, _transcribe, samples
                    )
                except Exception:
                    log.exception("Transcription failed")
                    continue

                if text.strip():
                    committed_text = (committed_text + " " + text).strip()

                # Remove only the bytes we transcribed; keep anything new
                del audio_buffer[: len(snapshot)]

                if not ws.closed:
                    await ws.send_json(
                        {"type": "partial", "text": "", "committed": committed_text}
                    )
                continue

            # Normal partial transcription
            try:
                text = await loop.run_in_executor(executor, _transcribe, samples)
            except Exception:
                log.exception("Transcription failed")
                continue

            if not ws.closed:
                await ws.send_json(
                    {"type": "partial", "text": text, "committed": committed_text}
                )

    task = asyncio.create_task(transcription_loop())

    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY:
                audio_buffer.extend(msg.data)
            elif msg.type == web.WSMsgType.ERROR:
                log.error("WebSocket error: %s", ws.exception())
                break
    finally:
        running = False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        log.info("Client disconnected")

    return ws


def create_app():
    app = web.Application()
    app.router.add_get("/", index_handler)
    app.router.add_get("/ws", websocket_handler)
    return app


if __name__ == "__main__":
    model = load_model()
    app = create_app()
    log.info("Starting server at http://localhost:8765")
    web.run_app(app, host="0.0.0.0", port=8765)

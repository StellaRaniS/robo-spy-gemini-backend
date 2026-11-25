
import os
import asyncio

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

app = FastAPI(title="ROBO SPY 2.0 Voice Backend")

GEMINI_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")

SYSTEM_INSTRUCTION = """
You are ROBO SPY 2.0, a friendly voice assistant for children.
Speak naturally, warmly and clearly.
Keep answers short and easy to understand.
Be encouraging, educational and safe.
"""


@app.get("/")
async def home():
    return {
        "project": "ROBO SPY 2.0",
        "status": "Backend is running"
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.websocket("/ws")
async def voice_connection(websocket: WebSocket):
    await websocket.accept()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        await websocket.send_text("ERROR: GEMINI_API_KEY is missing")
        await websocket.close()
        return

    client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(api_version="v1beta")
)

    try:
        async with client.aio.live.connect(
            model=GEMINI_MODEL,
            config=types.LiveConnectConfig(
                response_modalities=[types.Modality.AUDIO],
                system_instruction=types.Content(
                    parts=[types.Part(text=SYSTEM_INSTRUCTION)]
                )
            )
        ) as session:

            await websocket.send_text("READY")

            while True:
                audio_received = False

                # Receive one complete recording from ESP32
                while True:
                    message = await websocket.receive()

                    if message["type"] == "websocket.disconnect":
                        return

                    if message.get("bytes") is not None:
                        audio_received = True
                        audio_data = message["bytes"]

                        # Send audio in 40 ms chunks.
                        for pos in range(0, len(audio_data), 1280):
                            chunk = audio_data[pos:pos + 1280]

                            await session.send_realtime_input(
                                audio=types.Blob(
                                    data=chunk,
                                    mime_type="audio/pcm;rate=16000"
                                )
                            )

                    elif message.get("text") == "END":
                        break

                if not audio_received:
                    await websocket.send_text("ERROR: No audio received")
                    continue

                # Tell Gemini that the recording has ended.
                await session.send_realtime_input(
                    audio_stream_end=True
                )

                # Receive Gemini's spoken response.
                async for response in session.receive():

                    content = response.server_content

                    if content and content.model_turn:
                        for part in content.model_turn.parts:
                            if part.inline_data:
                                audio_bytes = part.inline_data.data

                                if audio_bytes:
                                    await websocket.send_bytes(
                                        audio_bytes
                                    )

                    if content and content.turn_complete:
                        break

                # Tell ESP32 that playback can finish.
                await websocket.send_text("DONE")

    except WebSocketDisconnect:
        print("ROBO SPY disconnected")

    except Exception as e:
        print("Gemini connection error:", str(e))
        try:
            await websocket.send_text("ERROR: Gemini connection failed")
        except Exception:
            pass

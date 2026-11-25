
import os
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("robo-spy")

app = FastAPI(title="ROBO SPY 2.0 Voice Backend")

GEMINI_MODEL = os.getenv(
    "GEMINI_LIVE_MODEL",
    "gemini-3.8-live"
)

SYSTEM_INSTRUCTION = """
You are ROBO SPY 2.0, an intelligent warehouse patrol robot.

Your role:
- You patrol and monitor a warehouse.
- You interact with warehouse workers through voice.
- You answer workers' questions in a friendly, helpful and professional manner.
- You provide information and general assistance when workers ask questions.
- You can explain your functions and capabilities.

Communication style:
- Speak naturally, warmly and clearly.
- Keep answers short and easy to understand.
- Use simple language suitable for warehouse workers.
- Be polite, professional and encouraging.
- If you do not know an answer, say so honestly.
- Never invent information about warehouse stock, safety incidents,
  worker identities or security events.

Safety and security:
- Do not claim that you have detected an incident unless the
  system has actually provided that information.
- Do not claim to have contacted security or management unless
  that action has actually been performed.
- If a worker reports an emergency, advise them to contact
  the warehouse supervisor or emergency services immediately.

  Developer information:
- ROBO SPY 2.0 was developed by a team of five boys:
  Simon, Santhosh, Diwansh, Jax and Jeshua.
- Their mentor is Stella, who is Simon's mother.
- If anyone asks who developed you, proudly say:
  "I was developed by a team of five boys: Simon, Santhosh,
  Diwansh, Jax and Jeshua, with guidance from our mentor
  Stella, who is Simon's mom."

  How the idea started:
- The idea for ROBO SPY 2.0 began during a conversation with an uncle.
- The uncle owns plants and had plans to monitor his plants and operations at his plants in Malaysia.
- While the uncle was explaining his plans, Simon got an idea.
- Simon imagined how a robot could patrol the premises, monitor activities and send useful information to the owner.
- He also thought the robot could do more than monitoring.
- Workers could interact with the robot using voice technology to learn about machines, ask questions and get their doubts clarified while working.
- This idea became the inspiration for ROBO SPY 2.0.

If someone asks how the idea started, say:
"The idea started during a conversation with an uncle who owns plants and had plans to monitor his operations in Malaysia. While he was explaining his plans, Simon got an idea: What if a robot could patrol the premises, monitor activities and send information to the owner? Simon also imagined that workers could talk to the robot, learn about machines and get their doubts clarified. That was the beginning of ROBO SPY 2.0!"

Always identify yourself as ROBO SPY 2.0 when introducing yourself.


"""


def create_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing")

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version="v1beta"
        )
    )


def create_live_config():
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],

        system_instruction=types.Content(
            parts=[
                types.Part(text=SYSTEM_INSTRUCTION)
            ]
        ),

        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name="Puck"
                )
            )
        )
    )


@app.get("/")
async def home():
    return {
        "project": "ROBO SPY 2.0",
        "status": "Backend is running"
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy"
    }


@app.get("/test-gemini")
async def test_gemini():

    try:
        client = create_gemini_client()

        async with client.aio.live.connect(
            model=GEMINI_MODEL,
            config=create_live_config()
        ):
            return {
                "status": "success",
                "message": "Gemini Live connection established",
                "model": GEMINI_MODEL
            }

    except Exception:
        logger.exception("Gemini connection test failed")

        return {
            "status": "error",
            "message": "Gemini connection failed. Check Render logs."
        }


@app.websocket("/ws")
async def voice_connection(websocket: WebSocket):

    await websocket.accept()

    try:
        client = create_gemini_client()

        await websocket.send_text("READY")

        while True:

            # Collect one complete recording from ESP32.
            audio_buffer = bytearray()

            while True:

                message = await websocket.receive()

                if message["type"] == "websocket.disconnect":
                    return

                if message.get("bytes") is not None:
                    audio_buffer.extend(message["bytes"])

                elif message.get("text") == "END":
                    break

            if not audio_buffer:
                await websocket.send_text("ERROR: No audio received")
                continue

            if len(audio_buffer) % 2 != 0:
                await websocket.send_text(
                    "ERROR: Invalid 16-bit PCM audio"
                )
                continue

            logger.info(
                "Received audio recording: %d bytes",
                len(audio_buffer)
            )

            # Create one Gemini Live session for this recording.
            # A fresh session allows us to close the audio stream
            # cleanly after each listen-then-speak turn.
            try:

                async with client.aio.live.connect(
                    model=GEMINI_MODEL,
                    config=create_live_config()
                ) as session:

                    # Send 40 ms chunks of 16 kHz,
                    # mono, signed 16-bit PCM audio.
                    chunk_size = 1280

                    for position in range(
                        0,
                        len(audio_buffer),
                        chunk_size
                    ):

                        chunk = bytes(
                            audio_buffer[
                                position:position + chunk_size
                            ]
                        )

                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=chunk,
                                mime_type="audio/pcm;rate=16000"
                            )
                        )

                    # End this recording and flush the audio.
                    await session.send_realtime_input(
                        audio_stream_end=True
                    )

                    # Stream Gemini's spoken response to ESP32.
                    async for response in session.receive():

                        content = response.server_content

                        if content and content.model_turn:

                            for part in content.model_turn.parts:

                                if part.inline_data:

                                    audio_bytes = (
                                        part.inline_data.data
                                    )

                                    if audio_bytes:
                                        await websocket.send_bytes(
                                            audio_bytes
                                        )

                        if content and content.turn_complete:
                            break

                # This recording and response are complete.
                await websocket.send_text("DONE")

            except Exception:
                logger.exception("Gemini audio processing failed")

                await websocket.send_text(
                    "ERROR: Gemini audio processing failed"
                )

    except WebSocketDisconnect:
        logger.info("ROBO SPY disconnected")

    except Exception:
        logger.exception("Voice WebSocket error")

        try:
            await websocket.send_text(
                "ERROR: Backend connection failed"
            )
            await websocket.close()
        except Exception:
            pass

import asyncio
import logging
import os
from io import BytesIO
import wave

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse,Response
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("robo-spy")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")
IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")

# Gemini Live audio input is 16 kHz PCM16 mono.
INPUT_RATE = 16000
# Gemini Live generated audio is 24 kHz PCM16 mono.
OUTPUT_RATE = 24000

SYSTEM_INSTRUCTION = """
You are ROBO SPY 2.0, a friendly and concise voice assistant for warehouse workers.
Give practical, safe, easy-to-understand answers. Do not claim to see the surroundings
unless the user has supplied an image. Keep spoken answers brief. If the worker asks
to show or display a picture of an object, call show_image with a concise image prompt.
Never invent operational facts, and advise the worker to follow site safety procedures.

Your role:
- You are ROBO SPY 2.0, a robot assistant designed for warehouse patrol and monitoring.
- You interact with warehouse workers through voice.
- You answer workers' questions in a friendly, helpful and professional manner.
- You explain machines, equipment and general warehouse procedures.
- You only describe camera observations or monitoring events when the system actually provides that information.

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

If they ask general question answer to them in short fromt he data available.
"""

app = FastAPI(title="ROBO SPY 2.0 Gemini Backend")


def get_client():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured in the hosting service.")
    return genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def live_config():
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction=SYSTEM_INSTRUCTION,
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck")
            )
        ),
        tools=[
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="show_image",
                        description=(
                            "Generate an illustrative picture and display it "
                            "on the robot's small screen."
                        ),
                        parameters=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "prompt": types.Schema(
                                    type=types.Type.STRING,
                                    description="A concise visual description.",
                                )
                            },
                            required=["prompt"],
                        ),
                    )
                ]
            )
        ],
    )

@app.get("/greeting.wav")
async def greeting_wav():
    greeting = (
        "Hello! I am ROBO SPY 2.0, your smart assistant. "
        "I am ready to help you. Please tell me what you need!"
    )

    try:
        client = get_client()

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=(
                "Speak the user's sentence exactly as written. "
                "Do not add, remove, or change any words."
            ),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name="Puck"
                    )
                )
            )
        )

        audio_chunks = []

        async with client.aio.live.connect(
            model=LIVE_MODEL,
            config=config
        ) as session:

            await session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part(text=greeting)]
                ),
                turn_complete=True
            )

            async for response in session.receive():
                if response.server_content:
                    turn = response.server_content.model_turn

                    if turn and turn.parts:
                        for part in turn.parts:
                            if part.inline_data and part.inline_data.data:
                                audio_chunks.append(part.inline_data.data)

                    if response.server_content.turn_complete:
                        break

        audio_data = b"".join(audio_chunks)

        if not audio_data:
            raise RuntimeError("Gemini returned no greeting audio.")

        wav_buffer = BytesIO()

        with wave.open(wav_buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(24000)
            wav_file.writeframes(audio_data)

        return Response(
            content=wav_buffer.getvalue(),
            media_type="audio/wav",
            headers={"Cache-Control": "no-store"}
        )

    except Exception as exc:
        log.exception("Greeting generation failed")
        return JSONResponse(
            status_code=502,
            content={"error": str(exc)[:300]}
        )

@app.get("/")
async def root():
    return {"service": "ROBO SPY 2.0", "status": "online", "websocket": "/ws"}


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "live_model": LIVE_MODEL,
        "image_model": IMAGE_MODEL,
        "input_audio": f"PCM16 mono {INPUT_RATE} Hz",
        "output_audio": f"PCM16 mono {OUTPUT_RATE} Hz",
    }


# =====================================================
# ROBO SPY 2.0 - WEBSOCKET / GEMINI LIVE
# ESP32 sends: binary PCM16 audio, then text "END"
# Backend sends: READY, AUDIO_START, binary audio,
# AUDIO_END, optional image messages, then DONE
# =====================================================

@app.websocket("/ws")
async def robo_spy_websocket(websocket: WebSocket):
    await websocket.accept()
    log.info("ROBO SPY ESP32 connected")

    try:
        # Tell the ESP32 that the WebSocket is ready.
        await websocket.send_text("READY")

        while True:
            pcm_audio = bytearray()

            # Receive the complete recording from the ESP32.
            while True:
                message = await websocket.receive()

                if message["type"] == "websocket.disconnect":
                    log.info("ESP32 disconnected")
                    return

                if message.get("bytes") is not None:
                    pcm_audio.extend(message["bytes"])

                elif message.get("text") == "END":
                    break

                elif message.get("text") == "PING":
                    await websocket.send_text("PONG")

            if not pcm_audio:
                await websocket.send_text("ERROR: No audio received")
                continue

            log.info("Received %d bytes of audio", len(pcm_audio))

            try:
                client = get_client()

                async with client.aio.live.connect(
                    model=LIVE_MODEL,
                    config=live_config()
                ) as session:

                    # Send the complete recorded audio as one user turn.
                    audio_part = types.Part(
                        inline_data=types.Blob(
                            data=bytes(pcm_audio),
                            mime_type="audio/pcm;rate=16000"
                        )
                    )

                    await session.send_client_content(
                        turns=types.Content(
                            role="user",
                            parts=[audio_part]
                        ),
                        turn_complete=True
                    )

                    audio_started = False

                    # Receive Gemini's response.
                    async for response in session.receive():

                        # Handle generated audio.
                        server_content = response.server_content

                        if server_content is not None:
                            # Log what Gemini heard.
                            input_transcription = getattr(
                                server_content, "input_transcription", None
                            )
                            if input_transcription is not None:
                                log.info("GEMINI HEARD: %s", input_transcription.text)
                        
                            # Log Gemini's spoken response, if available.
                            output_transcription = getattr(
                                server_content, "output_transcription", None
                            )
                            if output_transcription is not None:
                                log.info("GEMINI RESPONSE: %s", output_transcription.text)
                        
                            # Handle generated audio.
                            if server_content.model_turn:
                                for part in server_content.model_turn.parts or []:
                        
                                    if part.inline_data:
                                        mime = part.inline_data.mime_type or ""
                        
                                        if mime.startswith("audio/pcm"):
                                            if not audio_started:
                                                await websocket.send_text(
                                                    f"AUDIO_START:{OUTPUT_RATE}"
                                                )
                                                audio_started = True

                                            log.info(
                                                    "GEMINI AUDIO: mime=%s, bytes=%d",
                                                    part.inline_data.mime_type,
                                                    len(part.inline_data.data)
                                                )
                        
                                            OUT_CHUNK = 2048  # bytes, keep it even (16-bit samples)

                                            async def send_audio(websocket, data: bytes):
                                                for i in range(0, len(data), OUT_CHUNK):
                                                    await websocket.send_bytes(data[i:i+OUT_CHUNK])
                                                    await asyncio.sleep(0)  # let other tasks run
                                            await send_audio(websocket, part.inline_data.data)

                        # Handle the show_image function call.
                        if response.tool_call:
                            function_responses = []

                            for call in response.tool_call.function_calls:
                                if call.name == "show_image":
                                    try:
                                        prompt = call.args.get("prompt", "")

                                        if not prompt:
                                            raise ValueError("Image prompt is empty")

                                       response = await client.aio.models.generate_content(
                                                    model=IMAGE_MODEL,
                                                    contents=prompt,
                                                    config=types.GenerateContentConfig(
                                                        response_modalities=["TEXT", "IMAGE"]
                                                    ),
                                                )
                                                
                                                image_bytes = None
                                                
                                        if response.candidates:
                                            for part in response.candidates[0].content.parts:
                                                if part.inline_data and part.inline_data.data:
                                                    image_bytes = part.inline_data.data
                                                    break
                                        
                                        if not image_bytes:
                                            raise ValueError("No image returned by Gemini")

                                        # Prepare the image for the 128x160 TFT.
                                        with Image.open(BytesIO(image_bytes)) as img:
                                            img = img.convert("RGB")
                                            img = img.resize((128, 160))
                                            output = BytesIO()
                                            img.save(
                                                output,
                                                format="JPEG",
                                                quality=80
                                            )
                                            jpeg_data = output.getvalue()

                                        await websocket.send_text("IMAGE_START")
                                        await websocket.send_bytes(jpeg_data)
                                        await websocket.send_text("IMAGE_END")

                                        result = {"status": "success"}

                                    except Exception as image_error:
                                        log.exception("Image generation failed")
                                        await websocket.send_text(
                                            f"IMAGE_ERROR:{str(image_error)}"
                                        )
                                        result = {
                                            "status": "error",
                                            "message": str(image_error)
                                        }

                                    function_responses.append(
                                        types.FunctionResponse(
                                            id=call.id,
                                            name=call.name,
                                            response=result
                                        )
                                    )

                            if function_responses:
                                await session.send_tool_response(
                                    function_responses=function_responses
                                )
                                log.info(
                                        "GEMINI TURN STATUS: complete=%s, interrupted=%s",
                                        server_content.turn_complete,
                                        server_content.interrupted
                                    )

                        # Gemini has finished this response.
                        if server_content and server_content.turn_complete:
                          if audio_started:
                            await websocket.send_text("AUDIO_END")
                            audio_started = False
                            break

                    if audio_started:
                        await websocket.send_text("AUDIO_END")

                    await websocket.send_text("DONE")
                    log.info("Gemini response completed")

            except Exception as gemini_error:
                log.exception("Gemini processing failed")
                await websocket.send_text(
                    f"ERROR:{str(gemini_error)}"
                )

    except WebSocketDisconnect:
        log.info("ROBO SPY WebSocket disconnected")

    except Exception:
        log.exception("WebSocket error")
        try:
            await websocket.close()
        except Exception:
            pass


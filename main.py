import asyncio
import logging
import os
from io import BytesIO

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("robo-spy")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")
IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "imagen-4.0-generate-001")

SYSTEM_INSTRUCTION = """
You are ROBO SPY 2.0, a friendly and concise voice assistant for warehouse workers.
Give practical, safe, easy-to-understand answers. Do not claim to see the surroundings
unless the user has supplied an image. Keep spoken answers brief. If the worker asks
to show or display a picture of an object, call show_image with a concise image prompt.
Never invent operational facts, and advise the worker to follow site safety procedures.
"""

SHOW_IMAGE_DECLARATION = {
    "name": "show_image",
    "description": "Generate an illustrative picture and display it on the robot's small screen.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "prompt": {
                "type": "STRING",
                "description": "A concise visual description of the requested illustration."
            }
        },
        "required": ["prompt"]
    }
}

app = FastAPI(title="ROBO SPY 2.0 Gemini Backend")


def get_client():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured in the hosting service.")
    return genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(api_version="v1beta"))


@app.get("/")
async def root():
    return {"service": "ROBO SPY 2.0", "status": "online", "websocket": "/ws"}


@app.get("/health")
async def health():
    return {"status": "healthy", "live_model": LIVE_MODEL}


@app.get("/test-gemini")
async def test_gemini():
    try:
        client = get_client()
        async with client.aio.live.connect(
            model=LIVE_MODEL,
            config=types.LiveConnectConfig(response_modalities=["AUDIO"])
        ):
            return {"status": "connected", "model": LIVE_MODEL}
    except Exception as exc:
        log.exception("Gemini connection test failed")
        return JSONResponse(status_code=502, content={"status": "error", "detail": str(exc)})


async def generate_and_send_image(websocket: WebSocket, client, prompt: str):
    """Generate a small JPEG and send it using IMAGE_START / binary / IMAGE_END."""
    try:
        result = await asyncio.to_thread(
            client.models.generate_images,
            model=IMAGE_MODEL,
            prompt=prompt,
            config=types.GenerateImagesConfig(number_of_images=1, aspect_ratio="3:4")
        )
        if not result.generated_images:
            raise RuntimeError("The image service returned no image.")
        image_bytes = result.generated_images[0].image.image_bytes
        if not image_bytes:
            raise RuntimeError("The image service returned empty image data.")

        # Fit the portrait illustration to the 128 x 160 TFT.
        im = Image.open(BytesIO(image_bytes)).convert("RGB")
        im.thumbnail((128, 160))
        canvas = Image.new("RGB", (128, 160), "black")
        canvas.paste(im, ((128 - im.width) // 2, (160 - im.height) // 2))
        out = BytesIO()
        canvas.save(out, format="JPEG", quality=78, optimize=True)
        jpeg = out.getvalue()

        await websocket.send_text("IMAGE_START")
        for offset in range(0, len(jpeg), 2048):
            await websocket.send_bytes(jpeg[offset:offset + 2048])
        await websocket.send_text("IMAGE_END")
        return {"ok": True, "message": "The requested illustration was sent to the robot screen."}
    except Exception as exc:
        log.exception("Image generation failed")
        await websocket.send_text("IMAGE_ERROR:" + str(exc)[:180])
        return {"ok": False, "message": "Image generation is unavailable right now. Continue with a spoken explanation."}


@app.websocket("/ws")
async def robot_socket(websocket: WebSocket):
    await websocket.accept()
    try:
        client = get_client()
    except Exception as exc:
        await websocket.send_text("ERROR:" + str(exc))
        await websocket.close()
        return

    await websocket.send_text("READY")
    try:
        while True:
            # The device sends one PCM16 mono utterance, then the text frame END.
            audio_parts = []
            while True:
                item = await websocket.receive()
                if item.get("type") == "websocket.disconnect":
                    return
                if item.get("text") is not None:
                    if item["text"] == "END":
                        break
                    if item["text"] == "PING":
                        await websocket.send_text("PONG")
                    continue
                if item.get("bytes"):
                    audio_parts.append(item["bytes"])

            audio_data = b"".join(audio_parts)
            if len(audio_data) < 3200:
                await websocket.send_text("ERROR:Audio was too short. Please try again.")
                continue

            config = types.LiveConnectConfig(
                response_modalities=["AUDIO"],
                system_instruction=SYSTEM_INSTRUCTION,
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Puck")
                    )
                ),
                tools=[types.Tool(function_declarations=[
                    types.FunctionDeclaration(
                        name="show_image",
                        description=SHOW_IMAGE_DECLARATION["description"],
                        parameters=types.Schema(
                            type=types.Type.OBJECT,
                            properties={"prompt": types.Schema(type=types.Type.STRING)},
                            required=["prompt"]
                        )
                    )
                ])]
            )

            try:
                async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
                    # Gemini Live input: 16 kHz, mono, signed 16-bit PCM.
                    for offset in range(0, len(audio_data), 4096):
                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=audio_data[offset:offset + 4096],
                                mime_type="audio/pcm;rate=16000"
                            )
                        )
                    await session.send_realtime_input(audio_stream_end=True)

                    got_response = False
                    async for response in session.receive():
                        if response.server_content:
                            turn = response.server_content.model_turn
                            if turn and turn.parts:
                                for part in turn.parts:
                                    if part.inline_data and part.inline_data.data:
                                        if not got_response:
                                            await websocket.send_text("AUDIO_START")
                                            got_response = True
                                        await websocket.send_bytes(part.inline_data.data)
                            if response.server_content.turn_complete:
                                break

                        if response.tool_call:
                            function_responses = []
                            for call in response.tool_call.function_calls:
                                if call.name == "show_image":
                                    prompt = (call.args or {}).get("prompt", "A clear educational illustration")
                                    tool_result = await generate_and_send_image(websocket, client, str(prompt))
                                    function_responses.append(
                                        types.FunctionResponse(
                                            id=call.id,
                                            name=call.name,
                                            response=tool_result
                                        )
                                    )
                            if function_responses:
                                await session.send_tool_response(function_responses=function_responses)

                    if got_response:
                        await websocket.send_text("AUDIO_END")
                    await websocket.send_text("DONE")
            except Exception as exc:
                log.exception("Gemini Live turn failed")
                await websocket.send_text("ERROR:" + str(exc)[:220])
    except WebSocketDisconnect:
        log.info("Robot disconnected")
    except Exception:
        log.exception("WebSocket handler failed")
        try:
            await websocket.send_text("ERROR:Backend connection error.")
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass

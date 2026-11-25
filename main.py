import asyncio
import logging
import os
from io import BytesIO

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("robo-spy")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")
IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "imagen-4.0-generate-001")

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


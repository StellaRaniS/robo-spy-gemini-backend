from fastapi import FastAPI, WebSocket, WebSocketDisconnect

app = FastAPI(title="ROBO SPY 2.0 Voice Backend")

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
async def websocket_test(websocket: WebSocket):
    await websocket.accept()

    try:
        while True:
            message = await websocket.receive_text()
            print(f"Received: {message}")

            await websocket.send_text(
                f"ROBO SPY received: {message}"
            )

    except WebSocketDisconnect:
        print("WebSocket client disconnected")

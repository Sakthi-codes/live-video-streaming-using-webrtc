from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.contrib.media import MediaRelay
from av import VideoFrame
from ultralytics import YOLO

app = FastAPI()

# Load YOLOv8 model
model = YOLO("best.pt")

# MediaRelay for one-to-many broadcast
relay = MediaRelay()
processed_track = None


@app.get("/")
async def producer_page():
    return FileResponse("producer.html")


@app.get("/viewer")
async def viewer_page():
    return FileResponse("viewer.html")


class VideoTransformTrack(VideoStreamTrack):
    """
    Receives producer video, runs YOLOv8 once,
    outputs processed frames.
    """
    def __init__(self, track):
        super().__init__()
        self.track = track

    async def recv(self):
        frame = await self.track.recv()
        img = frame.to_ndarray(format="bgr24")

        # YOLO inference
        results = model(img, conf=0.4)
        annotated = results[0].plot()

        new_frame = VideoFrame.from_ndarray(annotated, format="bgr24")
        new_frame.pts = frame.pts
        new_frame.time_base = frame.time_base
        return new_frame


# ---------------- PRODUCER ----------------
@app.post("/offer/producer")
async def offer_producer(sdp: dict):
    global processed_track

    pc = RTCPeerConnection()

    @pc.on("track")
    def on_track(track):
        global processed_track
        if track.kind == "video":
            print("🎥 Producer video received")

            # Run YOLO once
            transformed = VideoTransformTrack(track)

            # Relay processed stream
            processed_track = relay.subscribe(transformed)

            # 🔥 Send processed video back to producer
            pc.addTrack(processed_track)

    await pc.setRemoteDescription(
        RTCSessionDescription(sdp["sdp"], sdp["type"])
    )

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type
    }


# ---------------- VIEWER ----------------
@app.post("/offer/viewer")
async def offer_viewer(sdp: dict):
    if processed_track is None:
        return JSONResponse(
            status_code=400,
            content={"error": "Stream not ready. Start producer first."}
        )

    pc = RTCPeerConnection()
    pc.addTrack(processed_track)

    await pc.setRemoteDescription(
        RTCSessionDescription(sdp["sdp"], sdp["type"])
    )

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type
    }

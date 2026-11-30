from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import cv2, numpy as np, time, os, base64
from ultralytics import YOLO
from datetime import datetime

app = FastAPI()
os.makedirs("alerts", exist_ok=True)
app.mount("/alerts", StaticFiles(directory="alerts"), name="alerts")

model = YOLO("yolov8n.pt")
state = {"fps": 0.0, "people": 0, "alerts": 0, "status": "NORMAL", "snap": "", "logs": list(), "zone": 50, "night": 0, "last_save": 0.0}

def analyze_frame(frame):
    frame = cv2.resize(cv2.flip(frame, 1), (860, 480))
    if state.get("night") == 1:
        l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
        l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
        frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    h, w, _ = frame.shape
    x_left = int(w * (state.get("zone") / 100.0))
    poly = np.array(((x_left, 25), (w - 20, 25), (w - 20, h - 25), (x_left, h - 25)), np.int32)

    results = model.track(frame, classes=list((0, 2, 3, 5, 67)), conf=0.35, persist=True, verbose=False)
    intrusion, people = False, 0
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            if int(box.cls.item()) == 0:
                people += 1
            x1, y1, x2, y2 = map(int, box.xyxy.tolist().pop(0))
            lbl = model.names.get(int(box.cls.item()), "target")
            in_z = x2 > x_left + 15
            intrusion = intrusion or in_z
            col = (74, 74, 184) if in_z else (94, 122, 61)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
            cv2.putText(frame, f"{'ALERT' if in_z else 'NORMAL'} | {lbl.upper()}", (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

    status = "ALERT" if intrusion else ("CROWD" if people >= 3 else "NORMAL")
    ov = frame.copy()
    z_col = (74, 74, 184) if intrusion else (50, 125, 200)
    cv2.fillPoly(ov, list((poly,)), z_col)
    cv2.addWeighted(ov, 0.16, frame, 0.84, 0, frame)
    cv2.polylines(frame, list((poly,)), True, z_col, 3)
    cv2.putText(frame, "RESTRICTED CAMPUS ZONE", (x_left + 12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.58, z_col, 2)

    now = time.time()
    if (intrusion or people >= 3) and (now - state.get("last_save") > 2.5):
        ts = datetime.now().strftime("%H:%M:%S")
        sp = f"alerts/ev_{ts.replace(':', '-')}.jpg"
        cv2.imwrite(sp, frame)
        state.get("logs").insert(0, {"time": ts, "zone": "Main Gate", "event": status, "count": people})
        state.update({"alerts": state.get("alerts") + 1, "last_save": now, "snap": "/" + sp})

    state.update({"people": people, "status": status})
    return frame

def gen_frames():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    prev_t = time.time()
    while True:
        ret, raw = cap.read()
        if not ret:
            time.sleep(0.05)
            continue
        out = analyze_frame(raw)
        now = time.time()
        state.update({"fps": 1.0 / max(now - prev_t, 1e-5)})
        prev_t = now
        _, buf = cv2.imencode(".jpg", out)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

@app.get("/", response_class=HTMLResponse)
def home():
    return open("static/index.html", encoding="utf-8").read()

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/process_browser_frame")
async def process_browser_frame(req: Request):
    t0 = time.time()
    data = await req.json()
    img_b64 = data.get("image", "").split(",").pop(-1)
    arr = np.frombuffer(base64.b64decode(img_b64), np.uint8)
    raw = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    out = analyze_frame(raw)
    state.update({"fps": 1.0 / max(time.time() - t0, 1e-5)})
    _, buf = cv2.imencode(".jpg", out)
    return {"image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")}

@app.get("/telemetry")
def telemetry():
    return state

@app.post("/config")
def config(zone: int = None, night: int = None):
    if zone is not None:
        state.update({"zone": zone})
    if night is not None:
        state.update({"night": night})
    return {"ok": True}

@app.post("/clear")
def clear():
    state.update({"alerts": 0, "logs": list(), "snap": ""})
    return {"ok": True}
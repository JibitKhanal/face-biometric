"""
app.py — Flask Web Application
Full CRUD management UI + REST API + live camera feed
"""

import base64
import io
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from threading import Thread

import cv2
import numpy as np
from flask import (Flask, Response, jsonify, redirect, render_template,
                   request, send_from_directory, url_for)
from PIL import Image

import db_layer as db
from cloud_sync import CloudSync
from face_engine import FaceEngine, SAMPLES_DIR, SNAP_DIR

# ── Setup ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(BASE_DIR / "logs" / "app.log"),
    ]
)
log = logging.getLogger("App")

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
SNAP_DIR.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "logs").mkdir(exist_ok=True)

db.init_db()

app   = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.urandom(24)

engine = FaceEngine(confidence_threshold=float(db.get_setting("confidence_thresh", "80")))
syncer = CloudSync()

# ── Recognition event handler ──────────────────────────────────────────────

_last_logged: dict = {}   # person_id -> last log timestamp (cooldown)
COOLDOWN_SEC = 30

def on_recognition(results: list):
    """Called from camera thread for each frame with recognized faces."""
    for r in results:
        if not r["recognized"]:
            pid  = "unknown"
            name = "Unknown"
            emp  = ""
        else:
            pid  = r["person_id"]
            name = r["name"]
            emp  = r["employee_id"]

        now = time.time()
        if now - _last_logged.get(pid, 0) < COOLDOWN_SEC:
            continue
        _last_logged[pid] = now

        snap_path = ""
        if db.get_setting("snapshot_on_detect", "1") == "1" and engine.latest_frame is not None:
            snap_path = engine.save_snapshot(engine.latest_frame, name)

        log_id = db.log_attendance(
            person_id=r["person_id"] if r["recognized"] else None,
            person_name=name,
            employee_id=emp,
            event="DETECTED" if r["recognized"] else "UNKNOWN",
            confidence=r["confidence"],
            snapshot_path=snap_path,
        )

        entry = db.get_attendance_log(limit=1)
        if entry:
            syncer.send_event(entry[0])

engine.on_recognition = on_recognition


# ── Camera stream ──────────────────────────────────────────────────────────

def _gen_frames():
    while True:
        frame = engine.latest_frame
        if frame is None:
            # Send placeholder
            blank = np.zeros((480, 640, 3), np.uint8)
            cv2.putText(blank, "Camera offline — start service", (60, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 80), 2)
            frame = blank
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
               buf.tobytes() + b"\r\n")
        time.sleep(0.04)  # ~25fps cap


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    stats = {
        "total_persons":    len(db.get_all_persons()),
        "active_persons":   len(db.get_all_persons(active_only=True)),
        "today_attendance": len([a for a in db.get_attendance_log(limit=500)
                                  if a["created_at"][:10] == datetime.now().strftime("%Y-%m-%d")
                                  and a["event"] == "DETECTED"]),
        "engine_running":   engine.running,
        "engine_trained":   engine._trained,
        "fps":              round(engine.fps, 1),
    }
    recent = db.get_attendance_log(limit=10)
    return render_template("index.html", stats=stats, recent=recent)


# ── Video feed ─────────────────────────────────────────────────────────────

@app.route("/video_feed")
def video_feed():
    return Response(_gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ── Camera control ─────────────────────────────────────────────────────────

@app.route("/api/camera/start", methods=["POST"])
def camera_start():
    idx = int(request.json.get("index", -1))
    engine.start_camera(idx)
    syncer.start()
    return jsonify({"ok": True, "message": "Camera started"})

@app.route("/api/camera/stop", methods=["POST"])
def camera_stop():
    engine.stop_camera()
    return jsonify({"ok": True, "message": "Camera stopped"})

@app.route("/api/camera/list")
def camera_list():
    return jsonify(FaceEngine.list_cameras())

@app.route("/api/status")
def api_status():
    return jsonify({
        "running": engine.running,
        "trained": engine._trained,
        "fps":     round(engine.fps, 1),
        "faces":   len(engine.latest_faces),
        "recognized": sum(1 for r in engine.latest_faces if r.get("recognized")),
        "persons": len(db.get_all_persons(active_only=True)),
        "time":    datetime.now().strftime("%H:%M:%S"),
    })


# ── Persons CRUD ───────────────────────────────────────────────────────────

@app.route("/persons")
def persons_list():
    persons = db.get_all_persons()
    return render_template("persons.html", persons=persons)

@app.route("/persons/new", methods=["GET", "POST"])
def person_new():
    if request.method == "POST":
        pid = db.create_person(
            name=request.form["name"],
            employee_id=request.form.get("employee_id",""),
            department=request.form.get("department",""),
            role=request.form.get("role",""),
            email=request.form.get("email",""),
            phone=request.form.get("phone",""),
            notes=request.form.get("notes",""),
        )
        _handle_photo_upload(pid, request.files.getlist("photos"))
        _retrain_async()
        return redirect(url_for("person_detail", pid=pid))
    return render_template("person_form.html", person=None)

@app.route("/persons/<pid>")
def person_detail(pid):
    person  = db.get_person(pid)
    samples = db.get_face_samples(pid)
    logs    = db.get_attendance_log(limit=50, person_id=pid)
    return render_template("person_detail.html",
                           person=person, samples=samples, logs=logs)

@app.route("/persons/<pid>/edit", methods=["GET", "POST"])
def person_edit(pid):
    person = db.get_person(pid)
    if request.method == "POST":
        db.update_person(pid,
            name=request.form["name"],
            employee_id=request.form.get("employee_id",""),
            department=request.form.get("department",""),
            role=request.form.get("role",""),
            email=request.form.get("email",""),
            phone=request.form.get("phone",""),
            notes=request.form.get("notes",""),
            active=1 if request.form.get("active") else 0,
        )
        _handle_photo_upload(pid, request.files.getlist("photos"))
        _retrain_async()
        return redirect(url_for("person_detail", pid=pid))
    return render_template("person_form.html", person=person)

@app.route("/persons/<pid>/delete", methods=["POST"])
def person_delete(pid):
    img_paths = db.delete_person(pid)
    for p in img_paths:
        try:
            Path(p).unlink(missing_ok=True)
        except Exception:
            pass
    _retrain_async()
    return redirect(url_for("persons_list"))

@app.route("/persons/<pid>/toggle", methods=["POST"])
def person_toggle(pid):
    p = db.get_person(pid)
    db.update_person(pid, active=0 if p["active"] else 1)
    _retrain_async()
    return redirect(url_for("person_detail", pid=pid))


# ── Photo upload (bulk JPEG) ───────────────────────────────────────────────

@app.route("/api/persons/<pid>/upload_photos", methods=["POST"])
def upload_photos(pid):
    files = request.files.getlist("photos")
    count = _handle_photo_upload(pid, files)
    _retrain_async()
    return jsonify({"ok": True, "uploaded": count})

def _handle_photo_upload(pid: str, files) -> int:
    person = db.get_person(pid)
    if not person:
        return 0
    existing = db.get_face_samples(pid)
    label_index = len(db.get_all_persons(active_only=True))  # unique per person
    count = 0
    for f in files:
        if not f or not f.filename:
            continue
        ext = Path(f.filename).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            continue
        try:
            img    = Image.open(f.stream).convert("RGB")
            fname  = f"{pid}_{uuid.uuid4().hex[:8]}.jpg"
            fpath  = SAMPLES_DIR / fname
            img.save(str(fpath), "JPEG", quality=95)

            # Assign label = index of this person in sorted list
            persons = db.get_all_persons(active_only=True)
            idx = next((i for i, p in enumerate(persons) if p["id"] == pid), 0)
            db.add_face_sample(pid, str(fpath), idx)
            count += 1
        except Exception as e:
            log.warning(f"Photo upload error: {e}")
    return count

@app.route("/api/samples/<sample_id>/delete", methods=["POST"])
def delete_sample(sample_id):
    path = db.delete_face_sample(sample_id)
    if path:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception:
            pass
    _retrain_async()
    return jsonify({"ok": True})


# ── Train ──────────────────────────────────────────────────────────────────

@app.route("/api/train", methods=["POST"])
def train():
    samples = db.get_all_face_samples()
    if not samples:
        return jsonify({"ok": False, "message": "No face samples in database."})
    ok, msg = engine.train(samples)
    return jsonify({"ok": ok, "message": msg})

def _retrain_async():
    def _t():
        time.sleep(0.5)
        samples = db.get_all_face_samples()
        if samples:
            engine.train(samples)
    Thread(target=_t, daemon=True).start()


# ── Attendance log ─────────────────────────────────────────────────────────

@app.route("/attendance")
def attendance():
    page     = int(request.args.get("page", 1))
    per_page = 50
    pid      = request.args.get("person_id","") or None
    date_from= request.args.get("date_from","") or None
    date_to  = request.args.get("date_to","") or None
    logs     = db.get_attendance_log(limit=per_page*page+1, person_id=pid,
                                     date_from=date_from, date_to=date_to)
    persons  = db.get_all_persons()
    return render_template("attendance.html", logs=logs[:per_page*page],
                           persons=persons, page=page,
                           filters={"person_id": pid or "",
                                    "date_from": date_from or "",
                                    "date_to":   date_to or ""})

@app.route("/api/attendance/recent")
def attendance_recent():
    logs = db.get_attendance_log(limit=20)
    return jsonify(logs)

@app.route("/snapshots/<path:filename>")
def serve_snapshot(filename):
    return send_from_directory(SNAP_DIR, filename)

@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(SAMPLES_DIR, filename)


# ── Settings ───────────────────────────────────────────────────────────────

@app.route("/settings", methods=["GET", "POST"])
def settings():
    if request.method == "POST":
        for key in ["cloud_endpoint","cloud_api_key","cloud_port",
                    "confidence_thresh","snapshot_on_detect","sync_interval_sec"]:
            if key in request.form:
                db.set_setting(key, request.form[key])
        db.set_setting("cloud_enabled", "1" if request.form.get("cloud_enabled") else "0")
        engine.confidence_threshold = float(db.get_setting("confidence_thresh","80"))
    s = db.get_all_settings()
    return render_template("settings.html", settings=s)

@app.route("/api/cloud/test", methods=["POST"])
def cloud_test():
    result = CloudSync.test_connection()
    return jsonify(result)


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    syncer.start()
    log.info("Starting IR Attendance System on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)

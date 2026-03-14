# IR Face Attendance System

Full-featured, locally-run face recognition attendance system for Ubuntu/Debian.
Web UI on port 5000. Always-running background service. Cloud sync on detection.

---

## Quick Install

```bash
bash install.sh
# Open browser → http://localhost:5000
```

---

## Architecture

```
IR Camera
    │
    ▼
face_engine.py  ←── Pure numpy LBPH recognizer (no opencv-contrib needed)
    │               Haar cascade detection + CLAHE IR pre-processing
    │               ~3-8ms/frame, runs on 1 TOPS hardware
    ▼
app.py          ←── Flask web server (port 5000)
    │               MJPEG live video feed
    │               REST API for all operations
    │
    ├── db_layer.py      SQLite database (persons, samples, attendance, sync queue)
    ├── cloud_sync.py    HTTP POST + TCP socket to cloud server
    └── templates/       Full management web UI
```

---

## Features

### People Management (CRUD)
- Add / edit / delete / deactivate people
- Bulk JPEG upload (drag-and-drop, multi-select)
- View per-person attendance history
- Per-person photo gallery with individual delete

### Face Recognition
- **Local AI** — LBPH algorithm, pure numpy, no internet needed
- **IR optimised** — CLAHE contrast enhancement for infrared cameras
- Auto-selects IR camera (last detected device)
- Retrain automatically after any photo change
- Confidence threshold tunable in Settings

### Attendance Log
- Filter by person, date range
- Export to CSV
- Snapshot saved per detection (configurable)
- Cloud sync status per record

### Cloud Sync
- **HTTP POST** JSON to your server endpoint on each detection
- **TCP socket** signal to configurable port (for lightweight listeners)
- Retry queue — failed syncs retried up to 5 times
- Test connection button in Settings
- Configurable API key / Bearer token

### Always-running Service
- systemd service — starts on boot, restarts on crash
- journalctl logging
- Web UI always available at http://localhost:5000

---

## First-time Setup

1. Install: `bash install.sh`
2. Open `http://localhost:5000`
3. Go to **People → Add Person**
4. Fill in name, employee ID, upload 5–20 face photos
5. Click **Train Model** on the dashboard
6. Click **Start Engine** → detection begins immediately
7. *(Optional)* Go to **Settings** → configure cloud endpoint

---

## Cloud Server Payload

Your server receives a POST with this JSON body:

```json
{
  "event":       "DETECTED",
  "person_name": "John Smith",
  "employee_id": "EMP-001",
  "confidence":  0.87,
  "timestamp":   "2025-03-13T09:15:30.123",
  "device_id":   "reception-pc-01"
}
```

Minimal Flask receiver:
```python
from flask import Flask, request
app = Flask(__name__)

@app.route('/attendance', methods=['POST'])
def attend():
    data = request.json
    print(f"[ATTEND] {data['person_name']} | {data['timestamp']}")
    return {'ok': True}, 200

app.run(host='0.0.0.0', port=8080)
```

---

## File Structure

```
attendance-system/
├── app.py                   Flask application
├── face_engine.py           Detection + recognition engine
├── db_layer.py              SQLite data layer
├── cloud_sync.py            Cloud sync (HTTP + TCP)
├── install.sh               Ubuntu installer
├── attendance-system.service  systemd unit
├── config/settings.json     Config file
├── db/attendance.db         SQLite database (auto-created)
├── models/recognizer.pkl    Trained model (auto-created)
├── logs/app.log             Application log
├── snapshots/               Detection snapshots
├── static/uploads/          Face sample photos
└── templates/               Web UI HTML
```

---

## Tuning Recognition

| Setting | Effect |
|---|---|
| Confidence threshold (Settings page) | Lower (40-60) = stricter match, fewer false positives |
| Photos per person | 5 minimum, 10-15 = best accuracy |
| Photo variety | Angles, lighting, glasses on/off |

---

## Service Commands

```bash
sudo systemctl status  attendance-system
sudo systemctl restart attendance-system
sudo systemctl stop    attendance-system
journalctl -u attendance-system -f
```

---

## Requirements

- Python 3.8+
- opencv-python (NOT opencv-contrib — built-in only)
- numpy, Pillow, Flask, requests
- Any USB or built-in camera (IR cameras fully supported)
- 1 TOPS+ compute (Raspberry Pi 4, Intel N-series, etc.)

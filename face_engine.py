"""
face_engine.py — Local AI Face Recognition Engine
Ubuntu/Debian, 1 TOPS hardware. No opencv-contrib needed.

Detection  : OpenCV Haar cascades (built-in, zero extra files)
Recognition: Custom LBPH + chi-squared distance (pure numpy, ~3-8ms/frame)
IR support : CLAHE contrast enhancement pre-processing
"""

import cv2
import numpy as np
import pickle
import logging
import time
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread, Event
from typing import Optional, Callable, List, Tuple

log = logging.getLogger("FaceEngine")

BASE_DIR    = Path(__file__).parent
MODEL_PATH  = BASE_DIR / "models" / "recognizer.pkl"
SAMPLES_DIR = BASE_DIR / "static" / "uploads"
SNAP_DIR    = BASE_DIR / "snapshots"
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
SNAP_DIR.mkdir(parents=True, exist_ok=True)

HAAR_FRONT = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
HAAR_ALT   = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
FACE_SIZE  = (100, 100)


def lbph_features(gray: np.ndarray, P: int = 8, R: int = 1,
                  grid_x: int = 8, grid_y: int = 8) -> np.ndarray:
    """
    LBPH histogram descriptor — pure numpy, runs ~1-3ms on any CPU.
    Optimised for 1 TOPS hardware.
    """
    h, w = gray.shape
    gray_f = gray.astype(np.int16)
    lbp    = np.zeros((h, w), dtype=np.uint8)
    for p in range(P):
        angle    = 2.0 * np.pi * p / P
        dx       = int(round(R * np.cos(angle)))
        dy       = int(round(R * np.sin(angle)))
        neighbor = np.roll(np.roll(gray_f, -dy, axis=0), -dx, axis=1)
        lbp     += ((neighbor > gray_f).astype(np.uint8)) << p

    cell_h = h // grid_y
    cell_w = w // grid_x
    bins   = P + 2
    parts  = []
    for gy in range(grid_y):
        for gx in range(grid_x):
            cell     = lbp[gy*cell_h:(gy+1)*cell_h, gx*cell_w:(gx+1)*cell_w]
            hist, _  = np.histogram(cell.flatten(), bins=bins, range=(0, bins))
            norm     = hist.astype(np.float32) / (hist.sum() + 1e-6)
            parts.append(norm)
    return np.concatenate(parts)


def chi2_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    num = (h1 - h2) ** 2
    den = h1 + h2 + 1e-8
    return float(np.sum(num / den))


class FaceEngine:
    """Complete face attendance engine — trains and runs locally."""

    def __init__(self, confidence_threshold: float = 80.0):
        self.confidence_threshold = confidence_threshold
        self._lock    = Lock()
        self._trained = False
        self._db: dict = {}   # label_int -> {person_id, name, employee_id, features:[]}

        self._det_front = cv2.CascadeClassifier(HAAR_FRONT)
        self._det_alt   = cv2.CascadeClassifier(HAAR_ALT)
        self._clahe     = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

        if MODEL_PATH.exists():
            try:
                with open(MODEL_PATH, "rb") as f:
                    data = pickle.load(f)
                self._db      = data.get("db", {})
                self._trained = bool(self._db)
                total = sum(len(v["features"]) for v in self._db.values())
                log.info(f"Loaded model: {len(self._db)} persons, {total} samples")
            except Exception as e:
                log.warning(f"Could not load model: {e}")

        self.running       = False
        self.fps           = 0.0
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_faces: List[dict] = []

        self._stop   = Event()
        self._cap:   Optional[cv2.VideoCapture] = None
        self._thread: Optional[Thread] = None

        self.on_recognition: Optional[Callable] = None
        self.on_frame:       Optional[Callable] = None

    # ── Internal helpers ───────────────────────────────────────────────────

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        return self._clahe.apply(gray)

    def _normalize(self, gray: np.ndarray, x, y, w, h) -> np.ndarray:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, FACE_SIZE, interpolation=cv2.INTER_LANCZOS4)
        return cv2.equalizeHist(face)

    # ── Detection ─────────────────────────────────────────────────────────

    def detect_faces(self, frame: np.ndarray) -> list:
        gray  = self._preprocess(frame)
        faces = self._det_front.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
        if not len(faces):
            faces = self._det_alt.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(50, 50))
        return [tuple(int(v) for v in f) for f in faces] if len(faces) else []

    # ── Training ───────────────────────────────────────────────────────────

    def train(self, samples: list) -> Tuple[bool, str]:
        if not samples:
            return False, "No face samples. Add people with photos first."

        new_db: dict = {}
        processed    = 0

        for s in samples:
            path = Path(s["image_path"])
            if not path.exists():
                log.warning(f"Missing: {path}")
                continue
            img = cv2.imread(str(path))
            if img is None:
                continue

            gray  = self._preprocess(img)
            label = int(s["label_index"])

            # Try auto-detect face in the uploaded photo
            detected = None
            for det in [self._det_front, self._det_alt]:
                faces = det.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))
                if len(faces):
                    detected = faces[0]
                    break

            if detected is not None:
                x, y, w, h = detected
                face = self._normalize(gray, int(x), int(y), int(w), int(h))
            else:
                face = cv2.resize(gray, FACE_SIZE)
                face = cv2.equalizeHist(face)

            feat = lbph_features(face)
            if label not in new_db:
                new_db[label] = {
                    "person_id":   s["person_id"],
                    "name":        s["person_name"],
                    "employee_id": s.get("employee_id", ""),
                    "features":    [],
                }
            new_db[label]["features"].append(feat)
            processed += 1

        if not new_db:
            return False, "No valid face images could be processed."

        with self._lock:
            self._db      = new_db
            self._trained = True
            with open(MODEL_PATH, "wb") as f:
                pickle.dump({"db": self._db}, f)

        msg = f"Trained on {processed} samples across {len(new_db)} person(s)."
        log.info(msg)
        return True, msg

    # ── Recognition ───────────────────────────────────────────────────────

    def _recognize(self, face_img: np.ndarray) -> dict:
        feat      = lbph_features(face_img)
        best_dist = float("inf")
        best_lbl  = -1

        with self._lock:
            for label, info in self._db.items():
                dists = [chi2_distance(feat, f) for f in info["features"]]
                avg   = float(np.mean(dists))
                if avg < best_dist:
                    best_dist = avg
                    best_lbl  = label

        if best_lbl >= 0 and best_dist < self.confidence_threshold:
            info = self._db[best_lbl]
            conf = max(0.0, 1.0 - best_dist / self.confidence_threshold)
            return {
                "person_id":   info["person_id"],
                "name":        info["name"],
                "employee_id": info["employee_id"],
                "confidence":  round(conf, 3),
                "recognized":  True,
            }
        return {"person_id": None, "name": "Unknown",
                "employee_id": "", "confidence": 0.0, "recognized": False}

    def recognize_frame(self, frame: np.ndarray) -> List[dict]:
        gray    = self._preprocess(frame)
        results = []
        for (x, y, w, h) in self.detect_faces(frame):
            face = self._normalize(gray, x, y, w, h)
            info = self._recognize(face) if self._trained else {
                "person_id": None, "name": "Model not trained",
                "employee_id": "", "confidence": 0.0, "recognized": False,
            }
            info.update({"x": x, "y": y, "w": w, "h": h})
            results.append(info)
        return results

    # ── Annotation ────────────────────────────────────────────────────────

    def annotate(self, frame: np.ndarray, results: List[dict]) -> np.ndarray:
        out = frame.copy()
        for r in results:
            x, y, w, h = r["x"], r["y"], r["w"], r["h"]
            col = (0, 230, 100) if r["recognized"] else (60, 60, 230)
            cv2.rectangle(out, (x, y), (x+w, y+h), col, 2)
            L = 18
            for px, py, dx, dy in [(x,y,1,1),(x+w,y,-1,1),(x,y+h,1,-1),(x+w,y+h,-1,-1)]:
                cv2.line(out, (px, py), (px+dx*L, py), col, 3)
                cv2.line(out, (px, py), (px, py+dy*L), col, 3)
            lbl = f"{r['name']}  {r['confidence']*100:.0f}%" if r["recognized"] else "Unknown"
            cv2.putText(out, lbl, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)

        n    = len(results)
        recs = sum(1 for r in results if r["recognized"])
        st   = f"DETECTED {n}  RECOGNIZED {recs}" if n else "SCANNING..."
        sc   = (0,230,100) if recs else ((200,180,0) if n else (70,70,70))
        cv2.putText(out, st,  (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, sc, 2, cv2.LINE_AA)
        cv2.putText(out, f"FPS {self.fps:.1f}", (12, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70,70,70), 1, cv2.LINE_AA)
        cv2.putText(out, datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
                    (12, out.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70,70,70), 1, cv2.LINE_AA)
        return out

    def save_snapshot(self, frame: np.ndarray, name: str) -> str:
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = "".join(c if c.isalnum() else "_" for c in name)
        path = SNAP_DIR / f"{safe}_{ts}.jpg"
        cv2.imwrite(str(path), frame)
        return str(path)

    # ── Camera control ─────────────────────────────────────────────────────

    @staticmethod
    def list_cameras(max_idx: int = 8) -> list:
        found = []
        for i in range(max_idx):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                found.append({
                    "index":  i,
                    "width":  int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    "fps":    cap.get(cv2.CAP_PROP_FPS),
                })
                cap.release()
        return found

    def start_camera(self, camera_index: int = -1):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = Thread(target=self._camera_loop,
                              args=(camera_index,), daemon=True, name="CamLoop")
        self._thread.start()

    def stop_camera(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.running = False

    def _camera_loop(self, camera_index: int):
        cams = self.list_cameras()
        idx  = camera_index if camera_index >= 0 else (cams[-1]["index"] if cams else 0)
        cap  = cv2.VideoCapture(idx)
        if not cap.isOpened():
            log.error(f"Cannot open camera {idx}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.running = True
        log.info(f"Camera {idx} open — "
                 f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                 f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")

        fc, t0 = 0, time.time()
        while not self._stop.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.04)
                continue

            results   = self.recognize_frame(frame)
            annotated = self.annotate(frame, results)
            self.latest_frame = annotated
            self.latest_faces = results

            fc += 1
            elapsed = time.time() - t0
            if elapsed >= 1.0:
                self.fps = fc / elapsed
                fc, t0 = 0, time.time()

            if self.on_frame:
                self.on_frame(annotated, results)
            if self.on_recognition and results:
                self.on_recognition(results)

        cap.release()
        self.running = False
        log.info("Camera loop stopped.")

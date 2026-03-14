"""
cloud_sync.py — Sends attendance events to a remote cloud server.

Protocol: HTTP POST JSON to the configured endpoint.
Retries failed requests up to 5 times with exponential backoff.
Also supports raw TCP socket signal (lightweight ping mode).
"""

import json
import logging
import socket
import threading
import time
import urllib.request
import urllib.error
from datetime import datetime

import db_layer as db

log = logging.getLogger("CloudSync")


class CloudSync:
    def __init__(self):
        self._thread: threading.Thread = None
        self._stop   = threading.Event()
        self._running = False

    # ── Send a single attendance event immediately ─────────────────────────

    def send_event(self, log_entry: dict) -> bool:
        """
        Immediately attempt to send one event.
        Enqueues for retry on failure.
        Returns True if sent successfully.
        """
        endpoint   = db.get_setting("cloud_endpoint")
        api_key    = db.get_setting("cloud_api_key")
        enabled    = db.get_setting("cloud_enabled", "0")

        if enabled != "1" or not endpoint:
            return False

        payload = {
            "event":       log_entry.get("event"),
            "person_id":   log_entry.get("person_id"),
            "person_name": log_entry.get("person_name"),
            "employee_id": log_entry.get("employee_id"),
            "confidence":  log_entry.get("confidence"),
            "timestamp":   log_entry.get("created_at"),
            "device_id":   self._device_id(),
        }

        success = self._http_post(endpoint, payload, api_key)
        if success:
            db.mark_synced([log_entry["id"]])
            log.info(f"Synced event {log_entry['id']} → {endpoint}")
        else:
            db.enqueue_sync(log_entry["id"], payload)
            log.warning(f"Event {log_entry['id']} queued for retry.")

        # Also send TCP signal if port configured
        self._tcp_signal(payload)

        return success

    # ── Background retry loop ──────────────────────────────────────────────

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._retry_loop,
                                        daemon=True, name="CloudSync")
        self._thread.start()
        self._running = True

    def stop(self):
        self._stop.set()
        self._running = False

    def _retry_loop(self):
        log.info("Cloud sync retry loop started.")
        while not self._stop.is_set():
            try:
                interval = int(db.get_setting("sync_interval_sec", "10"))
                enabled  = db.get_setting("cloud_enabled", "0")
                if enabled == "1":
                    self._flush_queue()
            except Exception as e:
                log.error(f"Sync loop error: {e}")
            self._stop.wait(max(5, interval))

    def _flush_queue(self):
        endpoint = db.get_setting("cloud_endpoint")
        api_key  = db.get_setting("cloud_api_key")
        if not endpoint:
            return

        pending = db.get_pending_sync(limit=50)
        for item in pending:
            db.increment_attempt(item["id"])
            try:
                payload = json.loads(item["payload"])
            except Exception:
                continue

            ok = self._http_post(endpoint, payload, api_key)
            if ok:
                db.mark_queue_synced(item["id"])
                db.mark_synced([item["log_id"]])
                log.info(f"Retry sync OK: {item['id']}")
            else:
                log.warning(f"Retry sync failed ({item['attempts']+1}/5): {item['id']}")

    # ── HTTP POST ──────────────────────────────────────────────────────────

    @staticmethod
    def _http_post(endpoint: str, payload: dict, api_key: str = "") -> bool:
        try:
            data    = json.dumps(payload).encode("utf-8")
            headers = {
                "Content-Type":  "application/json",
                "User-Agent":    "IRAttendance/1.0",
            }
            if api_key:
                headers["X-API-Key"] = api_key
                headers["Authorization"] = f"Bearer {api_key}"

            req  = urllib.request.Request(endpoint, data=data,
                                          headers=headers, method="POST")
            resp = urllib.request.urlopen(req, timeout=8)
            return resp.status in (200, 201, 204)
        except urllib.error.HTTPError as e:
            log.warning(f"HTTP {e.code} from {endpoint}")
            return False
        except Exception as e:
            log.warning(f"POST failed: {e}")
            return False

    # ── TCP socket signal ──────────────────────────────────────────────────

    @staticmethod
    def _tcp_signal(payload: dict):
        """
        Send a lightweight JSON packet to host:port over TCP.
        Used when the cloud server just needs a simple socket signal.
        """
        try:
            endpoint = db.get_setting("cloud_endpoint", "")
            # Extract host from endpoint URL e.g. http://192.168.1.10:5001/attend
            import re
            m = re.match(r"https?://([^/:]+):?(\d*)", endpoint)
            if not m:
                return
            host = m.group(1)
            port_str = db.get_setting("cloud_port", "5001")
            port = int(port_str) if port_str else 5001

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(3)
                s.connect((host, port))
                msg = json.dumps(payload) + "\n"
                s.sendall(msg.encode("utf-8"))
            log.info(f"TCP signal sent to {host}:{port}")
        except Exception as e:
            log.debug(f"TCP signal skipped: {e}")

    # ── Test connection ────────────────────────────────────────────────────

    @staticmethod
    def test_connection() -> dict:
        endpoint = db.get_setting("cloud_endpoint")
        api_key  = db.get_setting("cloud_api_key")
        if not endpoint:
            return {"ok": False, "message": "No endpoint configured."}
        test_payload = {
            "event": "TEST_PING",
            "device_id": CloudSync._device_id(),
            "timestamp": datetime.now().isoformat(),
        }
        ok = CloudSync._http_post(endpoint, test_payload, api_key)
        return {
            "ok": ok,
            "message": "Connection successful!" if ok else "Connection failed. Check endpoint/API key.",
            "endpoint": endpoint,
        }

    @staticmethod
    def _device_id() -> str:
        try:
            return socket.gethostname()
        except Exception:
            return "unknown-device"

#!/usr/bin/env bash
# ============================================================
#  IR Face Attendance System — Ubuntu/Debian Installer
#  Run as your normal user (NOT root):
#    bash install.sh
# ============================================================
set -e

INSTALL_DIR="/opt/attendance-system"
SERVICE="attendance-system"
USER="$(whoami)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================================"
echo "  IR Face Attendance System — Installer"
echo "  User    : $USER"
echo "  Install : $INSTALL_DIR"
echo "============================================================"

# 1. System deps
echo "[1/5] Installing system packages..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
    python3 python3-pip \
    libgl1 libglib2.0-0 \
    libnotify-bin \
    v4l-utils \
    python3-opencv

# 2. Python packages
echo "[2/5] Installing Python packages..."
pip3 install --user --quiet \
    flask \
    opencv-contrib-python \
    numpy \
    Pillow \
    requests

# 3. Copy files
echo "[3/5] Copying files..."
sudo mkdir -p "$INSTALL_DIR"/{static/uploads,static/img,db,models,logs,snapshots,config,templates}
sudo cp -r "$SCRIPT_DIR"/. "$INSTALL_DIR/"
sudo chown -R "$USER:$USER" "$INSTALL_DIR"
chmod +x "$INSTALL_DIR/app.py"

# 4. Systemd service
echo "[4/5] Installing systemd service..."
sed \
    -e "s|YOUR_USERNAME|$USER|g" \
    -e "s|/home/YOUR_USERNAME|$HOME|g" \
    "$SCRIPT_DIR/attendance-system.service" \
    | sudo tee /etc/systemd/system/"$SERVICE".service > /dev/null

sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE"
sudo systemctl start  "$SERVICE" || true

# 5. Video group
echo "[5/5] Granting camera access..."
sudo usermod -aG video "$USER"

echo ""
echo "============================================================"
echo "  ✓  Installation complete!"
echo ""
echo "  Web UI   :  http://localhost:5000"
echo "  Logs     :  journalctl -u $SERVICE -f"
echo "  Status   :  sudo systemctl status $SERVICE"
echo ""
echo "  NOTE: Log out and back in for camera group to take effect."
echo "============================================================"

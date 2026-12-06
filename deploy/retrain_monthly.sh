#!/usr/bin/env bash
# Script cron bulanan: latih -> validasi -> atomic replace -> restart terkontrol.
# Jika validasi gagal, train_ai.py keluar dengan kode != 0 dan service TIDAK direstart.
set -euo pipefail

APP_DIR="/var/www/naichi-ai"
cd "$APP_DIR"

"$APP_DIR/venv/bin/python" train_ai.py \
  --feedback-csv "$APP_DIR/data/feedback_admin.csv" \
  --pos-daily-csv "$APP_DIR/data/pos_daily_live.csv"

# Hanya dijalankan jika train_ai.py LOLOS validation gate (exit code 0)
sudo systemctl restart naichi-ai.service
echo "[$(date -Iseconds)] Naichi AI retrained, validated, and restarted successfully."

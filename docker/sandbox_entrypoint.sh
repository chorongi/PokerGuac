#!/usr/bin/env bash
set -euo pipefail

export DISPLAY=:99
SOCKET_DIR="${POKERGUAC_SANDBOX_SOCKET_DIR:-/run/pokerguac}"
SOCKET_PATH="${POKERGUAC_SANDBOX_SOCKET_PATH:-${SOCKET_DIR}/sandbox.sock}"

# Clean up stale Xvfb lock/socket from previous container restarts
rm -f /tmp/.X99-lock /tmp/.X11-unix/X99
mkdir -p /tmp/.X11-unix
chmod 1777 /tmp/.X11-unix

Xvfb :99 -screen 0 1280x800x24 -ac -nolisten tcp &
XVFB_PID=$!

for _ in $(seq 1 50); do
  if [ -S /tmp/.X11-unix/X99 ]; then
    break
  fi
  sleep 0.1
done

if [ ! -S /tmp/.X11-unix/X99 ]; then
  echo "ERROR: Xvfb failed to start on DISPLAY=:99" >&2
  exit 1
fi

mkdir -p "${SOCKET_DIR}"
chmod 0777 "${SOCKET_DIR}" || true
rm -f "${SOCKET_PATH}"

# Ensure newly bound UDS is world-accessible immediately and explicitly chmod 0666 once bound
umask 0000
uvicorn sandbox_daemon:app --uds "${SOCKET_PATH}" &
UVICORN_PID=$!

cleanup() {
  kill -TERM "${UVICORN_PID}" "${XVFB_PID}" 2>/dev/null || true
  wait "${UVICORN_PID}" 2>/dev/null || true
  rm -f "${SOCKET_PATH}"
}
trap cleanup TERM INT

for _ in $(seq 1 150); do
  if [ -S "${SOCKET_PATH}" ]; then
    chmod 0666 "${SOCKET_PATH}"
    break
  fi
  if ! kill -0 "${UVICORN_PID}" 2>/dev/null; then
    break
  fi
  sleep 0.1
done

wait "${UVICORN_PID}"

"""Verify Ctrl+C (shutdown) exits despite browser connections held open:
a stalled range-request client (paused <audio> on mix.wav) + an idle keep-alive.
Without timeout_graceful_shutdown, uvicorn's drain waits on these forever.
"""
import socket
import sys
import threading
import time

sys.path.insert(0, "src")
import uvicorn

from anim_director.webapp import app

JOB = sys.argv[1] if len(sys.argv) > 1 else "79bde3184d"
PORT = 8798
GRACE = 5

config = uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="info",
                        timeout_keep_alive=5, timeout_graceful_shutdown=GRACE)
server = uvicorn.Server(config)
th = threading.Thread(target=server.run, daemon=True)
th.start()
for _ in range(100):
    if server.started:
        break
    time.sleep(0.1)

# stalled client: range request for the whole file, reads nothing (paused audio)
stall = socket.socket()
stall.connect(("127.0.0.1", PORT))
stall.send(f"GET /jobs/{JOB}/artifact/mix HTTP/1.1\r\nHost: x\r\n"
           f"Range: bytes=0-999999999\r\n\r\n".encode())
# idle keep-alive: completed request, connection left open
idle = socket.socket()
idle.connect(("127.0.0.1", PORT))
idle.send(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
time.sleep(1.5)
idle.send(b"GET /health HTTP/1.1\r\nHost: x\r\n")  # pipeline a second request, keep open

time.sleep(1.0)
print(f"--- triggering shutdown with 2 browser-style connections open ---",
      flush=True)
t0 = time.time()
server.should_exit = True
th.join(timeout=60)
dt = time.time() - t0
if th.is_alive():
    print(f"HANG: server still running after 60s (this is the bug)")
    sys.exit(1)
print(f"OK: server exited in {dt:.1f}s (grace={GRACE}s)")
stall.close(); idle.close()

import subprocess
import sys
import socket
import os


def find_free_port(start_port=8501, max_tries=20):
    port = start_port
    for _ in range(max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
        port += 1
    raise RuntimeError("No free port found in the scan range.")

def main():
    port = find_free_port(start_port=8501)
    print(f"Starting frontend on http://localhost:{port}")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "frontend_app.py",
        "--server.headless",
        "true",
        "--server.port",
        str(port),
    ]
    env = os.environ.copy()
    env.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

    result = subprocess.run(cmd, env=env)
    if result.returncode not in (0,):
        print(f"Frontend exited with code {result.returncode}")

if __name__ == "__main__":
    main()

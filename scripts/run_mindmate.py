"""Run the MindMate Next.js + FastAPI stack locally.

The Python API owns safety, providers, retrieval and local storage. Next.js owns
the browser UI, and the dedicated FastAPI media transport owns Video Chat.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import webbrowser
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--api-port', type=int, default=8000)
    parser.add_argument('--web-port', type=int, default=3000)
    parser.add_argument('--video-port', type=int, default=8503)
    args=parser.parse_args()
    frontend = ROOT / 'frontend'
    npm = 'npm.cmd' if os.name == 'nt' else 'npm'
    node_modules = frontend / 'node_modules'
    if not node_modules.exists():
        print('Install the web dependencies first: npm install --prefix frontend', file=sys.stderr)
        return 2
    env = {**os.environ, 'MINDMATE_WEB_ORIGIN': f'http://127.0.0.1:{args.web_port}', 'MINDMATE_VIDEO_PORT': str(args.video_port)}
    commands = [
        [sys.executable, '-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', str(args.api_port)],
        [sys.executable, '-m', 'uvicorn', 'backend.video_server:app', '--host', '127.0.0.1', '--port', str(args.video_port)],
        [npm, 'run', 'dev', '--', '-p', str(args.web_port)],
    ]
    children = [
        subprocess.Popen(command, cwd=ROOT if index < 2 else frontend, env=env)
        for index, command in enumerate(commands)
    ]
    print(f'MindMate API: http://127.0.0.1:{args.api_port}', flush=True)
    print(f'MindMate web: http://127.0.0.1:{args.web_port}', flush=True)
    print(f'MindMate video transport: http://127.0.0.1:{args.video_port}', flush=True)
    if not args.no_browser:
        time.sleep(1.5)
        webbrowser.open(f'http://127.0.0.1:{args.web_port}')
    try:return children[-1].wait()
    except KeyboardInterrupt:
        return 0
    finally:
        for child in children:
            terminate = getattr(child, 'terminate', None)
            if callable(terminate):
                try:
                    terminate()
                except OSError:
                    pass
        for child in children:
            try:
                try:
                    child.wait(10)
                except TypeError:
                    child.wait()
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__=='__main__':raise SystemExit(main())

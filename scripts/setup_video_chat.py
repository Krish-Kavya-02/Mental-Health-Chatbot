"""Explicit setup only: local video model downloads never happen during a call.

Run: python scripts/setup_video_chat.py --download
Optional: --ollama (pulls phi3:3.8b through an already-installed loopback Ollama).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import urllib.request
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models' / 'video-chat'


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 1000:
        print('Present:', target.relative_to(ROOT), flush=True)
        return
    temp = target.with_suffix(target.suffix + '.download')
    print('Downloading:', target.relative_to(ROOT), flush=True)
    try:
        with urllib.request.urlopen(url, timeout=90) as response, temp.open('wb') as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def install_ollama() -> None:
    """Pinned official Windows CPU runtime, installed only inside this repo."""
    if os.name != 'nt':
        raise SystemExit('Automatic portable installation is Windows-only; install the official local runtime on this OS.')
    target = ROOT / 'tools' / 'ollama'
    executable = target / 'ollama.exe'
    if not executable.exists():
        archive = ROOT / 'models' / 'downloads' / 'ollama-windows-amd64.zip'
        download('https://github.com/ollama/ollama/releases/download/v0.40.6/ollama-windows-amd64.zip', archive)
        digest = hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest()
        if digest != 'e359637575302f288d76c0007c408a4be9c7376d59c4f28684d63b232a44b427':
            raise SystemExit('Official runtime digest mismatch; refusing extraction.')
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as source:
            for item in source.infolist():
                name = item.filename.replace('\\\\', '/')
                if any(part in name.lower() for part in ('cuda', 'rocm', 'vulkan', 'mlx')):
                    continue
                dest = (target / name).resolve()
                if target.resolve() not in dest.parents:
                    raise SystemExit('Unsafe archive path')
                source.extract(item, target)
        print('Portable CPU runtime installed inside tools/ollama.', flush=True)
    env = {**os.environ, 'OLLAMA_HOST': '127.0.0.1:11434', 'OLLAMA_MODELS': str(ROOT / 'models' / 'ollama'), 'OLLAMA_NUM_PARALLEL': '1', 'OLLAMA_MAX_LOADED_MODELS': '1', 'OLLAMA_NO_CLOUD': '1', 'OLLAMA_DEBUG': 'false'}
    import httpx
    with httpx.Client(trust_env=False, timeout=2) as client:
        try:
            client.get('http://127.0.0.1:11434/api/tags').raise_for_status()
        except Exception:
            log = (ROOT / 'docs' / 'video-chat' / 'ollama-runtime.log').open('ab')
            subprocess.Popen([str(executable), 'serve'], env=env, cwd=ROOT, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
            for _ in range(60):
                time.sleep(1)
                try:
                    client.get('http://127.0.0.1:11434/api/tags').raise_for_status()
                    break
                except Exception:
                    continue
            else:
                raise SystemExit('Portable runtime did not become healthy; local support mode remains available.')
    print('Pulling local phi3:3.8b (setup-time download only).', flush=True)
    subprocess.run([str(executable), 'pull', 'phi3:3.8b'], check=True, env=env, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', required=True, help='Explicitly authorize setup-time model downloads')
    parser.add_argument('--ollama', action='store_true')
    parser.add_argument('--install-ollama', action='store_true', help='Explicitly download the pinned portable Windows runtime and Phi-3 model into this repository')
    args = parser.parse_args()
    # Direct HTTPS artifact downloads: no API-token lookup or implicit runtime fetch.
    # Speech recognition is Groq-only; never fetch local Whisper weights.
    voice = 'en_US-lessac-medium'
    base = 'https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/'
    for name in (voice + '.onnx', voice + '.onnx.json', 'MODEL_CARD'):
        download(base + name, MODELS / 'piper' / name)
    download('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task', MODELS / 'face_landmarker.task')
    manifest = {}
    for path in MODELS.rglob('*'):
        if path.is_file() and path.name != 'download-manifest.json':
            manifest[str(path.relative_to(MODELS))] = {'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (MODELS / 'download-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if args.install_ollama:
        install_ollama()
    elif args.ollama:
        import shutil
        executable = shutil.which('ollama') or str(ROOT / 'tools' / 'ollama' / 'ollama.exe')
        if not Path(executable).is_file():
            raise SystemExit('Ollama is not installed. Install the official local runtime, then rerun with --ollama. Video remains usable in clearly labelled local support mode.')
        subprocess.run([executable, 'pull', 'phi3:3.8b'], check=True, env={**os.environ, 'OLLAMA_HOST': '127.0.0.1:11434'})
    print('Local voice/vision models ready. Speech-to-text requires a Groq key and separate voice consent; no local Whisper model is installed.', flush=True)


if __name__ == '__main__':
    main()

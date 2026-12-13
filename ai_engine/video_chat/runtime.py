"""Start an already-installed, repository-local CPU runtime. Never download."""
from __future__ import annotations
import os
import subprocess
import time
from pathlib import Path
import httpx
from .config import ROOT


def ensure_local_runtime() -> bool:
    url='http://127.0.0.1:11434/api/tags'
    with httpx.Client(timeout=.7,trust_env=False,follow_redirects=False) as client:
        try:
            response=client.get(url)
            return response.is_success
        except httpx.HTTPError:
            pass
        executable=ROOT/'tools'/'ollama'/'ollama.exe'
        manifest=ROOT/'models'/'ollama'/'manifests'/'registry.ollama.ai'/'library'/'phi3'/'3.8b'
        if not executable.is_file() or not manifest.is_file():
            return False
        env={**os.environ,'OLLAMA_HOST':'127.0.0.1:11434','OLLAMA_MODELS':str(ROOT/'models'/'ollama'),'OLLAMA_NUM_PARALLEL':'1','OLLAMA_MAX_LOADED_MODELS':'1','OLLAMA_NO_CLOUD':'1','OLLAMA_DEBUG':'false'}
        subprocess.Popen([str(executable),'serve'],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        for _ in range(30):
            time.sleep(.1)
            try:
                if client.get(url).is_success:return True
            except httpx.HTTPError:pass
    return False

"use client";

import { useEffect, useState } from "react";

const VIDEO_BASE = process.env.NEXT_PUBLIC_VIDEO_URL || "http://127.0.0.1:8503";

export default function VideoPage() {
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    fetch(`${VIDEO_BASE}/session`, { method: "POST" })
      .then(async (response) => { const data = await response.json(); if (!response.ok) throw new Error(data.detail || "The private Video Chat service could not start."); return data as { id: string; cap: string }; })
      .then((data) => active && setUrl(`${VIDEO_BASE}/ui?session_id=${encodeURIComponent(data.id)}#cap=${encodeURIComponent(data.cap)}`))
      .catch((reason: Error) => active && setError(reason.message));
    return () => { active = false; };
  }, []);

  if (error) return <main className="video-error"><div className="video-error-card"><h1>Video Chat is unavailable.</h1><p>{error}</p><p className="small">Start the FastAPI media service with <code>python -m uvicorn backend.video_server:app --host 127.0.0.1 --port 8503</code>.</p></div></main>;
  if (!url) return <main className="video-loading"><div className="video-loading-card"><h1>Opening your private Video Chat…</h1><p>Camera and microphone stay off while the session is prepared.</p></div></main>;
  return <main className="video-page"><h1 className="sr-only">Video Chat</h1><div className="video-stage"><iframe src={url} title="MindMate Video Chat" allow="camera; microphone; fullscreen" /></div></main>;
}

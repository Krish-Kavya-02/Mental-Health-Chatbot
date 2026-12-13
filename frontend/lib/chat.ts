import { API_BASE } from "./api";
import type { Consent, Message } from "./api";

export type Provider = { state: string; label: string; selected?: string; connected?: boolean };
export type Bootstrap = { session_id: string; messages: Message[]; provider: Provider; consent: Consent; crisis: boolean };
export type ChatEvent = { event: "delta" | "complete" | "cancelled" | "error" | "done"; messages?: Message[]; text?: string; reply?: string; provider?: string; crisis?: boolean; error?: string };
export type TurnInput = { session_id: string; message: string; retry?: boolean; attachment_text?: string; attachment_name?: string; attachment_acknowledged?: boolean; voice_confidence?: number | null };
export type DictationResult = { available: boolean; text: string; confidence?: number | null; backend?: string; message?: string };
export type Recorder = { start: () => Promise<void>; stop: () => Promise<Blob | null>; cancel: () => void };

export function createRecorder(onError: (message: string) => void): Recorder {
  let stream: MediaStream | null = null;
  let recorder: MediaRecorder | null = null;
  let resolve: ((value: Blob | null) => void) | undefined;
  let chunks: Blob[] = [];
  let cancelled = false;
  let destroyed = false;
  const cleanup = () => {
    stream?.getTracks().forEach((track) => track.stop());
    stream = null;
    if (destroyed && resolve) { resolve(null); resolve = undefined; }
  };
  return {
    async start() {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) throw new Error("This browser does not support microphone recording. You can keep typing instead.");
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const type = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"].find((mime) => MediaRecorder.isTypeSupported(mime));
      recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
      cancelled = false; destroyed = false; chunks = [];
      recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
      recorder.onerror = () => { onError("The microphone recording failed. You can try again or keep typing."); cleanup(); resolve?.(null); };
      recorder.onstop = () => { destroyed = true; cleanup(); };
      recorder.start();
    },
    stop() {
      return new Promise((finished) => {
        resolve = finished;
        if (!recorder) finished(null);
        else if (recorder.state === "inactive") finished(cancelled ? null : new Blob(chunks, { type: recorder.mimeType }));
        else recorder.stop();
      });
    },
    cancel() { cancelled = true; destroyed = true; if (recorder && recorder.state !== "inactive") recorder.stop(); cleanup(); },
  };
}

export async function sendTranscription(blob: Blob, permissionStamp: string, signal: AbortSignal): Promise<DictationResult> {
  if (blob.size > 10 * 1024 * 1024) throw new Error("The recording is larger than 10 MB. Try a shorter message.");
  const form = new FormData();
  form.append("file", blob, `dictation.${blob.type.includes("mp4") ? "m4a" : "webm"}`);
  const response = await fetch(`${API_BASE}/api/chat/dictate?permission_stamp=${encodeURIComponent(permissionStamp)}`, { method: "POST", body: form, signal });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || "Dictation is unavailable. You can keep typing instead.");
  if (!data.text) throw new Error(data.message || "I did not catch clear words. Try again or type instead.");
  return data;
}

export async function streamTurn(body: TurnInput, signal: AbortSignal, onEvent: (event: ChatEvent) => void) {
  const response = await fetch(`${API_BASE}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || "Chat is unavailable. Is the FastAPI backend running?");
  }
  if (!response.body) throw new Error("This browser cannot read streamed replies. Please reload and try again.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let remaining = "";
  function process(block: string) {
    const data = block.split(/\r?\n/).filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trim()).join("\n");
    if (data) onEvent(JSON.parse(data) as ChatEvent);
  }
  while (true) {
    const { done, value } = await reader.read();
    remaining += decoder.decode(value, { stream: !done });
    const pieces = remaining.split(/\r?\n\r?\n/);
    remaining = pieces.pop() || "";
    pieces.forEach(process);
    if (done) break;
  }
  if (remaining.trim()) process(remaining);
}

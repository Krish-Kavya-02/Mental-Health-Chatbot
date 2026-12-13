export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export type Message = {
  role: "user" | "assistant";
  content: string;
  time?: string;
  welcome?: string;
  cancelled?: string;
};

export type Note = {
  id: number;
  title: string;
  body: string;
  created_at: string;
  updated_at: string;
};

export type Consent = {
  user_id: string;
  retrieval: boolean;
  twin_context: boolean;
  twin_learning: boolean;
  cloud_ai: boolean;
  voice_groq: boolean;
  save_history: boolean;
  attachments: boolean;
  notes: boolean;
  updated_at: string;
};

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    cache: "no-store",
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "MindMate is temporarily unavailable.");
  return payload as T;
}

export function timeLabel(value?: string) {
  return value || new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

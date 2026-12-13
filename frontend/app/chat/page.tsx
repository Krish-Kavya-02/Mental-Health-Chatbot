"use client";

import { ChangeEvent, FormEvent, KeyboardEvent, useCallback, useEffect, useRef, useState } from "react";
import { Shell, Notice } from "../shell";
import { Icon } from "../../lib/icons";
import { api, API_BASE, Consent, Message, Note, timeLabel } from "../../lib/api";
import { Bootstrap, createRecorder, Recorder, streamTurn, sendTranscription } from "../../lib/chat";

type Attachment = { name: string; text: string; truncated?: boolean; byte_count: number };
type Phase = "idle" | "recording" | "transcribing" | "sending";
const suggestions = ["Help me unwind", "Sort through my thoughts", "Try a grounding exercise"];

export default function ChatPage() {
  const session = useRef("");
  const streamController = useRef<AbortController | null>(null);
  const voiceController = useRef<AbortController | null>(null);
  const recorder = useRef<Recorder | null>(null);
  const started = useRef(false);
  const leaving = useRef(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [provider, setProvider] = useState({ state: "disconnected", label: "AI not connected" });
  const [consent, setConsent] = useState<Consent | null>(null);
  const [sessionId, setSessionId] = useState("");
  const [draft, setDraft] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [stream, setStream] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [crisis, setCrisis] = useState(false);
  const [attachment, setAttachment] = useState<Attachment | null>(null);
  const [attachmentAck, setAttachmentAck] = useState(false);
  const [notes, setNotes] = useState<Note[]>([]);
  const [noteTitle, setNoteTitle] = useState("");
  const [noteBody, setNoteBody] = useState("");
  const [savingNote, setSavingNote] = useState(false);
  const [notesOpen, setNotesOpen] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const thread = useRef<HTMLDivElement>(null);
  const busy = phase === "sending" || phase === "transcribing";
  const busyRef = useRef<Set<AbortController>>(new Set());

  useEffect(() => { session.current = sessionId; }, [sessionId]);
  useEffect(() => { thread.current?.scrollTo({ top: thread.current.scrollHeight, behavior: "smooth" }); }, [messages, stream, phase]);
  useEffect(() => {
    let active = true;
    const query = new URLSearchParams(window.location.search);
    const existingSession = query.get("session_id");
    const fixture = query.has("fixture") ? "?fixture=reference" : "";
    const params = new URLSearchParams();
    if (existingSession) params.set("session_id", existingSession);
    api<Bootstrap>(`/api/chat/bootstrap${existingSession ? `?${params.toString()}` : fixture}`).then((bootstrap) => {
      if (!active) return;
      setSessionId(bootstrap.session_id); session.current = bootstrap.session_id;
      setMessages(bootstrap.messages); setProvider(bootstrap.provider); setConsent(bootstrap.consent); setCrisis(bootstrap.crisis);
      started.current = true;
      const next = new URLSearchParams(query);
      next.set("session_id", bootstrap.session_id); next.delete("fixture");
      window.history.replaceState(null, "", `/chat?${next.toString()}`);
    }).catch((reason: Error) => active && setError(reason.message));
    return () => { active = false; };
  }, []);

  const loadNotes = useCallback(async () => { try { setNotes((await api<{ notes: Note[] }>("/api/notes")).notes); } catch { /* Optional local feature. */ } }, []);
  useEffect(() => { void loadNotes(); }, [loadNotes]);
  useEffect(() => {
    const beforeUnload = () => { streamController.current?.abort(); voiceController.current?.abort(); recorder.current?.cancel(); if (session.current) fetch(`${API_BASE}/api/chat/cancel`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: session.current }), keepalive: true }).catch(() => {}); };
    window.addEventListener("beforeunload", beforeUnload);
    return () => { leaving.current = true; beforeUnload(); window.removeEventListener("beforeunload", beforeUnload); };
  }, []);

  async function sendMessage(message: string, opts: FormEvent | { retry?: boolean; voiceConfidence?: number | null } = {}) {
    if (opts instanceof Event) opts.preventDefault();
    const text = message.trim();
    if ((!text && !("retry" in opts)) || !session.current || busyRef.current.size) return;
    if (!("retry" in opts)) setDraft("");
    if (attachment && !attachmentAck) { setError("Please acknowledge the attachment before sending it."); return; }
    setError(""); setNotice(""); setPhase("sending"); setStream("");
    const controller = new AbortController();
    streamController.current = controller;
    busyRef.current.add(controller);
    try {
      await streamTurn({ session_id: session.current, message: text, retry: "retry" in opts && opts.retry, attachment_text: attachment?.text, attachment_name: attachment?.name, attachment_acknowledged: attachmentAck, voice_confidence: "voiceConfidence" in opts ? opts.voiceConfidence : undefined }, controller.signal, (event) => {
        if (event.messages) setMessages(event.messages);
        if (event.event === "delta") setStream((old) => old ? `${old} ${event.text}` : event.text || "");
        if (event.event === "complete" || event.event === "cancelled") {
          setStream(""); setCrisis(Boolean(event.crisis));
          if (event.provider && provider.state === "cloud") setProvider((old) => ({ ...old, label: event.provider === "offline" ? "Offline" : old.label }));
          if (event.event === "cancelled") setNotice(event.reply ? "Generation stopped. The safe part of the reply was kept." : "Generation stopped before an answer was added. Your message was kept.");
        }
        if (event.event === "error") setError(event.error || "The reply could not be completed. Please try again.");
      });
    } catch (reason) { if (!(reason instanceof DOMException && reason.name === "AbortError")) setError(reason instanceof Error ? reason.message : "The message could not be sent."); }
    finally { busyRef.current.delete(controller); streamController.current = null; setStream(""); setPhase("idle"); setAttachment(null); setAttachmentAck(false); }
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(draft); } }
  async function stopGeneration() {
    streamController.current?.abort();
    try { await api("/api/chat/cancel", { method: "POST", body: JSON.stringify({ session_id: session.current }) }); } catch { /* The backend may already have closed the connection. */ }
    setNotice("Stopping the reply and discarding the unfinished part of this response. Your sent message is kept below.");
    setPhase("idle"); setStream("");
  }

  async function startRecording() {
    if (!consent?.voice_groq) { setNotice("Online dictation is off. Enable ‘Send my voice to Groq for transcription’ in Settings → Voice & video, and add a key. No microphone or audio has been used."); return; }
    setError(""); setNotice("");
    try {
      recorder.current = createRecorder(setError);
      await recorder.current.start();
      setPhase("recording"); setNotice("Recording… click the microphone again to finish and transcribe. Cancel stops the microphone without sending audio.");
    } catch (reason) { recorder.current?.cancel(); recorder.current = null; setPhase("idle"); setError(reason instanceof Error ? reason.message : "The microphone could not be opened."); }
  }
  function cancelRecording() { recorder.current?.cancel(); recorder.current = null; voiceController.current?.abort(); setPhase("idle"); setNotice("Recording cancelled. No audio or transcript was sent."); }
  async function finishRecording() {
    const active = recorder.current;
    if (!active) return;
    const blob = await active.stop();
    recorder.current = null;
    if (!blob?.size) { setError("No speech was captured. Try speaking again, or type instead."); setPhase("idle"); return; }
    setPhase("transcribing");
    setNotice("Recognizing your speech. You can type or cancel while this finishes.");
    const controller = new AbortController();
    voiceController.current = controller;
    busyRef.current.add(controller);
    try {
      const result = await sendTranscription(blob, consent?.updated_at || "", controller.signal);
      const text = [draft.trim(), result.text].filter(Boolean).join(" ");
      busyRef.current.delete(controller);
      if (attachment && !attachmentAck) { setDraft(text); setNotice("Transcription is ready to review. Acknowledge the attachment before sending."); }
      else { setDraft(""); await sendMessage(text, { voiceConfidence: result.confidence }); }
    } catch (reason) {
      if (!(reason instanceof DOMException && reason.name === "AbortError")) setError(reason instanceof Error ? reason.message : "Dictation is unavailable. You can keep typing instead.");
    } finally {
      voiceController.current = null;
      busyRef.current.delete(controller);
      setPhase("idle");
    }
  }

  async function copyReply(text: string) {
    try { if (navigator.clipboard) await navigator.clipboard.writeText(text); else { const area = document.createElement("textarea"); area.value = text; document.body.appendChild(area); area.select(); document.execCommand("copy"); area.remove(); } setNotice("Reply copied locally to your clipboard."); }
    catch { setError("Clipboard access is unavailable. You can select the reply text to copy it."); }
  }
  async function saveReply(text: string) {
    try { await api("/api/notes", { method: "POST", body: JSON.stringify({ title: "Saved Chat reply", body: text }) }); await loadNotes(); setNotice("Reply saved to conversation notes."); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "The note could not be saved."); }
  }
  async function saveNote(event: FormEvent) { event.preventDefault(); if (!noteTitle.trim() || !noteBody.trim()) return; setSavingNote(true); try { await api("/api/notes", { method: "POST", body: JSON.stringify({ title: noteTitle, body: noteBody }) }); setNoteTitle(""); setNoteBody(""); await loadNotes(); setNotice("Note saved on this device."); } catch (reason) { setError(reason instanceof Error ? reason.message : "The note could not be saved."); } finally { setSavingNote(false); } }
  async function deleteNote(id: number) { try { await api(`/api/notes/${id}`, { method: "DELETE" }); setNotes((items) => items.filter((item) => item.id !== id)); } catch (reason) { setError(reason instanceof Error ? reason.message : "The note could not be deleted."); } }
  async function addToJournal(id: number) { try { await api(`/api/notes/${id}/journal`, { method: "POST" }); setNotice("A separate copy was saved to Journal. The Chat note is unchanged."); } catch (reason) { setError(reason instanceof Error ? reason.message : "The note could not be copied to Journal."); } }
  async function newConversation() {
    if (!session.current || busyRef.current.size) return;
    try { const data = await api<{ messages: Message[] }>("/api/chat/reset", { method: "POST", body: JSON.stringify({ session_id: session.current }) }); setMessages(data.messages); setCrisis(false); setError(""); setNotice("New conversation started. Other saved notes and Journal entries are unchanged."); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "The conversation could not be reset."); }
  }
  async function selectFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]; if (!file) return;
    if (!consent?.attachments) { setError("Attachments are off. Enable them in Settings → Privacy & consent first."); return; }
    const form = new FormData(); form.append("file", file);
    try { const response = await fetch(`${API_BASE}/api/attachments/extract`, { method: "POST", body: form }); const data = await response.json(); if (!response.ok) throw new Error(data.detail || "The attachment could not be read."); setAttachment(data); setAttachmentAck(false); setNotice("The text was extracted locally. Review the sharing notice before sending."); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "This attachment could not be read."); }
    finally { if (fileInput.current) fileInput.current.value = ""; }
  }

  const lastAssistant = messages.map((item, index) => ({ item, index })).reverse().find(({ item }) => item.role === "assistant" && !item.welcome);
  const notePanel = <aside className="notes-panel">
    <div className="notes-title"><Icon name="file-text" size={24} /><span>Conversation notes</span></div>
    <p className="small">Save only what you choose. Notes stay on this device.</p>
    <form className="notes-form" onSubmit={saveNote}><input className="field" required maxLength={200} placeholder="Note title" value={noteTitle} onChange={(event) => setNoteTitle(event.target.value)} /><textarea className="field" required maxLength={20000} placeholder="A thought to keep…" value={noteBody} onChange={(event) => setNoteBody(event.target.value)} /><button className="button" type="submit" disabled={savingNote || !noteTitle.trim() || !noteBody.trim()}>{savingNote ? "Saving…" : "Save note"}</button></form>
    {notes.length === 0 ? <div className="notes-empty"><Icon name="file-text" size={46} /><strong>Nothing saved yet</strong><span>If you choose to save notes later, they’ll appear here.</span></div> : notes.map((note) => <div className="note-row" key={note.id}><strong>{note.title}</strong><p>{note.body}</p><div className="button-row"><button className="button ghost" onClick={() => addToJournal(note.id)}>Add to Journal</button><button className="button ghost danger" onClick={() => deleteNote(note.id)}>Delete</button></div></div>)}
    <div className="privacy-footer"><Icon name="lock" size={18} /><span>{provider.state === "cloud" ? "Connected replies use explicit cloud consent. Notes stay local." : "No cloud replies are active. Notes stay local."}</span></div>
  </aside>;

  return <Shell>
    <div className={`chat-workspace ${notesOpen ? "notes-open" : ""}`}>
      <section className="chat-panel">
        <header className="chat-header"><div className="chat-heading"><span className="mobile-brand">MindMate</span><h1>Chat with MindMate</h1><p>A space to pause, reflect, and work through things.</p></div><span className={`chat-privacy ${provider.state}`}><i className="status-dot" />{provider.label}</span><button className="button icon-button notes-toggle" onClick={() => setNotesOpen((value) => !value)} aria-label="Open conversation notes" aria-expanded={notesOpen}><Icon name="file-text" size={19} /></button></header>
        {error && <Notice kind="error">{error}</Notice>}{notice && <Notice kind="info">{notice}</Notice>}
        {crisis && <Notice kind="warning"><strong>Support is available now.</strong> MindMate has paused personalization. The verified resources in the safety response are the best next step.</Notice>}
        {provider.state === "disconnected" && <div className="chat-connect"><span>AI not connected. Choose Offline support or connect a provider in Settings.</span><a className="button" href="/settings">Open Settings</a></div>}
        <div className="chat-thread" ref={thread} aria-live="polite" aria-label="Conversation"><div className="messages">
          {messages.map((message, index) => <div key={`${index}-${message.time}`} className={`message ${message.role}`} role="article" aria-label={message.role === "user" ? "Message from you" : "Message from MindMate"}><span className={`message-avatar ${message.role === "user" ? "user" : ""}`} aria-hidden="true"><Icon name={message.role === "user" ? "user" : "sparkles"} size={22} /></span><div className="message-content"><div className="message-bubble">{message.content}</div><span className="message-time">{timeLabel(message.time)}{message.cancelled ? " · Stopped" : ""}</span></div></div>)}
          {stream && <div className="message assistant" role="status"><span className="message-avatar"><Icon name="sparkles" size={22} /></span><div className="message-content"><div className="message-bubble">{stream}</div></div></div>}
          {phase === "sending" && !stream && <div className="message assistant" role="status" aria-label="MindMate is composing a reply"><span className="message-avatar"><Icon name="sparkles" size={22} /></span><div className="message-content"><div className="message-bubble">MindMate is taking a moment <span className="typing"><i /><i /><i /></span></div></div></div>}
        </div></div>
        {!busy && lastAssistant && !crisis && <div className="message-actions"><button className="button ghost" onClick={() => copyReply(lastAssistant.item.content)}><Icon name="copy" size={14} /> Copy</button><button className="button ghost" onClick={() => saveReply(lastAssistant.item.content)}><Icon name="bookmark" size={14} /> Save to notes</button><button className="button ghost" onClick={() => sendMessage(messages.filter((_, index) => index <= lastAssistant.index).reverse().find((item) => item.role === "user")?.content || "", { retry: true })}><Icon name="refresh" size={14} /> Retry</button></div>}
        <div className="chat-bottom">
          {!messages.some((item) => item.role === "user") && <div className="suggestions">{suggestions.map((item) => <button className="suggestion" key={item} onClick={() => setDraft(item)}><Icon name={item.includes("grounding") ? "wind" : "sparkles"} size={16} />{item}</button>)}</div>}
          {attachment && <div className="attachment-chip"><Icon name="paperclip" size={16} /><strong>{attachment.name}</strong><span>{Math.max(1, Math.round(attachment.byte_count / 1024))} KB{attachment.truncated ? " · text capped at 20,000 characters" : ""}</span><label><input type="checkbox" checked={attachmentAck} onChange={(event) => setAttachmentAck(event.target.checked)} /> I understand the extracted text can be shared with the connected cloud provider when enabled. The local original is not stored.</label><button className="button ghost" type="button" onClick={() => setAttachment(null)}>Remove</button></div>}
          <form onSubmit={(event) => sendMessage(draft, event)} className="composer-shell">
            <textarea aria-label="Message" value={draft} maxLength={8000} onChange={(event) => setDraft(event.target.value)} onKeyDown={onKeyDown} placeholder={phase === "recording" ? "Listening…" : "What’s on your mind?"} disabled={phase === "sending" || phase === "transcribing"} />
            <div className="composer-controls"><input ref={fileInput} type="file" accept=".txt,.md,.pdf" hidden onChange={selectFile} /><button className="round-control attach" type="button" onClick={() => fileInput.current?.click()} disabled={phase !== "idle"} aria-label="Attach a file"><Icon name="paperclip" size={22} /></button><span className="composer-hint">{phase === "recording" ? "Speak, then click again to finish" : phase === "transcribing" ? "Transcribing…" : "Enter sends · Shift+Enter adds a line"}</span>
              <button className={`round-control mic ${phase === "recording" ? "recording" : ""}`} type="button" onClick={phase === "recording" ? finishRecording : startRecording} disabled={phase === "sending" || phase === "transcribing"} aria-label={phase === "recording" ? "Finish recording and transcribe" : "Start voice dictation"}><Icon name="mic" size={22} /></button>
              <button className="round-control send" type="submit" disabled={busy || !draft.trim()} aria-label="Send message"><Icon name="send" size={22} /></button></div>
          </form>
          {(phase === "recording" || phase === "transcribing" || phase === "sending") && <div className="button-row stream-controls"><span>{phase === "recording" ? "Microphone is active" : phase === "transcribing" ? "Speech recognition in progress" : "Reply in progress"}</span><button className="button ghost" type="button" onClick={phase === "sending" ? stopGeneration : cancelRecording}>{phase === "sending" ? "Stop generating" : "Cancel recording and transcription"}</button></div>}
          <p className="chat-lock"><Icon name="lock" size={13} /> {consent?.save_history ? "History is stored locally with your permission." : "History is not saved between sessions. Enable it in Settings if wanted."}</p>
          <div className="button-row chat-actions"><button className="button ghost" onClick={newConversation} disabled={busy}>New conversation</button><a className="button ghost" href="/settings">Privacy information</a></div>
        </div>
      </section>
      <aside className="chat-right-rail"><div className="space-rail-card"><span className="space-icon"><Icon name={crisis ? "leaf" : "sprout"} size={58} strokeWidth={1.6} /></span><h2>{crisis ? "Support is here" : "Your space"}</h2><p>{crisis ? "You do not have to handle this moment alone. Reaching a trusted person nearby is a good next step." : "No pressure to have it all figured out."}</p>{!crisis && <><hr /><p>This is a safe and private space to share your thoughts, ask questions, or just talk.</p></>}</div>{notePanel}</aside>
      {notesOpen && <div className="mobile-note-drawer" role="dialog" aria-label="Conversation notes"><button className="modal-close note-drawer-close" onClick={() => setNotesOpen(false)} aria-label="Close conversation notes"><Icon name="x" size={20} /></button>{notePanel}</div>}
    </div>
  </Shell>;
}

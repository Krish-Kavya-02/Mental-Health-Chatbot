"use client";

import { FormEvent, useCallback, useEffect, useState } from "react";
import Image from "next/image";
import { Icon } from "../../lib/icons";
import { api } from "../../lib/api";
import { Notice, PageHeader, Shell } from "../shell";

type Entry = { id: number; title: string; body: string; entry_date: string; feeling?: string | null; source?: string; created_at: string; updated_at: string };
type JournalResponse = { count: number; entries: Entry[] };
type ContextResponse = { consented: boolean; events: Array<Record<string, unknown>>; patterns: Array<Record<string, unknown>>; followups: Array<Record<string, unknown>> };
type Editor = Partial<Entry> & { prompt?: string };

const feelings = ["Heavy", "Low", "Mixed", "Okay", "Good"];
const prompts = {
  "What’s on my mind": "What is taking up space in your thoughts right now?",
  "A moment I noticed": "What is one moment you would like to remember?",
  "What I need": "What would feel supportive today, however small?",
};

export default function JournalPage() {
  const [tab, setTab] = useState<"entries" | "context" | "video">("entries");
  const [entries, setEntries] = useState<Entry[]>([]);
  const [videoNotes, setVideoNotes] = useState<Array<{ id: number; title: string; body: string; created_at: string }>>([]);
  const [count, setCount] = useState(0);
  const [query, setQuery] = useState("");
  const [period, setPeriod] = useState("All dates");
  const [feeling, setFeeling] = useState("");
  const [context, setContext] = useState<ContextResponse | null>(null);
  const [editor, setEditor] = useState<Editor | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const loadEntries = useCallback(async () => {
    try {
      const days = period === "Past 7 days" ? 7 : period === "Past 30 days" ? 30 : null;
      const since = days ? new Date(Date.now() - (days - 1) * 86_400_000).toISOString().slice(0, 10) : "";
      const until = days ? new Date().toISOString().slice(0, 10) : "";
      const params = new URLSearchParams({ query, feeling, limit: "100" });
      if (since) params.set("since", since);
      if (until) params.set("until", until);
      const data = await api<JournalResponse>(`/api/journal?${params.toString()}`);
      setEntries(data.entries); setCount(data.count);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Journal entries could not be read."); }
  }, [query, period, feeling]);

  const loadContext = useCallback(async () => {
    try { setContext(await api<ContextResponse>("/api/journal/context")); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Saved context could not be read."); }
  }, []);

  const loadVideoNotes = useCallback(async () => {
    try { setVideoNotes((await api<{ notes: Array<{ id: number; title: string; body: string; created_at: string }> }>("/api/notes?query=Video%20check-in&limit=100")).notes); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Video check-ins could not be read."); }
  }, []);

  useEffect(() => {
    if (tab === "entries") void loadEntries();
    if (tab === "context") void loadContext();
    if (tab === "video") void loadVideoNotes();
  }, [tab, loadEntries, loadContext, loadVideoNotes]);

  useEffect(() => {
    void loadContext();
    void loadVideoNotes();
  }, [loadContext, loadVideoNotes]);

  useEffect(() => {
    if (!editor) return;
    const closeOnEscape = (event: KeyboardEvent) => { if (event.key === "Escape") setEditor(null); };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [editor]);

  function openEditor(value: Editor = { title: "", body: "", entry_date: new Date().toISOString().slice(0, 10), feeling: "" }) { setEditor(value); setError(""); }

  async function saveEntry(event: FormEvent) {
    event.preventDefault(); setError(""); setNotice("");
    if (!editor?.body?.trim()) { setError("Write at least one sentence before saving."); return; }
    try {
      const fields = { title: editor.title || "Untitled entry", body: editor.body, entry_date: editor.entry_date || new Date().toISOString().slice(0, 10), feeling: editor.feeling || null };
      if (editor.id) await api(`/api/journal/${editor.id}`, { method: "PATCH", body: JSON.stringify({ ...fields, expected_updated_at: editor.updated_at }) });
      else await api("/api/journal", { method: "POST", body: JSON.stringify(fields) });
      setEditor(null); setNotice("Entry saved on this device."); await loadEntries();
    } catch (reason) { setError(reason instanceof Error ? reason.message : "The entry could not be saved."); }
  }

  async function removeEntry(entry: Entry) {
    if (!window.confirm("Remove this private Journal entry? Original Chat notes and other copies are unchanged.")) return;
    try { await api(`/api/journal/${entry.id}?expected_updated_at=${encodeURIComponent(entry.updated_at)}`, { method: "DELETE" }); setNotice("Entry deleted."); await loadEntries(); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "The entry could not be deleted."); }
  }

  async function setContextConsent(granted: boolean) {
    try { setContext(await api<ContextResponse>("/api/journal/context/consent", { method: "PATCH", body: JSON.stringify({ granted }) })); setNotice(granted ? "Remembered context enabled." : "Remembered context paused."); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "The context choice could not be saved."); }
  }

  async function removeContext(id: number) {
    try { await api(`/api/journal/context/${id}`, { method: "DELETE" }); await loadContext(); setNotice("Saved context removed."); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "The saved context could not be removed."); }
  }

  const editorValue = editor;
  return <Shell>
    <div className="journal-page">
      <PageHeader eyebrow="A LITTLE ROOM FOR YOUR THOUGHTS" title="Journal" description="No perfect words needed. Just a place to begin." badge="Your writing stays local" />
      {(error || notice) && <Notice kind={error ? "error" : "success"}>{error || notice}</Notice>}
      <section className="journal-welcome">
        <div className="journal-hero"><div><p className="home-eyebrow">YOUR PACE. YOUR PAGE.</p><h2>A place to put things down.</h2><p>Make space for a thought, a feeling, or a moment you want to remember. Private entries are never automatically shared with Chat or My Twin.</p></div><Image src="/journal-notebook.svg" alt="" aria-hidden="true" width={165} height={140} /></div>
        <div><button className="button primary" aria-label="New entry" onClick={() => openEditor()} disabled={tab !== "entries"}>New entry <span aria-hidden="true">→</span></button></div>
      </section>
      <div className="journal-stats">
        <div className="journal-stat"><span className="stat-icon"><Icon name="file-text" size={20} /></span><div><strong className="stat-value">{count}</strong><p className="stat-label">Private entries</p></div></div>
        <div className="journal-stat"><span className="stat-icon lilac"><Icon name="video" size={20} /></span><div><strong className="stat-value">{videoNotes.length}</strong><p className="stat-label">Saved video summaries</p></div></div>
        <div className="journal-stat"><span className="stat-icon mint"><Icon name="leaf" size={20} /></span><div><strong className="stat-value">{context?.events.length ?? "—"}</strong><p className="stat-label">Saved context memories</p></div></div>
      </div>
      <div className="tab-list" role="tablist" aria-label="Journal sections">
        <button role="tab" aria-selected={tab === "entries"} className={`tab-button ${tab === "entries" ? "active" : ""}`} onClick={() => setTab("entries")}>Your entries</button>
        <button role="tab" aria-selected={tab === "context"} className={`tab-button ${tab === "context" ? "active" : ""}`} onClick={() => setTab("context")}>Saved context</button>
        <button role="tab" aria-selected={tab === "video"} className={`tab-button ${tab === "video" ? "active" : ""}`} onClick={() => setTab("video")}>Video check-ins</button>
      </div>
      {tab === "entries" && <EntriesPanel entries={entries} count={count} query={query} period={period} feeling={feeling} onQuery={setQuery} onPeriod={setPeriod} onFeeling={setFeeling} onEdit={openEditor} onDelete={removeEntry} onPrompt={(prompt) => openEditor({ title: "", body: "", entry_date: new Date().toISOString().slice(0, 10), feeling: "", prompt })} />}
      {tab === "context" && <ContextPanel context={context} onConsent={setContextConsent} onRemove={removeContext} />}
      {tab === "video" && <VideoPanel notes={videoNotes} />}
      <div className="journal-footer">Saved only by your choice · No automatic learning from private entries · <a href="/settings">Privacy settings</a></div>
    </div>
    {editorValue && <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="journal-editor-title" onMouseDown={(event) => { if (event.target === event.currentTarget) setEditor(null); }}>
      <div className="modal">
        <div className="modal-header"><div><h2 id="journal-editor-title">{editorValue.id ? "Edit entry" : "Your journal entry"}</h2><p>Private writing, saved only when you choose. It is not sent to a model or used for remembered context or Twin learning.</p>{editorValue.prompt && <p className="journal-prompt">{editorValue.prompt}</p>}</div><button className="modal-close" onClick={() => setEditor(null)} aria-label="Close editor"><Icon name="x" size={20} /></button></div>
        <form className="form-stack" onSubmit={saveEntry}>
          <label className="field-label">Title (optional)<input className="field" maxLength={120} value={editorValue.title || ""} onChange={(event) => setEditor({ ...editorValue, title: event.target.value })} /></label>
          <div className="grid-two-fields"><label className="field-label">Entry date<input className="field" type="date" value={editorValue.entry_date || ""} onChange={(event) => setEditor({ ...editorValue, entry_date: event.target.value })} /></label><label className="field-label">How it felt (optional)<select className="field" value={editorValue.feeling || ""} onChange={(event) => setEditor({ ...editorValue, feeling: event.target.value })}><option value="">Not specified</option>{feelings.map((item) => <option key={item}>{item}</option>)}</select></label></div>
          <label className="field-label">Your thoughts<textarea className="field" maxLength={20000} value={editorValue.body || ""} onChange={(event) => setEditor({ ...editorValue, body: event.target.value })} placeholder={editorValue.prompt || "Start wherever you are. A sentence is enough."} /></label>
          <p className="small">No automatic saving. Closing this window discards unsaved changes. Feelings are your own labels, not inferred scores.</p>
          <div className="button-row"><button className="button primary" type="submit">{editorValue.id ? "Save changes" : "Save entry"}</button><button type="button" className="button" onClick={() => setEditor(null)}>Cancel</button></div>
        </form>
      </div>
    </div>}
  </Shell>;
}

function EntriesPanel({ entries, count, query, period, feeling, onQuery, onPeriod, onFeeling, onEdit, onDelete, onPrompt }: { entries: Entry[]; count: number; query: string; period: string; feeling: string; onQuery: (value: string) => void; onPeriod: (value: string) => void; onFeeling: (value: string) => void; onEdit: (entry: Entry) => void; onDelete: (entry: Entry) => void; onPrompt: (prompt: string) => void }) {
  const filtered = Boolean(query.trim() || period !== "All dates" || feeling);
  return <section>
    <div className="journal-starters"><span>Need a starting point? These prompts are optional.</span>{Object.entries(prompts).map(([label, prompt]) => <button className="prompt-button" key={label} onClick={() => onPrompt(prompt)}>{label}</button>)}</div>
    <div className="journal-filters"><label>Search entries<input className="field" aria-label="Search entries" placeholder="Find a word or phrase…" value={query} onChange={(event) => onQuery(event.target.value)} /></label><label>Entry dates<select className="field" value={period} onChange={(event) => onPeriod(event.target.value)}><option>All dates</option><option>Past 7 days</option><option>Past 30 days</option></select></label><label>Feeling<select className="field" aria-label="Feeling" value={feeling} onChange={(event) => onFeeling(event.target.value)}><option value="">Any feeling</option>{feelings.map((item) => <option key={item}>{item}</option>)}</select></label></div>
    <p className="results-caption">{count} matching {count === 1 ? "entry" : "entries"} · sorted by entry date, newest first</p>
    {entries.length === 0 ? <div className="journal-empty"><Icon name="book-open" size={34} /><h2>{filtered ? "No entries match these filters" : "Your first page can be a small one."}</h2><p>{filtered ? "Try another word, date range or feeling. Your other entries have not been deleted." : "There is no right way to journal. Write a thought, save a moment, or leave this page for another day."}</p></div> : <div className="entry-list">{entries.map((entry) => <article className="entry-card entry" key={entry.id}><div className="entry-meta"><span>{formatDate(entry.entry_date)} · {entry.source === "chat_note" ? "Saved from Chat notes" : "Private entry"}</span>{entry.feeling && <span className="feeling-chip">{entry.feeling}</span>}</div><h3>{entry.title}</h3><p className="entry-body">{entry.body.length > 500 ? `${entry.body.slice(0, 500)}…` : entry.body}</p>{entry.body.length > 500 && <details><summary>Read full entry</summary><p className="entry-body">{entry.body}</p></details>}<div className="entry-actions"><button className="button" onClick={() => onEdit(entry)}>Edit entry</button><button className="button ghost danger" onClick={() => onDelete(entry)}>Delete entry</button></div></article>)}</div>}
  </section>;
}

function ContextPanel({ context, onConsent, onRemove }: { context: ContextResponse | null; onConsent: (value: boolean) => void; onRemove: (id: number) => void }) {
  const events = context?.events || [];
  return <div className="context-grid"><section className="context-card"><h2>What MindMate remembers</h2><p>Separate from private writing. These are selected facts from opted-in chats, not a clinical record.</p><div className="toggle-row"><div><strong>Remember selected context</strong><p className="small">Off stops future extraction and use. Existing facts stay here until removed.</p></div><button className={`toggle ${context?.consented ? "on" : ""}`} aria-label="Remember selected context" onClick={() => onConsent(!context?.consented)}><span /></button></div>{events.length === 0 ? <div className="journal-empty"><Icon name="leaf" size={28} /><h3>No saved life context yet</h3><p>You can keep private Journal entries without enabling this.</p></div> : events.map((event) => <div className="context-event" key={String(event.id)}><p className="context-type">{String(event.event_type || "Saved context")}</p><h3>{String(event.description || "Saved context")}</h3><p className="context-evidence">Evidence: {String(event.evidence || "Not available")}</p><button className="button ghost danger" onClick={() => onRemove(Number(event.id))}>Remove memory</button></div>)}</section><section className="context-card"><h2>Gentle check-ins</h2><p>Optional local reminders based on context you chose to save.</p>{context?.followups?.length ? context.followups.map((item, index) => <div className="context-event" key={index}><p>{String(item.question || "How did it go?")}</p></div>) : <div className="journal-empty"><p>No check-ins are due. Nothing needs to be done.</p></div>}<h2>Associations</h2><p className="small">Local associations are descriptive only and never proof of cause or clinical conclusions.</p>{context?.patterns?.length ? context.patterns.map((item, index) => <div className="pattern-row" key={index}><strong>{String(item.feature || "Saved association")}</strong><p>{String(item.explanation || "")}</p></div>) : <p className="small">No saved associations yet.</p>}</section></div>;
}

function VideoPanel({ notes }: { notes: Array<{ id: number; title: string; body: string; created_at: string }> }) {
  return <section className="video-checkins">{notes.length ? notes.map((note) => <article className="video-note" key={note.id}><small>{formatDate(note.created_at)} · Saved video check-in</small><p>{note.body}</p></article>) : <div className="journal-empty"><Icon name="video" size={32} /><h2>No saved video check-ins yet</h2><p>After an eligible Video Chat, you can choose a summary to keep in Journal.</p><a className="link" href="/video">Open Video Chat →</a></div>}</section>;
}

function formatDate(value: string) {
  try { return new Intl.DateTimeFormat("en-GB", { day: "2-digit", month: "short", year: "numeric" }).format(new Date(`${value.slice(0, 10)}T12:00:00`)); }
  catch { return "Date unavailable"; }
}

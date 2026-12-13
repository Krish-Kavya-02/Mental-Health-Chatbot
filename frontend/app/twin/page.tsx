"use client";

import { useEffect, useState } from "react";
import { api } from "../../lib/api";
import { Icon } from "../../lib/icons";
import { Notice, PageHeader, Shell } from "../shell";

type TwinView = { available: boolean; total_scored: number; arms: Record<string, { label?: string; n?: number; mean_delta?: number }>; samples: Array<{ score: number; created_at?: string }>; events: Array<Record<string, unknown>>; memories: Array<{ id: number; created_at?: string; payload?: { summary?: string } }>; disclaimer: string };

export default function TwinPage() {
  const [view, setView] = useState<TwinView | null>(null);
  const [enabled, setEnabled] = useState(false);
  const [tab, setTab] = useState<"overview" | "memories" | "about">("overview");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  async function load() {
    try {
      const value = await api<TwinView>("/api/twin");
      setView(value);
      const consent = await api<{ state: { twin_learning: boolean; twin_context: boolean } }>("/api/consent");
      setEnabled(consent.state.twin_learning || consent.state.twin_context);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Saved Twin data could not be read."); }
  }

  useEffect(() => { void load(); }, []);

  async function toggle() {
    try {
      const value = !enabled;
      await api("/api/consent", { method: "PATCH", body: JSON.stringify({ twin_learning: value, twin_context: value }) });
      setEnabled(value); setNotice(value ? "Twin personalization enabled." : "Twin personalization paused.");
    } catch (reason) { setError(reason instanceof Error ? reason.message : "The Twin choice could not be saved."); }
  }

  async function deleteMemory(id: number) {
    if (!window.confirm("Delete this saved Twin memory? Other copies and learned associations are unchanged.")) return;
    try { await api(`/api/twin/memories/${id}`, { method: "DELETE" }); setNotice("Twin memory deleted."); await load(); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "The Twin memory could not be deleted."); }
  }

  const samples = (view?.samples || []).map((sample) => ({ ...sample, score: Math.max(-1, Math.min(1, Number(sample.score) || 0)) }));
  const points = samples.map((sample, index) => `${18 + (564 * index / Math.max(1, samples.length - 1))},${90 - sample.score * 72}`).join(" ");
  const arms = Object.entries(view?.arms || {}).filter(([, values]) => Number(values.n || 0) > 0).sort(([, left], [, right]) => Number(right.n || 0) - Number(left.n || 0));

  return <Shell>
    <div className="twin-page">
      <PageHeader eyebrow="A LITTLE MORE UNDERSTANDING" title="My Twin" description="A reflection of what you choose to share. Always a work in progress." badge={enabled ? "Learning enabled" : "Learning paused"} />
      {error && <Notice kind="error">{error}</Notice>}{notice && <Notice kind="success">{notice}</Notice>}
      {!view?.available && view && <Notice kind="warning">Local Twin storage is unavailable. Nothing new is being learned. Chat, Journal, and Settings remain available.</Notice>}
      <section className="twin-welcome"><div className="twin-welcome-copy"><span className="twin-orbit"><Icon name="brain" size={38} /></span><div><h2>Your patterns, not a label.</h2><p>Your Twin connects small pieces of conversation to help make support feel more personal. It doesn’t diagnose you, read your mind, or know how you feel.</p></div></div><div className="twin-consent"><button className={`toggle ${enabled ? "on" : ""}`} aria-label="Allow Twin personalization" aria-pressed={enabled} onClick={toggle} disabled={!view?.available}><span /></button><span>Allow Twin personalization</span></div><p className="twin-footnote">Off means no new Chat personalization. Saved history remains below. Video Chat always asks for its own permission.</p></section>
      <div className="twin-stats"><Stat icon="message-circle" value={view ? String(view.total_scored) : "—"} label="Scored follow-ups" /><Stat icon="book-open" value={view ? String(view.memories.length) : "—"} label="Reviewed video memories" tone="mint" /><Stat icon="chart-column" value={view ? String(samples.length) : "—"} label="Recent language estimates" tone="lilac" /></div>
      <div className="tab-list" role="tablist" aria-label="My Twin sections"><button className={`tab-button ${tab === "overview" ? "active" : ""}`} role="tab" aria-selected={tab === "overview"} onClick={() => setTab("overview")}>Your patterns</button><button className={`tab-button ${tab === "memories" ? "active" : ""}`} role="tab" aria-selected={tab === "memories"} onClick={() => setTab("memories")}>Saved memories</button><button className={`tab-button ${tab === "about" ? "active" : ""}`} role="tab" aria-selected={tab === "about"} onClick={() => setTab("about")}>About your Twin</button></div>
      {tab === "overview" && <>
        <div className="twin-grid"><section className="twin-card"><h2>Your check-in signals</h2><p className="card-sub">Estimated from words, not a self-reported mood or a clinical assessment.</p>{samples.length ? <><div className="chart-wrap"><div className="chart-axis"><span>Lighter</span><span>Neutral</span><span>Heavier</span></div><svg className="chart-svg" viewBox="0 0 600 180" role="img" aria-label={`${samples.length} saved language-based estimates`}><path d="M18 18H582M18 90H582M18 162H582" stroke="#e1e7f1" strokeDasharray="4 6" />{samples.length > 1 && <polyline points={points} fill="none" stroke="#7088bc" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />}{samples.map((sample, index) => <circle key={index} cx={18 + (564 * index / Math.max(1, samples.length - 1))} cy={90 - sample.score * 72} r="4" fill="#7088bc" stroke="#fff" strokeWidth="2" />)}</svg></div><p className="chart-note">Latest {samples.length} saved estimates · message order, not a continuous health measurement.</p></> : <TwinEmpty title="No check-in signals yet" copy="Language-based estimates appear only after eligible, opted-in conversations. There’s no score to reach." />}</section><section className="twin-card"><h2>Reply styles you’ve explored</h2><p className="card-sub">Past associations, not proof that a style works.</p>{arms.length ? arms.map(([name, values]) => <div className="twin-style" key={name}><Icon name="message-circle" size={18} /><div><strong>{values.label || prettify(name)}</strong><p>{Number(values.n || 0) < 2 || values.mean_delta == null ? "Not enough follow-ups to interpret" : `Average estimated change ${Number(values.mean_delta).toFixed(2)} · association only`}</p></div><span className="twin-count">{values.n} follow-ups</span></div>) : <TwinEmpty title="Still getting to know your preferences" copy="With your permission, Twin can notice which reply styles line up with helpful follow-ups. No style is ranked without observations." />}</section></div>
        <section className="twin-card"><h2>Recent conversation activity</h2>{view?.events?.length ? view.events.slice().reverse().map((event, index) => <div className="twin-activity" key={`${String(event.id)}-${index}`}><Icon name="message-circle" size={19} /><div><strong>{prettify(String(event.strategy || "Supportive reply"))}</strong><p>{event.mood_delta == null ? "Waiting for a follow-up · not scored as an improvement" : `Estimated follow-up change ${Number(event.mood_delta).toFixed(2)}`}</p></div><time>{dateLabel(event.created_at)}</time></div>) : <TwinEmpty title="Your story can start anywhere." copy="No eligible conversation activity is saved here yet. Continue at your own pace." link="/chat" />}</section>
      </>}
      {tab === "memories" && <><div className="memory-heading"><h2>What you chose to keep</h2><p>Only explicitly reviewed video summaries appear here. These are memories, not clinical findings.</p></div>{view?.memories.length ? <div className="video-checkins">{view.memories.map((memory) => <article className="memory-card" key={memory.id}><p className="memory-date">{dateLabel(memory.created_at)}</p><p className="memory-text">{memory.payload?.summary || "Saved Twin memory"}</p><button className="button ghost danger" onClick={() => deleteMemory(memory.id)}>Delete this Twin memory</button></article>)}</div> : <section className="twin-card"><TwinEmpty title="No saved Twin memories yet" copy="You don’t need to save anything to use MindMate. After an eligible Video Chat, you can choose a summary to remember." link="/video" linkText="Open Video Chat →" /></section>}</>}
      {tab === "about" && <section className="twin-card about-card"><h2>A companion to your reflection</h2><h3>What it can notice</h3><p>With permission, local estimates from your follow-up messages can be associated with reply styles. A small number of observations is uncertain; it cannot establish cause and effect.</p><h3>What it can’t know</h3><p>Scores are not a diagnosis, a health measurement, or proof that you’re getting better or worse. Camera estimates are never used to decide whether someone is in crisis.</p><h3>Your memories are your choice</h3><p>Video summaries enter Twin only after a separate, eligible, non-crisis call and your explicit review. Deleting a saved summary removes that item, not unrelated learned associations. This page never starts a model or records media.</p><h3>When you switch learning off</h3><p>Future Chat personalization stops. Previously saved information remains until deleted. Journal memories and Chat history have separate controls.</p><a href="/settings">Privacy & data settings →</a></section>}
      <div className="page-footer">Stored on this device · Optional personalization · Associations, never clinical conclusions</div>
    </div>
  </Shell>;
}

function Stat({ icon, value, label, tone }: { icon: "message-circle" | "book-open" | "chart-column"; value: string; label: string; tone?: "mint" | "lilac" }) { return <div className="twin-stat"><span className={`stat-icon ${tone || ""}`}><Icon name={icon} size={20} /></span><div><strong>{value}</strong><p>{label}</p></div></div>; }
function TwinEmpty({ title, copy, link, linkText = "Open Chat →" }: { title: string; copy: string; link?: string; linkText?: string }) { return <div className="twin-empty"><Icon name="wind" size={30} /><h3>{title}</h3><p>{copy}</p>{link && <a className="twin-button" href={link}>{linkText}</a>}</div>; }
function prettify(value: string) { return value.replace(/[_-]+/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase()); }
function dateLabel(value: unknown) { try { return new Intl.DateTimeFormat("en-GB", { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" }).format(new Date(String(value))); } catch { return "Date not available"; } }

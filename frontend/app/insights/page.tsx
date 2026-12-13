"use client";

import { useEffect, useMemo, useState } from "react";
import { api } from "../../lib/api";
import { Icon } from "../../lib/icons";
import { Notice, PageHeader, Shell } from "../shell";

type Sample = { score: number; created_at: string };
type Style = { strategy?: string; n: number; mean_delta?: number; higher?: number };
type View = { available: boolean; sample_count: number; samples: Sample[]; styles: Style[]; source: string; error?: string };

const styleLabels: Record<string, { label: string; copy: string; icon: "message-circle" | "sparkles" | "leaf" | "book-open" }> = {
  validation: { label: "Validation", copy: "Making room for your experience before moving forward.", icon: "message-circle" },
  reframing: { label: "Reframing", copy: "Looking at a situation from another gentle angle.", icon: "sparkles" },
  grounding: { label: "Grounding", copy: "Returning attention to the present moment.", icon: "leaf" },
  psychoeducation: { label: "Psychoeducation", copy: "Offering useful context without turning it into a label.", icon: "book-open" },
};

export default function InsightsPage() {
  const [period, setPeriod] = useState("Past 30 days");
  const [view, setView] = useState<View | null>(null);
  const [error, setError] = useState("");
  const [learning, setLearning] = useState(false);

  useEffect(() => {
    let active = true;
    setError("");
    api<View>(`/api/insights?period=${encodeURIComponent(period)}`).then((value) => active && setView(value)).catch((reason: Error) => active && setError(reason.message));
    return () => { active = false; };
  }, [period]);

  useEffect(() => {
    api<{ state: { twin_learning: boolean; twin_context: boolean } }>("/api/consent")
      .then((value) => setLearning(value.state.twin_learning || value.state.twin_context))
      .catch(() => setLearning(false));
  }, []);

  const samples = view?.samples || [];
  const styles = view?.styles || [];
  const plotted = samples.map((sample) => ({ ...sample, score: Math.max(-1, Math.min(1, Number(sample.score) || 0)) }));
  const points = plotted.map((sample, index) => `${18 + (564 * index / Math.max(1, plotted.length - 1))},${103 - sample.score * 85}`).join(" ");
  const scored = styles.reduce((total, item) => total + Number(item.n || 0), 0);
  const reflection = useMemo(() => {
    if (plotted.length < 6) return { title: "Small signals take time", copy: "A few messages can’t tell your whole story. There isn’t enough plotted data to compare earlier and later estimates yet.", averages: null as null | [number, number] };
    const middle = Math.floor(plotted.length / 2);
    const earlier = plotted.slice(0, middle).reduce((sum, item) => sum + item.score, 0) / middle;
    const later = plotted.slice(middle).reduce((sum, item) => sum + item.score, 0) / (plotted.length - middle);
    return { title: "A moment of perspective", copy: "These averages describe the earlier and later halves of the plotted estimates—not a change in your wellbeing or proof that a reply helped.", averages: [earlier, later] as [number, number] };
  }, [plotted]);

  return <Shell>
    <div className="insights-page">
      <PageHeader eyebrow="SPACE TO NOTICE, NOT TO JUDGE" title="Insights" description="Small patterns in what you’ve shared. Room for the whole you." badge="Only on this device" />
      {error && <Notice kind="error">{error}</Notice>}
      <div className="insight-filter"><div><h2>Your recent picture</h2><p>Looking back, without keeping score.</p></div><label className="field-label filter-select">Date range<select className="field" value={period} onChange={(event) => setPeriod(event.target.value)}><option>Past 7 days</option><option>Past 30 days</option><option>All saved data</option></select></label></div>
      {!view ? <div className="insight-card journal-empty"><Icon name="chart-column" size={32} /><h2>Reading your local history…</h2><p>Nothing new is learned by opening this page.</p></div> : !view.available ? <UnavailableView message={view.error} /> : <>
        <div className="insight-stats"><Stat icon="chart-column" value={String(view.sample_count)} label="Saved language estimates" /><Stat icon="message-circle" value={String(scored)} label="Scored follow-ups" tone="mint" /><Stat icon="leaf" value={String(styles.length)} label="Reply styles observed" tone="lilac" /></div>
        <div className="insight-grid">
          <section className="insight-card"><div className="card-heading"><h2>Your words over time</h2><span>LANGUAGE ESTIMATES</span></div><p className="card-sub">Estimated from message wording, not a self-reported mood or a health measurement.</p>{plotted.length ? <><div className="chart-wrap"><div className="chart-axis"><span>+1</span><span>0</span><span>−1</span></div><svg className="chart-svg" viewBox="0 0 600 206" role="img" aria-label={`${plotted.length} saved language estimates`}><path d="M18 18H582M18 103H582M18 188H582" fill="none" stroke="#e0e7f0" strokeDasharray="4 7" />{plotted.length > 1 && <polygon points={`18,188 ${points} 582,188`} fill="#edf1fa" />}{plotted.length > 1 && <polyline points={points} fill="none" stroke="#7c91bd" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />}{plotted.map((sample, index) => <circle key={index} cx={18 + (564 * index / Math.max(1, plotted.length - 1))} cy={103 - sample.score * 85} r="3.3" fill="#7c91bd" stroke="#fff" strokeWidth="1.5" />)}</svg></div><div className="chart-dates"><span>{shortDate(plotted[0].created_at)}</span><span>{shortDate(plotted[plotted.length - 1].created_at)}</span></div><p className="chart-note">Latest {plotted.length} {view.source} · saved order, not evenly spaced time · UTC</p></> : <EmptyChart />}</section>
          <aside className="insight-card reflection-card"><span className="reflection-icon"><Icon name="sparkles" size={26} /></span><h2>{reflection.title}</h2><p>{reflection.copy}</p>{reflection.averages && <div className="averages"><div><span>Earlier half</span><strong>{formatScore(reflection.averages[0])}</strong></div><span aria-hidden="true">→</span><div><span>Later half</span><strong>{formatScore(reflection.averages[1])}</strong></div></div>}<div className="gentle-copy">You’re more than a pattern.<br />How you describe your experience matters most.</div></aside>
        </div>
        <section className="insight-card style-card"><div className="card-heading"><h2>Reply styles you’ve explored</h2><span>OBSERVATIONS, NOT RATINGS</span></div><p className="card-sub">Sorted by recorded follow-ups—not effectiveness. Average change compares the before/after language estimates.</p>{styles.length ? styles.map((style, index) => <StyleRow key={`${style.strategy}-${index}`} style={style} index={index} />) : <div className="journal-empty"><Icon name="leaf" size={28} /><h3>No scored reply styles yet</h3><p>A style needs an eligible follow-up before it appears here. There’s no success rate or “best style” to guess from an empty history.</p></div>}<p className="method-note">A higher follow-up estimate does not prove a reply helped. Small samples, context and natural changes in wording all matter.</p></section>
        {(plotted.length > 0 || styles.length > 0) && <details className="details-panel"><summary>Explore the source data</summary><div className="details-content"><p>No conversation text, recordings or internal model prompts are included. Charts show at most 200 recent points; counts and reply-style summaries cover the selected period.</p>{plotted.length > 0 && <><strong>Plotted language estimates</strong><table className="source-table"><thead><tr><th>Saved at (UTC)</th><th>Language estimate (−1 to +1)</th></tr></thead><tbody>{plotted.map((sample, index) => <tr key={index}><td>{fullDate(sample.created_at)}</td><td>{formatScore(sample.score)}</td></tr>)}</tbody></table></>}{styles.length > 0 && <><strong>Observed reply-style pairs</strong><table className="source-table"><thead><tr><th>Style</th><th>Follow-ups</th><th>Higher estimate</th><th>Mean change</th></tr></thead><tbody>{styles.map((style, index) => <tr key={index}><td>{styleLabels[style.strategy || ""]?.label || style.strategy || "Other reply style"}</td><td>{style.n}</td><td>{style.higher ?? "—"}</td><td>{style.mean_delta == null ? "—" : formatScore(style.mean_delta)}</td></tr>)}</tbody></table></>}</div></details>}
        <details className="details-panel"><summary>How to read these insights</summary><div className="details-content explainer"><h3>Signals from words, not a diagnosis</h3><p>Estimates run from −1 to +1 and describe wording, not measured feelings, stress, or mental health. They cannot predict how you will feel next.</p><h3>What’s included</h3><p>Only saved local observations in this date range. Crisis-marked follow-ups, missing scores, out-of-range values and invalid dates are excluded.</p><h3>What’s uncertain</h3><p>These are associations, not clinical conclusions or evidence that a reply caused an improvement. Numerical style summaries appear after three recorded pairs; that threshold is a display rule, not scientific validation.</p><h3>Your privacy choices stay yours</h3><p>Opening Insights never starts a model or learns anything new. Turning learning off pauses future Chat personalization, but does not delete saved data.</p></div></details>
        <div className="insight-bottom"><Icon name="lock" size={24} /><div><h2>{learning ? "Personalization is on. You’re in control." : "Personalization is paused. That’s okay."}</h2><p>Previously saved patterns stay available. You can change learning in My Twin or manage local data in Settings.</p></div><a href="/twin">My Twin →</a><a href="/settings">Privacy settings →</a></div>
      </>}
      <div className="page-footer">Local observations · No clinical conclusions · Nothing new is learned by opening this page</div>
    </div>
  </Shell>;
}

function Stat({ icon, value, label, tone }: { icon: "chart-column" | "message-circle" | "leaf"; value: string; label: string; tone?: "mint" | "lilac" }) { return <div className="insight-stat"><span className={`stat-icon ${tone || ""}`}><Icon name={icon} size={21} /></span><div><strong>{value}</strong><p>{label}</p></div></div>; }

function StyleRow({ style, index }: { style: Style; index: number }) {
  const info = styleLabels[style.strategy || ""] || { label: style.strategy || "Other reply style", copy: "A saved conversational reply style.", icon: "message-circle" as const };
  const enough = Number(style.n) >= 3;
  return <div className="style-row"><span className="style-symbol"><Icon name={info.icon} size={21} /></span><div className="style-name"><h3>{info.label}</h3><p>{info.copy}</p></div><div className="style-count"><strong>{style.n}</strong><span>follow-ups</span></div><div className="style-change"><strong>{enough && style.mean_delta != null ? formatScore(style.mean_delta, true) : "Not enough data"}</strong><span>{enough ? `Mean estimated change · ${style.higher ?? 0} of ${style.n} follow-ups had a higher estimate` : "Fewer than 3 follow-ups · early observations"}</span></div></div>;
}

function EmptyChart() { return <div className="journal-empty"><Icon name="wind" size={31} /><h3>No saved estimates in this period</h3><p>Try a wider date range, or keep using MindMate at your own pace. Optional Twin personalization is managed in My Twin.</p><a className="link" href="/twin">Visit My Twin →</a></div>; }
function UnavailableView({ message }: { message?: string }) { return <section className="insight-card journal-empty"><Icon name="info" size={31} /><h2>Your history has not been reset</h2><p>{message || "Insights will be available when local storage can be read. We won’t replace missing data with guesses."}</p><a className="button" href="/settings">Open Settings →</a></section>; }
function formatScore(value: number, signed = false) { return `${signed && value >= 0 ? "+" : ""}${Number(value).toFixed(2)}`; }
function shortDate(value: string) { try { return new Intl.DateTimeFormat("en-GB", { day: "2-digit", month: "short", year: "numeric" }).format(new Date(value)); } catch { return "Date unavailable"; } }
function fullDate(value: string) { try { return new Intl.DateTimeFormat("en-GB", { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }).format(new Date(value)); } catch { return "Date unavailable"; } }

"""Local, descriptive Insights. No inference, learning or data writes on view."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html import escape
import math
from urllib.parse import quote

import streamlit as st

from ai_engine.icons import mask_uri
from ai_engine.navigation import PRIMARY_NAVIGATION
from ai_engine.personalization.strategies import STRATEGIES, label_for

PERIODS = {'Past 7 days': 7, 'Past 30 days': 30, 'All saved data': None}


def mark(name: str, size: int = 21) -> str:
    uri = mask_uri(name)
    return f'<span aria-hidden="true" class="mm-insight-icon" style="width:{size}px;height:{size}px;mask-image:url(\'{uri}\');-webkit-mask-image:url(\'{uri}\')"></span>'


def timestamp(value, *, short=False):
    try:
        stamp = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc).strftime('%d %b %Y' if short else '%d %b %Y · %H:%M UTC')
    except (TypeError, ValueError, OverflowError):
        return 'Date unavailable'


def load_insights(engine, period='Past 30 days', *, now=None):
    if period not in PERIODS:
        raise ValueError('Unknown insight period')
    empty = {'available': False, 'samples': [], 'sample_count': 0, 'styles': [], 'source': 'message estimates', 'error': None}
    if engine is None:
        return empty
    now = now or datetime.now(timezone.utc)
    days = PERIODS[period]
    since = (now-timedelta(days=days)).isoformat() if days else None
    try:
        result = engine.store.load_insight_records(engine.user_id, since=since, until=now.isoformat())
        return {**result, 'available': True, 'error': None}
    except Exception:
        return {**empty, 'error': 'Saved insights could not be read. Nothing was changed or deleted. Chat and Journal are still available.'}


def reflection(samples):
    """Describe two halves of the plotted data, never a health trend/forecast."""
    if len(samples)<6:
        return ('Small signals take time', 'A few messages can’t tell your whole story. There isn’t enough plotted data to compare earlier and later estimates yet.', None)
    middle = len(samples)//2
    earlier = sum(row['score'] for row in samples[:middle])/middle
    later = sum(row['score'] for row in samples[middle:])/(len(samples)-middle)
    return ('A moment of perspective', 'These averages describe the earlier and later halves of the plotted estimates—not a change in your wellbeing or proof that a reply helped.', (earlier,later))


def chart_markup(samples):
    if not samples:
        return '<div class="mm-insight-empty">'+mark('wind',31)+'<h3>No saved estimates in this period</h3><p>Try a wider date range, or keep using MindMate at your own pace. Optional Twin personalization is managed in My Twin.</p><a href="?nav=twin" target="_self">Visit My Twin →</a></div>'
    points = [(18+564*i/(len(samples)-1) if len(samples)>1 else 300,18+(1-float(row['score']))*85) for i,row in enumerate(samples)]
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 206"><path d="M18 18H582M18 103H582M18 188H582" fill="none" stroke="#e0e7f0" stroke-dasharray="4 7"/>'
    if len(points)>1:
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x,y in points)
        svg += f'<polygon points="18,188 {coords} 582,188" fill="#edf1fa"/><polyline points="{coords}" fill="none" stroke="#7c91bd" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>'
    svg += ''.join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.3" fill="#7c91bd" stroke="#fff" stroke-width="1.5"/>' for x,y in points)+'</svg>'
    return '<div class="mm-insight-plot"><div class="mm-insight-axis"><span>+1</span><span>0</span><span>−1</span></div><img alt="'+str(len(samples))+' saved language estimates on a minus-one to plus-one scale. Read exact values in the source-data table." src="data:image/svg+xml,'+quote(svg,safe='')+'"></div><div class="mm-insight-dates"><span>'+escape(timestamp(samples[0]['created_at'],short=True))+'</span><span>'+escape(timestamp(samples[-1]['created_at'],short=True))+'</span></div>'


def style_rows(styles):
    if not styles:
        return '<div class="mm-insight-empty mm-insight-empty-compact">'+mark('leaf',28)+'<h3>No scored reply styles yet</h3><p>A style needs an eligible follow-up before it appears here. There’s no success rate or “best style” to guess from an empty history.</p></div>'
    icons = {'validation':'message-circle','reframing':'sparkles','grounding':'leaf','psychoeducation':'book-open'}
    rows=[]
    for row in styles:
        sid = str(row['strategy'] or '')
        n = int(row['n'])
        short = STRATEGIES.get(sid,{}).get('short','A saved conversational reply style')
        delta = float(row['mean_delta'])
        change = f'{delta:+.2f}' if n>=3 and math.isfinite(delta) else 'Not enough data'
        detail = f'Mean estimated change · {int(row["higher"])} of {n} follow-ups had a higher estimate' if n>=3 else 'Fewer than 3 follow-ups · early observations'
        rows.append('<div class="mm-insight-style"><span class="mm-insight-style-symbol">'+mark(icons.get(sid,'message-circle'),21)+'</span><div class="mm-insight-style-name"><h3>'+escape(label_for(sid) if sid else 'Other reply style')+'</h3><p>'+escape(short)+'</p></div><div class="mm-insight-style-n"><strong>'+str(n)+'</strong><span>follow-ups</span></div><div class="mm-insight-style-change"><strong>'+escape(change)+'</strong><span>'+escape(detail)+'</span></div></div>')
    return ''.join(rows)


def render_insights_page(engine=None, *, consent_store):
    crisis = bool(st.session_state.get('mm_crisis_latch'))
    try:
        state = consent_store.get('local')
        learning = bool(state.twin_learning or state.twin_context)
    except Exception:
        learning = False
    st.markdown('<div class="mm-insight-spacer" aria-hidden="true"></div>',unsafe_allow_html=True)
    with st.container(key='mm_insights_shell'):
        st.html('<header class="mm-insight-header"><div><span class="mm-insight-mobile-brand">MindMate</span><p class="mm-insight-eyebrow">SPACE TO NOTICE, NOT TO JUDGE</p><h1>Insights</h1><p>Small patterns in what you’ve shared. Room for the whole you.</p></div><span class="mm-insight-private">'+mark('lock',16)+'Only on this device</span></header>')
        if crisis:
            st.warning('Personalized insights are paused for this conversation. These estimates cannot assess safety. Return to Chat for verified human-support resources.')
            st.html('<a class="mm-insight-button" href="?nav=chat" target="_self">Return to Chat →</a>')
        else:
            _render_content(engine,learning)
    with st.container(key='mm_mobile_nav'):
        st.html('<nav class="mm-mobile-nav" aria-label="Mobile navigation">'+''.join(f'<a href="?nav={slug}" target="_self"'+(' aria-current="page"' if slug=='insights' else '')+'>'+mark(name,20)+f'<span>{escape(label)}</span></a>' for label,slug,name in PRIMARY_NAVIGATION)+'</nav>')


def _render_content(engine, learning):
    with st.container(key='mm_insights_filters'):
        left,right = st.columns([3,2],vertical_alignment='center')
        with left:
            st.html('<div class="mm-insight-period-copy"><h2>Your recent picture</h2><p>Looking back, without keeping score.</p></div>')
        with right:
            period = st.selectbox('Date range',list(PERIODS),index=1,key='mm_insights_period',disabled=engine is None)
    view = load_insights(engine,period)
    if not view['available']:
        st.warning(view['error'] or 'Local insights are unavailable. This is not a zero score. Nothing has been deleted; you can still use Chat and Journal.')
    if getattr(engine,'recovery_info',None):
        st.html('<aside class="mm-insight-notice" role="status">'+mark('info',18)+'<p>Earlier Twin history may be missing after a local storage repair. The original file is preserved. <a href="?nav=twin" target="_self">View My Twin</a></p></aside>')
    scored = sum(int(row['n']) for row in view['styles'])
    counts = [str(view['sample_count']),str(scored),str(len(view['styles']))] if view['available'] else ['—','—','—']
    st.html('<div class="mm-insight-stats">'+''.join('<div><span>'+mark(name,21)+'</span><div><strong>'+value+'</strong><p>'+label+'</p></div></div>' for name,value,label in zip(('chart-column','message-circle','leaf'),counts,('Saved language estimates','Scored follow-ups','Reply styles observed')))+'</div>')
    if not view['available']:
        st.html('<section class="mm-insight-card mm-insight-unavailable"><h2>Your history has not been reset</h2><p>Insights will be available when local storage can be read. We won’t replace missing data with guesses.</p><a class="mm-insight-button" href="?nav=settings" target="_self">Open Settings →</a></section><div class="mm-insight-footer">Nothing was changed by opening this page.</div>')
        return
    title,description,averages = reflection(view['samples'])
    compare = '' if averages is None else '<div class="mm-insight-averages"><div><span>Earlier half</span><strong>'+f'{averages[0]:+.2f}'+'</strong></div><span aria-hidden="true">→</span><div><span>Later half</span><strong>'+f'{averages[1]:+.2f}'+'</strong></div></div>'
    chart_note = ('Latest '+str(len(view['samples']))+' '+view['source']+' · saved order, not evenly spaced time · UTC') if view['samples'] else 'No inferred scores or default model priors are shown here.'
    with st.container(key='mm_insights_overview'):
        st.html('<div class="mm-insight-grid"><section class="mm-insight-card mm-insight-trend"><div class="mm-insight-card-heading"><h2>Your words over time</h2><span>LANGUAGE ESTIMATES</span></div><p class="mm-insight-sub">Estimated from message wording, not a self-reported mood or a health measurement.</p>'+chart_markup(view['samples'])+'<p class="mm-insight-chart-note">'+escape(chart_note)+'</p></section><aside class="mm-insight-card mm-insight-reflection"><span class="mm-insight-reflection-icon">'+mark('sparkles',26)+'</span><h2>'+title+'</h2><p>'+description+'</p>'+compare+'<div class="mm-insight-gentle">You’re more than a pattern.<br>How you describe your experience matters most.</div></aside></div>')
    with st.container(key='mm_insights_styles'):
        st.html('<section class="mm-insight-card"><div class="mm-insight-card-heading"><h2>Reply styles you’ve explored</h2><span>OBSERVATIONS, NOT RATINGS</span></div><p class="mm-insight-sub">Sorted by recorded follow-ups—not effectiveness. Average change compares the before/after language estimates.</p>'+style_rows(view['styles'])+'<p class="mm-insight-method-note">A higher follow-up estimate does not prove a reply helped. Small samples, context and natural changes in wording all matter.</p></section>')
    if view['samples'] or view['styles']:
        with st.expander('Explore the source data',expanded=False):
            st.caption('No conversation text, recordings or internal model prompts are included. Charts show at most 200 recent points; counts and reply-style summaries cover the selected period.')
            if view['samples']:
                st.markdown('**Plotted language estimates**')
                st.dataframe([{'Saved at (UTC)':timestamp(row['created_at']),'Language estimate (−1 to +1)':row['score']} for row in view['samples']],hide_index=True,use_container_width=True)
            if view['styles']:
                st.markdown('**Observed reply-style pairs**')
                st.dataframe([{'Style':label_for(str(row['strategy'] or 'other')),'Follow-ups':row['n'],'Higher estimate':row['higher'],'Mean estimated change':row['mean_delta']} for row in view['styles']],hide_index=True,use_container_width=True)
    with st.expander('How to read these insights'):
        st.html('<div class="mm-insight-explainer"><h3>Signals from words, not a diagnosis</h3><p>Estimates run from −1 to +1 and describe wording, not measured feelings, stress, or mental health. They cannot predict how you will feel next.</p><h3>What’s included</h3><p>Only saved local observations in this date range. Crisis-marked follow-ups, missing scores, out-of-range values and invalid dates are excluded. Older stores without message estimates can use saved follow-up estimates instead.</p><h3>What’s uncertain</h3><p>These are associations, not clinical conclusions or evidence that a reply caused an improvement. Numerical style summaries appear after three recorded pairs; that threshold is a display rule, not scientific validation. There are no inferred diagnoses, streaks, success ratings or forecasts.</p><h3>Your privacy choices stay yours</h3><p>Opening Insights never starts a model or learns anything new. Turning learning off pauses future Chat personalization, but does not delete saved data. Video calls still need their own separate consent.</p></div>')
    st.html('<section class="mm-insight-bottom"><span>'+mark('lock',24)+'</span><div><h2>'+('Personalization is on. You’re in control.' if learning else 'Personalization is paused. That’s okay.')+'</h2><p>Previously saved patterns stay available. You can change learning in My Twin or manage local data in Settings.</p></div><a href="?nav=twin" target="_self">My Twin →</a><a href="?nav=settings" target="_self">Privacy settings →</a></section><div class="mm-insight-footer">Local observations · No clinical conclusions · Nothing new is learned by opening this page</div>')

"""Consent-aware, read-only-until-action My Twin dashboard."""
from __future__ import annotations

from datetime import datetime
from html import escape
import json
import math
from types import SimpleNamespace
from urllib.parse import quote

import streamlit as st
from ai_engine.icons import mask_uri
from ai_engine.navigation import PRIMARY_NAVIGATION
from ai_engine.personalization.strategies import label_for, STRATEGIES
from ai_engine.video_chat.storage import TwinBridge


def mark(name, size=22):
    uri = mask_uri(name)
    return f'<span aria-hidden="true" class="mm-twin-icon" style="width:{size}px;height:{size}px;mask-image:url(\'{uri}\');-webkit-mask-image:url(\'{uri}\')"></span>'


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def date_label(value):
    try:
        return datetime.fromisoformat(str(value).replace('Z', '+00:00')).strftime('%d %b %Y · %H:%M')
    except (TypeError, ValueError):
        return 'Date not available'


def load_view(engine):
    """No begin_turn, estimation, scoring or model calls from this page."""
    if engine is None:
        return dict(available=False, panel=SimpleNamespace(total_scored=0, arms={}, twin={}), samples=[], events=[], memories=[], error=None)
    try:
        panel = engine.get_panel_data()
        samples = []
        for row in engine.mood_history(limit=24):
            score = number(row.get('score'))
            if score is not None:
                samples.append({'score': max(-1., min(1., score)), 'created_at': row.get('created_at')})
        # Crisis turns are never shown as personalization successes.
        events = [row for row in engine.journey_events(limit=16) if not row.get('was_crisis')]
        memories = sorted(TwinBridge(engine).list(), key=lambda item: item['id'], reverse=True)
        return dict(available=True, panel=panel, samples=samples, events=events, memories=memories, error=None)
    except Exception:
        return dict(available=False, panel=SimpleNamespace(total_scored=0, arms={}, twin={}), samples=[], events=[], memories=[], error='Saved Twin data could not be read. Nothing was deleted. You can still use Chat and Journal.')


def chart_markup(samples):
    values = [row['score'] for row in samples]
    if not values:
        return '<div class="mm-twin-empty"><span>'+mark('wind',30)+'</span><h3>No check-in signals yet</h3><p>Language-based estimates appear only after eligible, opted-in conversations. There’s no score to reach.</p></div>'
    width, height, pad = 600, 180, 18
    points = [(pad + (width-2*pad)*(i/max(len(values)-1,1)), pad+(1-value)*(height-2*pad)/2) for i,value in enumerate(values)]
    path = ' '.join(f'{x:.1f},{y:.1f}' for x,y in points)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"><path d="M18 18H582M18 90H582M18 162H582" stroke="#e1e7f1" stroke-dasharray="4 6"/>'
    if len(points)>1:
        svg += f'<polyline points="{path}" fill="none" stroke="#7088bc" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
    svg += ''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#7088bc" stroke="#fff" stroke-width="2"/>' for x,y in points)+'</svg>'
    return '<div class="mm-twin-chart"><div class="mm-twin-axis"><span>Lighter</span><span>Neutral</span><span>Heavier</span></div><img src="data:image/svg+xml,'+quote(svg,safe='')+'" alt="'+str(len(values))+' saved language-based estimates, from minus one to plus one. See the table below for values."></div><p class="mm-twin-chart-note">Latest '+str(len(values))+' saved estimates · message order, not a continuous health measurement</p>'


def styles_markup(arms):
    rows = []
    for sid, values in (arms or {}).items():
        n = number(values.get('n'))
        if n is None or n<=0:
            continue
        delta = number(values.get('mean_delta'))
        label = label_for(sid) if sid in STRATEGIES else str(values.get('label') or sid)
        detail = 'Not enough follow-ups to interpret' if n<2 or delta is None else f'Average estimated change {delta:+.2f} · association only'
        rows.append((n, '<div class="mm-twin-style"><span class="mm-twin-style-mark">'+mark('message-circle',18)+'</span><div><strong>'+escape(label)+'</strong><p>'+escape(detail)+'</p></div><span class="mm-twin-count">'+str(int(n))+' follow-ups</span></div>'))
    if not rows:
        return '<div class="mm-twin-empty"><span>'+mark('leaf',30)+'</span><h3>Still getting to know your preferences</h3><p>With your permission, Twin can notice which reply styles line up with helpful follow-ups. No style is ranked without observations.</p></div>'
    return ''.join(row for _,row in sorted(rows,key=lambda row:row[0],reverse=True))


def _learning_changed(store):
    enabled = bool(st.session_state.mm_twin_learning_choice)
    try:
        changes = {'twin_learning': enabled}
        if not enabled:
            changes['twin_context'] = False
        state = store.update('local', **changes)
        st.session_state.mm_consent_state = state
        # The Settings widget must initialize from the newly saved choice.
        st.session_state.pop('mm_setting_twin_learning', None)
        st.session_state.mm_twin_consent_error = ''
    except Exception:
        st.session_state.mm_twin_consent_error = 'Your choice could not be saved. The previous privacy setting is unchanged.'
        st.session_state.mm_twin_learning_choice = bool(store.get('local').twin_learning)


def render_twin_page(engine=None, *, consent_store):
    crisis = bool(st.session_state.get('mm_crisis_latch'))
    consent = consent_store.get('local')
    learning = bool(consent.twin_learning or consent.twin_context)
    st.markdown('<div class="mm-twin-top-spacer" aria-hidden="true"></div>', unsafe_allow_html=True)
    with st.container(key='mm_twin_shell'):
        status = 'Safety pause' if crisis else 'Learning enabled' if learning else 'Learning paused'
        st.html('<header class="mm-twin-header"><div><span class="mm-twin-mobile-brand">MindMate</span><p class="mm-twin-eyebrow">A LITTLE MORE UNDERSTANDING</p><h1>My Twin</h1><p>A reflection of what you choose to share. Always a work in progress.</p></div><span class="mm-twin-status">'+mark('lock',16)+escape(status)+'</span></header>')
        if crisis:
            st.warning('Personalized insights are paused for this conversation. My Twin does not assess safety or replace human support. Open Chat for verified support resources.')
            st.html('<a class="mm-twin-button" href="?nav=chat" target="_self">Return to Chat →</a>')
        else:
            _render_body(engine, consent_store, learning)
    with st.container(key='mm_mobile_nav'):
        st.html('<nav class="mm-mobile-nav" aria-label="Mobile navigation">'+''.join(f'<a href="?nav={slug}" target="_self"'+(' aria-current="page"' if slug=='twin' else '')+'>'+mark(name,20)+f'<span>{escape(label)}</span></a>' for label,slug,name in PRIMARY_NAVIGATION)+'</nav>')


def _render_body(engine, store, learning):
    view = load_view(engine)
    if view['error']:
        st.warning(view['error'])
    elif not view['available']:
        st.warning('Local Twin storage is unavailable. Nothing new is being learned. Chat and your other pages remain available.')
    recovery = getattr(engine, 'recovery_info', None)
    if recovery:
        notice = 'Earlier Twin history could not be fully read. The original file is preserved; a separate local store is active.' if recovery.get('unavailable_tables') else 'Twin storage was repaired into a separate local store. The original file is preserved.'
        st.html('<aside class="mm-twin-notice" role="status">'+mark('info',19)+'<p>'+notice+'</p></aside>')
    with st.container(key='mm_twin_welcome'):
        st.html('<div class="mm-twin-welcome-copy"><span class="mm-twin-orbit">'+mark('brain',38)+'</span><div><h2>Your patterns, not a label.</h2><p>Your Twin connects small pieces of conversation to help make support feel more personal. It doesn’t diagnose you, read your mind, or know how you feel.</p></div></div>')
        st.session_state.mm_twin_learning_choice = learning
        st.toggle('Allow Twin personalization', key='mm_twin_learning_choice', on_change=_learning_changed, args=(store,), disabled=not view['available'], help='Optional local reply-style learning. Turning this off stops future use; it does not delete previously saved Twin data.')
        st.caption('Off means no new Chat personalization. Saved history remains below. Video Chat always asks for its own permission.')
        if st.session_state.get('mm_twin_consent_error'):
            st.error(st.session_state.mm_twin_consent_error)
    panel = view['panel']
    counts = [str(max(0,int(panel.total_scored or 0))),str(len(view['memories'])),str(len(view['samples']))] if view['available'] else ['—','—','—']
    st.html('<div class="mm-twin-stats">'+''.join('<div><span>'+mark(name,20)+'</span><strong>'+value+'</strong><p>'+label+'</p></div>' for name,value,label in zip(('message-circle','book-open','chart-column'),counts,('Scored follow-ups','Reviewed video memories','Recent language estimates')))+'</div>')
    overview, memories, about = st.tabs(['Your patterns','Saved memories','About your Twin'])
    with overview:
        with st.container(key='mm_twin_overview'):
            st.html('<div class="mm-twin-grid"><section class="mm-twin-card"><h2>Your check-in signals</h2><p class="mm-twin-sub">Estimated from words, not a self-reported mood or a clinical assessment.</p>'+chart_markup(view['samples'])+'</section><section class="mm-twin-card"><h2>Reply styles you’ve explored</h2><p class="mm-twin-sub">Past associations, not proof that a style works.</p>'+styles_markup(panel.arms)+'</section></div>')
            if view['samples']:
                with st.expander('View underlying estimates'):
                    st.dataframe([{'When saved': date_label(row['created_at']), 'Language estimate (−1 to +1)': row['score']} for row in view['samples']],hide_index=True,use_container_width=True)
            st.html('<section class="mm-twin-card mm-twin-journey"><h2>Recent conversation activity</h2>'+_activity_markup(view['events'])+'</section>')
            if panel.twin.get('last_context'):
                with st.expander('Technical details · uncertain model estimates'):
                    st.caption('Internal state coordinates and uncertainty are experimental estimates, not measured stress, energy or mental health. Default priors are not shown as observations.')
                    st.json({key: panel.twin.get(key) for key in ('state_names','state_mean','uncertainty','strategy_effectiveness')})
    with memories:
        _render_memories(engine, view['memories'])
    with about:
        st.html('<section class="mm-twin-card mm-twin-about"><h2>A companion to your reflection</h2><h3>What it can notice</h3><p>With permission, local estimates from your follow-up messages can be associated with reply styles. A small number of observations is uncertain; it cannot establish cause and effect.</p><h3>What it can’t know</h3><p>Scores are not a diagnosis, a health measurement, or proof that you’re getting better or worse. Camera estimates are never used to decide whether someone is in crisis.</p><h3>Your memories are your choice</h3><p>Video summaries enter Twin only after a separate, eligible, non-crisis call and your explicit review. Deleting a saved summary removes that item, not unrelated learned associations. This page never starts a model or records media.</p><h3>When you switch learning off</h3><p>Future Chat personalization stops. Previously saved information remains until deleted. Manage resets in Settings; Journal memories and Chat history have separate controls.</p><a href="?nav=settings" target="_self">Privacy & data settings →</a></section>')
    st.html('<div class="mm-twin-footer">Stored on this device · Optional personalization · Associations, never clinical conclusions</div>')


def _activity_markup(events):
    if not events:
        return '<div class="mm-twin-empty mm-twin-empty-small"><h3>Your story can start anywhere.</h3><p>No eligible conversation activity is saved here yet. Continue at your own pace.</p><a class="mm-twin-button" href="?nav=chat" target="_self">Open Chat →</a></div>'
    rows = []
    for event in reversed(events):
        sid = str(event.get('strategy') or '')
        label = label_for(sid) if sid in STRATEGIES else 'Supportive reply'
        delta = number(event.get('mood_delta'))
        detail = f'Estimated follow-up change {delta:+.2f}' if delta is not None else 'Waiting for a follow-up · not scored as an improvement'
        rows.append('<div class="mm-twin-activity"><span>'+mark('message-circle',19)+'</span><div><strong>'+escape(label)+'</strong><p>'+escape(detail)+'</p></div><time>'+escape(date_label(event.get('created_at')))+'</time></div>')
    return ''.join(rows)


def _summary(item):
    payload = item.get('payload')
    value = payload.get('summary') if isinstance(payload, dict) else None
    return value if isinstance(value, str) else None


def _render_memories(engine, memories):
    st.html('<div class="mm-twin-memory-heading"><h2>What you chose to keep</h2><p>Only explicitly reviewed video summaries appear here. These are memories, not clinical findings.</p></div>')
    if not memories:
        st.html('<section class="mm-twin-card"><div class="mm-twin-empty"><span>'+mark('book-open',32)+'</span><h3>No saved Twin memories yet</h3><p>You don’t need to save anything to use MindMate. After an eligible Video Chat, you can choose a summary to remember.</p><a class="mm-twin-button" href="?nav=video-chat" target="_self">Open Video Chat →</a></div></section>')
        return
    search = st.text_input('Search saved memories', key='mm_twin_search', placeholder='Find a word or phrase…')
    filtered = [item for item in memories if search.casefold() in (_summary(item) or '').casefold()]
    st.caption(f'{len(filtered)} of {len(memories)} saved memories')
    cap = st.selectbox('Memories to show', sorted({10,25,100,len(filtered)}), key='mm_twin_memory_limit') if len(filtered)>10 else 10
    for item in filtered[:cap]:
        with st.container(key=f'mm_twin_memory_{int(item["id"])}'):
            st.html('<p class="mm-twin-memory-date">Reviewed video memory · '+escape(date_label(item.get('created_at')))+'</p><p class="mm-twin-memory-text">'+escape(_summary(item) or 'This summary could not be read. Its original local record has not been changed.')+'</p>')
            with st.popover('Delete memory', icon=':material/delete_outline:'):
                st.write('Remove this saved summary from Twin? Your Journal copy and other learning are not deleted.')
                if st.button('Delete this memory',key=f'mm_twin_delete_{int(item["id"])}'):
                    try:
                        if not TwinBridge(engine).delete(int(item['id'])):
                            st.error('This memory was not found. Refresh to review the latest list.')
                        else:
                            st.rerun()
                    except Exception:
                        st.error('This memory could not be deleted. Nothing else was changed.')
    if not filtered:
        st.info('No memories match that search. Try a different word.')
    exported = [{'saved_at': row.get('created_at'), 'summary': _summary(row)} for row in memories]
    st.download_button('Export saved memories',data=json.dumps(exported,ensure_ascii=False,indent=2),file_name='mindmate-twin-memories.json',mime='application/json',key='mm_twin_export')

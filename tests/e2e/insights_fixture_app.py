"""Synthetic local Insights records. This fixture never runs in production."""
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import streamlit as st
from ai_engine.chat.consent import ConsentStore
from ai_engine.insights_page import render_insights_page
from ai_engine.personalization.runtime import open_local_engine
from ai_engine.navigation import PRIMARY_NAVIGATION
from ai_engine.ui_theme import inject_css,render_sidebar_brand,render_navbar,render_privacy_badge

DATA=Path(os.environ['MINDMATE_UI_TEST_DIR'])
mode=str(st.query_params.get('test') or 'populated')
st.query_params['nav']='insights'
st.set_page_config(layout='wide',page_title='Insights synthetic fixture',initial_sidebar_state='expanded')
inject_css()
with st.sidebar:
    render_sidebar_brand()
    render_navbar([label for label,_,_ in PRIMARY_NAVIGATION],'Insights',{label:slug for label,slug,_ in PRIMARY_NAVIGATION})
    render_privacy_badge()

@st.cache_resource
def fixture_engine(mode):
    if mode=='unavailable':return None
    path=DATA/(mode+'.db')
    if mode=='recovery':path.write_bytes(b'Synthetic unreadable SQLite fixture')
    engine=open_local_engine(str(path),async_updates=False)
    if mode=='populated':
        now=datetime.now(timezone.utc)-timedelta(minutes=1)
        with sqlite3.connect(path) as connection:
            for days,score in [(6,-.3),(5,-.05),(4,.1),(3,-.2),(2,.2),(1,.05),(15,.35),(20,.1),(60,0),(61,-.3)]:
                connection.execute('INSERT INTO mood_samples(user_id,score,strategy,snippet,created_at) VALUES(?,?,?,?,?)',('local',score,'grounding','Synthetic text that must never appear in Insights',(now-timedelta(days=days)).isoformat()))
            for strategy,before,after,days,crisis in [('grounding',-.2,0,2,0)]*4+[('validation',0,.1,2,0)]*2+[('psychoeducation',-.1,.1,60,0),('safety',-.8,.9,1,1)]:
                connection.execute('INSERT INTO interactions(user_id,strategy,mood_before,mood_after,mood_delta,reward,was_crisis,created_at) VALUES(?,?,?,?,?,?,?,?)',('local',strategy,before,after,999,1,crisis,(now-timedelta(days=days)).isoformat()))
    return engine

st.session_state.mm_crisis_latch=mode=='crisis'
render_insights_page(fixture_engine(mode),consent_store=ConsentStore(DATA/'consent.json'))

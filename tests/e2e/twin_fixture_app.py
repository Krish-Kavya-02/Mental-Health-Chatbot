"""Disposable local Twin data; never loaded by the production entry point."""
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import streamlit as st
from ai_engine.chat.consent import ConsentStore
from ai_engine.personalization.runtime import open_local_engine
from ai_engine.twin_page import render_twin_page
from ai_engine.ui_theme import inject_css,render_sidebar_brand,render_navbar,render_privacy_badge
from ai_engine.video_chat.storage import TwinBridge
from ai_engine.navigation import PRIMARY_NAVIGATION

DATA=Path(os.environ['MINDMATE_UI_TEST_DIR'])
mode=str(st.query_params.get('test') or 'populated')
st.query_params['nav']='twin'
st.set_page_config(layout='wide',page_title='Twin test fixture',initial_sidebar_state='expanded')
inject_css()
with st.sidebar:
    render_sidebar_brand()
    render_navbar([label for label,_,_ in PRIMARY_NAVIGATION],'My Twin',{label:slug for label,slug,_ in PRIMARY_NAVIGATION})
    render_privacy_badge()

@st.cache_resource
def fixture_engine(mode):
    path=DATA/(mode+'.db')
    if mode=='unavailable':
        return None
    if mode=='recovery':
        path.write_bytes(b'Test-only unreadable SQLite fixture')
    engine=open_local_engine(str(path),async_updates=False)
    if mode=='populated':
        for score in (-.4,-.1,.15,.05,.3,.4):
            engine.store.record_mood_sample(engine.user_id,score,'Synthetic check-in','grounding')
        for before,after in ((-.4,-.1),(-.1,.15),(.05,.3)):
            engine.store.record_interaction(engine.user_id,'grounding',before,after,after-before,1)
        engine.store.save_arm(engine.user_id,'grounding',4,1,3,3,.8)
        TwinBridge(engine).save('synthetic-1','A synthetic reviewed memory about a walk.',{})
        TwinBridge(engine).save('synthetic-2','A synthetic reviewed memory about taking a quiet break.',{})
    return engine

st.session_state.mm_crisis_latch=mode=='crisis'
render_twin_page(fixture_engine(mode),consent_store=ConsentStore(DATA/'consent.json'))

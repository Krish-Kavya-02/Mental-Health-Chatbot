"""Disposable synthetic Journal data. No real account, provider or media."""
from datetime import date,timedelta
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import streamlit as st
from ai_engine.chat.notes import LocalNotesStore
from ai_engine.journal_page import render_journal_page
from ai_engine.life_map.models import LifeEvent,PatternResult
from ai_engine.life_map.service import LifeMapService
from ai_engine.navigation import PRIMARY_NAVIGATION
from ai_engine.personalization.engine import AdaptiveInterventionEngine
from ai_engine.ui_theme import inject_css,render_sidebar_brand,render_navbar,render_privacy_badge
from ai_engine.video_chat.storage import TwinBridge

DATA=Path(os.environ['MINDMATE_UI_TEST_DIR'])
mode=str(st.query_params.get('test') or 'populated')
st.query_params['nav']='journal'
st.set_page_config(layout='wide',page_title='Journal synthetic fixture',initial_sidebar_state='expanded')
inject_css()
with st.sidebar:
    render_sidebar_brand()
    render_navbar([label for label,_,_ in PRIMARY_NAVIGATION],'Journal',{label:slug for label,slug,_ in PRIMARY_NAVIGATION})
    render_privacy_badge()

class NoExtractor:
    def extract(self,*args,**kwargs):raise AssertionError('Journal must not extract private writing')

@st.cache_resource
def fixtures(mode):
    path=DATA/(mode+'.db')
    notes_path=DATA/(mode+'-notes.db')
    if mode=='unavailable':return None,None,notes_path
    service=LifeMapService(str(path),extractor=NoExtractor())
    engine=AdaptiveInterventionEngine(db_path=str(DATA/(mode+'-twin.db')))
    if mode in {'populated','crisis'}:
        for i in range(13 if mode=='populated' else 1):
            service.save_journal_entry(title=f'Fixture reflection {i}',body=f'Synthetic private writing number {i}. No personal history is used.',entry_date=(date.today()-timedelta(days=i)).isoformat(),feeling='Mixed' if i%2==0 else None)
        event=LifeEvent('exam','Synthetic exam to review','A quoted synthetic fact',.8,event_date=(date.today()-timedelta(days=1)).isoformat())
        event_id=service.store.add_event(service.user_id,event)
        service._schedule_for_event(event_id,event)
        service.store.save_patterns(service.user_id,[PatternResult('event:exam','exam',.1,.8,.9,-.3,.4,12,6,'no_clear_pattern','No clear synthetic association.',[event_id])])
        with LocalNotesStore(notes_path) as store:
            store.create('Video check-in','A synthetic reviewed Journal video summary.')
            store.create('MindMate reply','A different synthetic Chat note; not a video summary.')
        TwinBridge(engine).save('fixture','A separate synthetic reviewed Twin summary.',{})
    return service,engine,notes_path

service,engine,notes_path=fixtures(mode)
st.session_state.mm_crisis_latch=mode=='crisis'
render_journal_page(service,engine=engine,notes_path=notes_path)

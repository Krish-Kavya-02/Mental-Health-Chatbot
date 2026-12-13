from datetime import date
import json
from pathlib import Path
import sqlite3

import pytest

from ai_engine.chat.notes import LocalNotesStore
from ai_engine.journal_page import export_entries
from ai_engine.life_map.models import LifeEvent
from ai_engine.life_map.service import LifeMapService


class NoExtractor:
    def extract(self,*args,**kwargs):raise AssertionError('Private writing must never be extracted')


@pytest.fixture
def service(tmp_path):
    return LifeMapService(str(tmp_path/'life.db'),extractor=NoExtractor())


def save(service, **changes):
    return service.save_journal_entry(**{'title':'A synthetic page','body':'A private synthetic reflection','entry_date':date.today().isoformat(),**changes})


def test_private_crud_is_separate_from_consent_extraction_and_other_users(service):
    entry=save(service,feeling='Mixed')
    assert not service.consented and service.memories()==[]
    other=LifeMapService(service.store.db_path,user_id='other',extractor=NoExtractor())
    assert other.journal_entries()['count']==0
    assert not other.delete_journal_entry(entry['id'],expected_updated_at=entry['updated_at'])
    assert not other.update_journal_entry(entry['id'],expected_updated_at=entry['updated_at'],title='Wrong user',body='Wrong user',entry_date=entry['entry_date'],feeling=None)
    assert service.update_journal_entry(entry['id'],expected_updated_at=entry['updated_at'],title='Revised',body='Changed writing',entry_date=entry['entry_date'],feeling='Okay')
    assert not service.delete_journal_entry(entry['id'],expected_updated_at=entry['updated_at'])
    current=service.store.get_journal_entry(service.user_id,entry['id'])
    assert service.delete_journal_entry(entry['id'],expected_updated_at=current['updated_at'])
    assert service.journal_entries()['count']==0
    with sqlite3.connect(service.store.db_path) as connection:
        for table in ('life_messages','life_mood_samples','life_events','life_consent'):
            assert connection.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]==0


@pytest.mark.parametrize('fields',[{'body':'  '},{'body':'a'*20001},{'title':'a'*121},{'feeling':'inferred diagnosis'},{'entry_date':'20260231'},{'entry_date':'20261020'}])
def test_invalid_entries_are_rejected_without_writes(service,fields):
    with pytest.raises(ValueError):save(service,**fields)
    assert service.journal_entries()['count']==0


def test_literal_search_filters_pagination_and_export(service):
    for index in range(23):save(service,title=f'Page {index}',body='100%_ literal text' if index==0 else 'Synthetic writing',feeling='Mixed' if index==0 else None,entry_date='2026-01-01' if index==0 else '2026-02-01')
    result=service.journal_entries(limit=10,offset=20)
    assert result['count']==23 and len(result['entries'])==3
    assert service.journal_entries(query='%_')['count']==1
    assert service.journal_entries(since='2026-02-01')['count']==22
    assert service.journal_entries(feeling='Mixed')['count']==1
    exported=json.loads(export_entries(service,{'query':'','since':None,'until':None,'feeling':None}))
    assert len(exported['entries'])==23
    assert 'user_id' not in exported['entries'][0] and 'source_note_id' not in exported['entries'][0]


def test_chat_journal_button_saves_privately_and_is_idempotent(service,monkeypatch):
    import ai_engine.chat_page as chat
    messages=[]
    monkeypatch.setattr(chat.st,'toast',lambda message:messages.append(message))
    note={'id':7,'title':'Saved conversation note','body':'Synthetic selected text'}
    chat._add_note_to_journal(note,service)
    chat._add_note_to_journal(note,service)
    assert service.journal_entries()['count']==1
    assert service.journal_entries()['entries'][0]['source']=='chat_note'
    assert not service.consented and service.memories()==[]
    assert all('privately' in message for message in messages)


def test_video_title_query_and_revision_guard_preserve_other_notes(tmp_path):
    with LocalNotesStore(tmp_path/'notes.db') as store:
        video=store.create('Video check-in','A reviewed synthetic summary')
        store._connection.executemany('INSERT INTO notes(title,body,created_at,updated_at) VALUES(?,?,?,?)',[('MindMate reply','Other chat note','2026-01-01','2026-01-01')]*1005)
        store._connection.commit()
        assert [row.id for row in store.list_by_title('Video check-in')]==[video.id]
        changed=store.update(video.id,body='Corrected synthetic summary')
        assert not store.delete_if_unchanged(video.id,title='Video check-in',updated_at=video.updated_at)
        assert store.delete_if_unchanged(video.id,title='Video check-in',updated_at=changed.updated_at)
        assert len(store.list(limit=1000))==1000


def test_context_correction_refreshes_followups_and_user_scope(service):
    event=LifeEvent('exam','Old synthetic exam','Synthetic evidence',.8,event_date='2025-01-01')
    event_id=service.store.add_event(service.user_id,event)
    service._schedule_for_event(event_id,event)
    service.store.cache(service.user_id,'fixture',{'text':'cached'},[event_id])
    assert service.correct_event(event_id,description='Corrected synthetic exam',event_date='2027-03-04',deadline=None,relationship=None,concern=None)
    assert not service.due_followups('2026-01-01T00:00:00+00:00')
    due=service.due_followups('2028-01-01T00:00:00+00:00')
    assert len(due)==1 and 'Corrected synthetic exam' in due[0]['question']
    other=LifeMapService(service.store.db_path,user_id='other')
    assert not other.mark_followup_notified(due[0]['id'])
    assert service.mark_followup_notified(due[0]['id'])
    assert not service.due_followups('2028-01-01T00:00:00+00:00')


def fixture_app(tmp_path,unavailable=False):
    from streamlit.testing.v1 import AppTest
    code=f'''
from ai_engine.life_map.service import LifeMapService
from ai_engine.journal_page import render_journal_page
service=None if {unavailable!r} else LifeMapService({str(tmp_path/'life.db')!r})
render_journal_page(service,notes_path={str(tmp_path/'notes.db')!r})
'''
    return AppTest.from_string(code,default_timeout=20).run()


def markup(app):return '\n'.join(getattr(item.proto,'body','') for item in app.get('html'))
def button(app,label):return next(item for item in app.button if item.label==label)
def input(app,label):return next(item for item in app.text_input if item.label==label)


def test_empty_journal_and_save_edit_delete_ui(tmp_path):
    app=fixture_app(tmp_path)
    assert not app.exception
    assert 'Your first page can be a small one' in markup(app)
    assert [tab.label for tab in app.get('tab')]==['Your entries','Saved context','Video check-ins']
    button(app,'New entry').click().run()
    assert not app.exception
    button(app,'Save entry').click().run()
    assert app.error and LifeMapService(str(tmp_path/'life.db')).journal_entries()['count']==0
    input(app,'Title (optional)').set_value('Synthetic <script>title</script>')
    app.text_area[0].set_value('A synthetic journal body <img src=x onerror=alert(1)>')
    button(app,'Save entry').click().run()
    assert not app.exception
    assert '&lt;script&gt;title&lt;/script&gt;' in markup(app)
    assert '<img src=x onerror' not in markup(app)
    assert not LifeMapService(str(tmp_path/'life.db')).consented
    button(app,'Edit entry').click().run()
    app.text_area[0].set_value('Revised synthetic writing')
    button(app,'Save changes').click().run()
    assert not app.exception and 'Revised synthetic writing' in markup(app)
    button(app,'Delete this entry').click().run()
    assert not app.exception
    assert LifeMapService(str(tmp_path/'life.db')).journal_entries()['count']==0


def test_unavailable_is_not_an_empty_history(tmp_path):
    app=fixture_app(tmp_path,unavailable=True)
    assert not app.exception
    assert button(app,'New entry').disabled
    assert '>—<' in markup(app)
    assert 'Your first page can be a small one' not in markup(app)


def test_crisis_keeps_private_writing_but_never_queries_context_or_twin(tmp_path):
    from streamlit.testing.v1 import AppTest
    code=f'''
import streamlit as st
from ai_engine.journal_page import render_journal_page
class PrivateOnly:
    def journal_entries(self,**kwargs):return {{'count':0,'entries':[]}}
    def memories(self):raise AssertionError('No context during crisis')
class NoTwin:
    @property
    def store(self):raise AssertionError('No Twin reads during crisis')
st.session_state.mm_crisis_latch=True
render_journal_page(PrivateOnly(),engine=NoTwin(),notes_path={str(tmp_path/'notes.db')!r})
'''
    app=AppTest.from_string(code).run()
    assert not app.exception
    assert not button(app,'New entry').disabled
    assert not app.toggle
    assert 'Paused' in markup(app)


def test_actual_journal_legacy_bookmark_uses_canonical_sidebar():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'ai_engine/app.py'),default_timeout=30)
    app.query_params['nav']='life-map'
    app.run()
    assert not app.exception
    assert app.session_state['nav']=='Journal'
    assert 'mm-journal-header' in markup(app)
    css='\n'.join(item.value for item in app.markdown)
    assert 'mm_journal_shell' in css and '--mm-sidebar-width:218px' in css

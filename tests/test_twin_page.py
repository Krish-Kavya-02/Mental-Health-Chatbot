from pathlib import Path
import sqlite3
from types import SimpleNamespace

from ai_engine.chat.consent import ConsentStore
from ai_engine.personalization.engine import AdaptiveInterventionEngine
from ai_engine.personalization.runtime import open_local_engine
from ai_engine.twin_page import chart_markup, load_view, styles_markup
from ai_engine.video_chat.storage import TwinBridge


def markup(app):
    return '\n'.join(getattr(item.proto, 'body', '') for item in app.get('html'))


def fixture_app(tmp_path, *, crisis=False, unavailable=False):
    from streamlit.testing.v1 import AppTest
    code = f'''
import streamlit as st
from ai_engine.chat.consent import ConsentStore
from ai_engine.personalization.runtime import open_local_engine
from ai_engine.twin_page import render_twin_page
st.session_state.mm_crisis_latch = {crisis!r}
engine = None if {unavailable!r} else open_local_engine({str(tmp_path/'twin.db')!r}, async_updates=False)
render_twin_page(engine, consent_store=ConsentStore({str(tmp_path/'consent.json')!r}))
'''
    return AppTest.from_string(code, default_timeout=20).run()


def test_empty_page_is_truthful_and_learning_requires_choice(tmp_path):
    app = fixture_app(tmp_path)
    assert not app.exception
    assert 'No check-in signals yet' in markup(app)
    assert 'No saved Twin memories yet' in markup(app)
    assert 'Learning paused' in markup(app)
    assert 'state_mean' not in markup(app)
    assert [tab.label for tab in app.get('tab')] == ['Your patterns','Saved memories','About your Twin']
    store = ConsentStore(tmp_path/'consent.json')
    assert not store.get('local').twin_learning
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert store.get('local').twin_learning
    app.toggle[0].set_value(False).run()
    assert not store.get('local').twin_enabled


def test_unavailable_is_not_presented_as_zero_observations(tmp_path):
    app = fixture_app(tmp_path, unavailable=True)
    assert not app.exception
    assert app.toggle[0].disabled
    assert any('unavailable' in item.value for item in app.warning)
    assert '>—<' in markup(app)


def test_crisis_hides_personalized_data_and_controls(tmp_path):
    app = fixture_app(tmp_path, crisis=True)
    assert not app.exception
    assert 'Safety pause' in markup(app)
    assert 'mm-twin-stats' not in markup(app)
    assert not list(app.toggle)
    assert not list(app.get('tab'))
    assert not (tmp_path/'twin.db').exists() or sqlite3.connect(tmp_path/'twin.db').execute('select count(*) from twin_events').fetchone()[0] == 0


def test_reviewed_memories_escape_html_and_delete_only_selected(tmp_path):
    engine = AdaptiveInterventionEngine(db_path=str(tmp_path/'twin.db'))
    bridge = TwinBridge(engine)
    first = bridge.save('fixture-1','First reviewed memory <script>not executed</script>',{})
    second = bridge.save('fixture-2','Second reviewed memory',{})
    unrelated = engine.store.record_twin_event(engine.user_id,'outcome',{'strategy':'grounding'})
    engine.close()
    app = fixture_app(tmp_path)
    assert not app.exception
    assert '&lt;script&gt;not executed&lt;/script&gt;' in markup(app)
    assert '<script>not executed</script>' not in markup(app)
    app.text_input[0].set_value('First').run()
    assert 'Second reviewed memory' not in markup(app)
    next(button for button in app.button if button.key==f'mm_twin_delete_{first}').click().run()
    assert not app.exception
    check = open_local_engine(str(tmp_path/'twin.db'),async_updates=False)
    assert [row['id'] for row in TwinBridge(check).list()] == [second]
    assert any(row['id']==unrelated for row in check.twin_events())
    check.close()


def test_dashboard_uses_stored_values_not_estimators_or_prior_rankings(tmp_path):
    engine = AdaptiveInterventionEngine(db_path=str(tmp_path/'twin.db'))
    engine.store.record_mood_sample(engine.user_id,0.35,'private snippet','grounding')
    engine.store.record_interaction(engine.user_id,'grounding',-0.2,0.35,0.55,1)
    view = load_view(engine)
    assert view['samples'][0]['score'] == 0.35
    assert 'private snippet' not in str(view['samples'])
    assert engine.store.load_mood_samples(engine.user_id)[0]['score'] == 0.35
    assert 'polyline' not in chart_markup([])
    assert '<img' in chart_markup(view['samples'])
    assert 'No style is ranked' in styles_markup({'grounding':{'n':0,'p_positive_mean':0.99}})
    assert 'follow-ups' in styles_markup({'grounding':{'n':4,'mean_delta':0.1}})
    engine.close()


def test_invalid_numeric_values_and_crisis_events_are_filtered():
    fake = SimpleNamespace(
        get_panel_data=lambda: SimpleNamespace(total_scored=0,arms={},twin={}),
        mood_history=lambda **_: [{'score':float('nan')},{'score':'bad'},{'score':2,'created_at':'bad'}],
        journey_events=lambda **_: [{'was_crisis':True},{'was_crisis':False}],
        user_id='fixture',
        store=SimpleNamespace(load_twin_events=lambda *_,**__: []),
    )
    view = load_view(fake)
    assert view['samples'] == [{'score':1.,'created_at':'bad'}]
    assert view['events'] == [{'was_crisis':False}]


def test_recovery_preserves_corrupt_original_and_reuses_separate_store(tmp_path):
    original = tmp_path/'personalization.db'
    damaged = b'not a SQLite database: test-only bytes'
    original.write_bytes(damaged)
    engine = open_local_engine(str(original),async_updates=False)
    assert original.read_bytes() == damaged
    backup = tmp_path/'twin-recovery'/engine.recovery_info['backup']
    assert backup.read_bytes() == damaged
    assert engine.recovery_info['unavailable_tables']
    TwinBridge(engine).save('fixture','New explicitly reviewed summary',{})
    engine.close()
    reopened = open_local_engine(str(original),async_updates=False)
    assert len(TwinBridge(reopened).list()) == 1
    assert len(list((tmp_path/'twin-recovery').glob('*-original-*'))) == 1
    assert original.read_bytes() == damaged
    reopened.close()


def test_recovery_salvages_readable_tables_without_changing_source(tmp_path,monkeypatch):
    import ai_engine.personalization.runtime as runtime
    original = tmp_path/'personalization.db'
    engine = AdaptiveInterventionEngine(db_path=str(original))
    TwinBridge(engine).save('fixture','Salvageable reviewed summary',{})
    engine.close()
    before = original.read_bytes()
    actual = runtime._healthy
    monkeypatch.setattr(runtime,'_healthy',lambda path: False if Path(path)==original else actual(path))
    recovered = runtime.open_local_engine(str(original),async_updates=False)
    assert len(TwinBridge(recovered).list()) == 1
    assert original.read_bytes() == before
    assert recovered.recovery_info['recovered_rows']['twin_events'] == 1
    recovered.close()


def test_existing_corrupt_recovery_is_never_overwritten(tmp_path):
    import pytest
    original = tmp_path/'personalization.db'
    original.write_bytes(b'broken original')
    folder = tmp_path/'twin-recovery'
    folder.mkdir()
    recovered = folder/'personalization-recovered.db'
    recovered.write_bytes(b'earlier unfinished recovery')
    with pytest.raises(RuntimeError,match='unfinished'):
        open_local_engine(str(original),async_updates=False)
    assert original.read_bytes() == b'broken original'
    assert recovered.read_bytes() == b'earlier unfinished recovery'


def test_old_summaries_remain_available_past_replay_limit_and_other_users_are_excluded(tmp_path):
    engine = AdaptiveInterventionEngine(db_path=str(tmp_path/'twin.db'))
    bridge = TwinBridge(engine)
    original = bridge.save('older-fixture','An older reviewed summary',{})
    with sqlite3.connect(tmp_path/'twin.db') as connection:
        connection.executemany('INSERT INTO twin_events (user_id,event_type,payload_json,created_at) VALUES (?,?,?,?)', [('local','outcome','{}','2026-01-01')] * 1005)
    engine.store.ensure_user('other-fixture-user')
    engine.store.record_twin_event('other-fixture-user','video_summary',{'summary':'Not this user'})
    assert [row['id'] for row in bridge.list()] == [original]
    recent = engine.twin_events(limit=2)
    assert len(recent) == 2 and recent[0]['id'] < recent[1]['id']
    engine.close()


def test_unreadable_summary_is_not_executed_or_silently_deleted(tmp_path):
    engine = AdaptiveInterventionEngine(db_path=str(tmp_path/'twin.db'))
    event = engine.store.record_twin_event(engine.user_id,'video_summary','not valid JSON')
    engine.close()
    app = fixture_app(tmp_path)
    assert not app.exception
    assert 'This summary could not be read' in markup(app)
    check = open_local_engine(str(tmp_path/'twin.db'),async_updates=False)
    assert [row['id'] for row in TwinBridge(check).list()] == [event]
    check.close()


def test_view_does_not_create_estimates_or_memory_events(tmp_path):
    app = fixture_app(tmp_path)
    assert not app.exception
    with sqlite3.connect(tmp_path/'twin.db') as connection:
        for table in ('mood_samples','interactions','pending_turns','twin_events'):
            assert connection.execute(f'SELECT count(*) FROM {table}').fetchone()[0] == 0

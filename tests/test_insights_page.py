from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import re
from types import SimpleNamespace

import pytest

from ai_engine.chat.consent import ConsentStore
from ai_engine.insights_page import load_insights, reflection, style_rows, chart_markup
from ai_engine.personalization.engine import AdaptiveInterventionEngine

NOW = datetime(2026,10,20,12,tzinfo=timezone.utc)


@pytest.fixture
def engine(tmp_path):
    result = AdaptiveInterventionEngine(db_path=str(tmp_path/'insights.db'))
    yield result
    result.close()


def sample(engine, score, when, *, user='local', strategy='grounding'):
    with sqlite3.connect(engine.store.db_path) as connection:
        connection.execute('INSERT INTO mood_samples(user_id,score,strategy,snippet,created_at) VALUES(?,?,?,?,?)',(user,score,strategy,'Never include private snippets in insights',when.isoformat() if hasattr(when,'isoformat') else when))


def pair(engine, before, after, when=NOW, *, crisis=False, user='local', strategy='grounding'):
    with sqlite3.connect(engine.store.db_path) as connection:
        connection.execute('INSERT INTO interactions(user_id,strategy,mood_before,mood_after,mood_delta,reward,was_crisis,created_at) VALUES(?,?,?,?,?,?,?,?)',(user,strategy,before,after,999,1,int(crisis),when.isoformat() if hasattr(when,'isoformat') else when))


def test_period_filters_and_user_isolation(engine):
    sample(engine,.2,NOW-timedelta(days=2))
    sample(engine,.3,NOW-timedelta(days=15))
    sample(engine,.4,NOW-timedelta(days=80))
    sample(engine,.5,NOW+timedelta(days=1))
    sample(engine,.6,NOW,user='someone-else')
    assert load_insights(engine,'Past 7 days',now=NOW)['sample_count']==1
    assert load_insights(engine,'Past 30 days',now=NOW)['sample_count']==2
    assert load_insights(engine,'All saved data',now=NOW)['sample_count']==3
    assert 'private snippets' not in str(load_insights(engine,now=NOW))


def test_rolling_window_boundaries_are_inclusive_without_future_records(engine):
    sample(engine,.1,NOW-timedelta(days=7))
    sample(engine,.2,NOW)
    sample(engine,.3,NOW-timedelta(days=7,seconds=1))
    sample(engine,.4,NOW+timedelta(seconds=1))
    result=load_insights(engine,'Past 7 days',now=NOW)
    assert [row['score'] for row in result['samples']]==[.1,.2]


def test_bad_scores_dates_and_crisis_pairs_are_not_insights(engine):
    for value in (None,2,-2,float('inf'),float('nan'),'not a score'):
        # None/NaN cannot enter the NOT NULL sample column; pairs cover them.
        pair(engine,value,.4)
    sample(engine,2,NOW)
    sample(engine,.4,'invalid date')
    sample(engine,.4,NOW,strategy='safety')
    sample(engine,.4,NOW,strategy='crisis')
    pair(engine,-.4,.5,crisis=True)
    pair(engine,-.2,.3,'invalid date')
    pair(engine,-.2,.3,NOW+timedelta(days=1))
    result=load_insights(engine,now=NOW)
    assert result['available']
    assert result['samples']==[]
    assert result['styles']==[]


def test_followup_fallback_and_actual_pair_difference_not_cached_delta(engine):
    for before,after in ((-.4,-.1),(-.1,.3),(.2,.1)):
        pair(engine,before,after)
    result=load_insights(engine,now=NOW)
    assert result['source']=='follow-up estimates'
    assert result['sample_count']==3
    assert [row['score'] for row in result['samples']]==[-.1,.3,.1]
    style=result['styles'][0]
    assert style['n']==3 and style['higher']==2
    assert style['mean_delta']==pytest.approx(.2)
    assert '+0.20' in style_rows(result['styles'])
    assert '999' not in style_rows(result['styles'])
    assert '%' not in re.sub(r'<[^>]*>', '', style_rows(result['styles']))


def test_chart_is_bounded_but_counts_and_style_aggregates_cover_whole_period(engine):
    with sqlite3.connect(engine.store.db_path) as connection:
        connection.executemany('INSERT INTO mood_samples(user_id,score,created_at) VALUES(?,?,?)',[('local',.1,(NOW-timedelta(hours=i)).isoformat()) for i in range(240)])
        connection.executemany('INSERT INTO interactions(user_id,strategy,mood_before,mood_after,was_crisis,created_at) VALUES(?,?,?,?,?,?)',[('local','validation',0,.1,0,NOW.isoformat())]*240)
    result=load_insights(engine,now=NOW)
    assert result['sample_count']==240
    assert len(result['samples'])==200
    assert result['styles'][0]['n']==240
    assert result['samples'][0]['created_at'] < result['samples'][-1]['created_at']


def test_timestamp_offsets_are_filtered_chronologically(engine):
    sample(engine,.1,'2026-10-20T13:00:00+02:00')  # 11:00 UTC, valid
    sample(engine,.2,'2026-10-20T11:30:00+00:00')
    sample(engine,.3,'2026-10-20T11:00:00-02:00')  # 13:00 UTC, future
    result=load_insights(engine,now=NOW)
    assert [row['score'] for row in result['samples']]==[.1,.2]


def test_insights_reads_never_create_learning_events_or_change_database(engine):
    sample(engine,.2,NOW)
    before=Path(engine.store.db_path).read_bytes()
    result=load_insights(engine,now=NOW)
    assert result['available']
    assert Path(engine.store.db_path).read_bytes()==before
    assert engine.twin_events()==[]


def test_unavailable_is_different_from_empty(engine):
    assert load_insights(None)['available'] is False
    assert load_insights(engine,now=NOW)['available'] is True
    class FailingStore:
        def load_insight_records(self,*args,**kwargs):
            raise sqlite3.DatabaseError('fixture failure with private content')
    unavailable=load_insights(SimpleNamespace(store=FailingStore(),user_id='local'),now=NOW)
    assert not unavailable['available'] and unavailable['error']
    assert 'private content' not in unavailable['error']
    with pytest.raises(ValueError):load_insights(engine,'bogus',now=NOW)


def test_low_data_and_html_are_safe():
    assert reflection([{'score':.1}]*5)[2] is None
    title,description,means=reflection([{'score':-.2}]*3+[{'score':.4}]*3)
    assert means==pytest.approx((-.2,.4))
    assert 'not a change' in description or 'not a change' in description.replace('—',' ')
    assert 'No saved estimates' in chart_markup([])
    assert '<img' in chart_markup([{'score':0,'created_at':NOW.isoformat()}])
    assert 'Not enough data' in style_rows([{'strategy':'validation','n':1,'mean_delta':.7,'higher':1}])
    assert '&lt;script&gt;' in style_rows([{'strategy':'<script>','n':3,'mean_delta':0,'higher':1}]).lower()


def app_fixture(tmp_path, *, crisis=False, unavailable=False):
    from streamlit.testing.v1 import AppTest
    code=f'''
import streamlit as st
from ai_engine.chat.consent import ConsentStore
from ai_engine.personalization.engine import AdaptiveInterventionEngine
from ai_engine.insights_page import render_insights_page
st.session_state.mm_crisis_latch={crisis!r}
engine=None if {unavailable!r} else AdaptiveInterventionEngine(db_path={str(tmp_path/'insights.db')!r})
render_insights_page(engine,consent_store=ConsentStore({str(tmp_path/'consent.json')!r}))
'''
    return AppTest.from_string(code,default_timeout=20).run()


def html(app):
    return '\n'.join(getattr(item.proto,'body','') for item in app.get('html'))


def test_empty_dashboard_and_date_filter_do_not_enable_learning(tmp_path):
    app=app_fixture(tmp_path)
    assert not app.exception
    assert 'Insights' in html(app) and 'No scored reply styles yet' in html(app)
    assert app.selectbox[0].value=='Past 30 days'
    app.selectbox[0].select('All saved data').run()
    assert not app.exception
    assert not app.button and not app.toggle
    assert not ConsentStore(tmp_path/'consent.json').get('local').twin_enabled
    assert 'Reset personalization' not in html(app)


def test_crisis_does_not_even_query_analytics(tmp_path):
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_string('''
import streamlit as st
from ai_engine.chat.consent import ConsentStore
from ai_engine.insights_page import render_insights_page
class NoQuery:
    @property
    def store(self):raise AssertionError('No analytics during crisis')
st.session_state.mm_crisis_latch=True
render_insights_page(NoQuery(),consent_store=ConsentStore())
''').run()
    assert not app.exception
    assert not app.selectbox
    assert 'mm-insight-stats' not in html(app)
    assert 'Return to Chat' in html(app)


def test_unavailable_has_no_fake_empty_plot_or_zero_score(tmp_path):
    app=app_fixture(tmp_path,unavailable=True)
    assert not app.exception
    assert '>—<' in html(app)
    assert 'Your history has not been reset' in html(app)
    assert 'No saved estimates in this period' not in html(app)


def test_actual_app_and_legacy_bookmark_share_light_insights_shell():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'ai_engine/app.py'),default_timeout=30)
    app.query_params['nav']='working'
    app.run()
    assert not app.exception
    assert 'mm-insight-header' in html(app)
    css='\n'.join(item.value for item in app.markdown)
    assert 'mm_insights_shell' in css
    assert '--mm-sidebar-width:218px' in css
    assert app.session_state['nav']=='Insights'
    app.session_state['nav_next']="What's Working For You?"
    app.run()
    assert not app.exception
    assert app.session_state['nav']=='Insights'

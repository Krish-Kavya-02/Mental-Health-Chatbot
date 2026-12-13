"""Private writing, separately consented life context and reviewed video saves."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from html import escape
import json
import math
from pathlib import Path

import streamlit as st

from ai_engine.chat.notes import LocalNotesStore
from ai_engine.icons import mask_uri
from ai_engine.life_map.service import FEELINGS
from ai_engine.navigation import PRIMARY_NAVIGATION
from ai_engine.video_chat.storage import TwinBridge

NOTES_PATH = Path(__file__).resolve().parent/'data'/'chat_notes.sqlite3'
PROMPTS = {
    'What’s on my mind': 'What is taking up space in your thoughts right now?',
    'A moment I noticed': 'What is one moment you would like to remember?',
    'What I need': 'What would feel supportive today, however small?',
}


def mark(name, size=21):
    uri=mask_uri(name)
    return f'<span class="mm-journal-icon" aria-hidden="true" style="width:{size}px;height:{size}px;mask-image:url(\'{uri}\');-webkit-mask-image:url(\'{uri}\')"></span>'


def display_date(value):
    try:return date.fromisoformat(str(value)[:10]).strftime('%d %b %Y')
    except (ValueError,TypeError):return 'Date unavailable'


def optional_date(value):
    try:return date.fromisoformat(str(value))
    except (ValueError,TypeError):return None


def video_notes(path):
    path=Path(path)
    if not path.exists():return []
    with LocalNotesStore(path) as notes:return notes.list_by_title('Video check-in')


def export_entries(service, filters):
    try:
        rows=service.journal_entries(**filters,limit=None)['entries']
        safe=[{key:row.get(key) for key in ('title','body','entry_date','feeling','source','created_at','updated_at')} for row in rows]
        return json.dumps({'version':1,'exported_at':datetime.now(timezone.utc).isoformat(),'entries':safe},ensure_ascii=False,indent=2)
    except Exception:
        raise RuntimeError('Journal export is unavailable. No saved data was changed.') from None


def _close_editor():
    st.session_state.pop('mm_journal_editor',None)


def _open_editor(kind='entry',entry=None,*,prompt=''):
    st.session_state.mm_journal_editor={'kind':kind,'entry':entry,'prompt':prompt}
    st.rerun()


def _notice(text):
    _close_editor()
    st.session_state.mm_journal_notice=text
    st.rerun()


def _invalidate(callback):
    if callback is not None:
        try:callback()
        except Exception:st.session_state.mm_journal_context_warning='Your change was saved, but cached Chat context could not refresh. Start a new conversation before using remembered context.'


@st.dialog('Your journal entry',width='large',on_dismiss=_close_editor)
def entry_dialog(service, entry=None, *, prompt='', initial_body=''):
    with st.container(key='mm_journal_editor_surface'):
        _entry_form(service,entry,prompt=prompt,initial_body=initial_body)


def _entry_form(service,entry=None,*,prompt='',initial_body=''):
    st.caption('Private writing, saved only when you choose. It is not sent to a model or used for remembered context or Twin learning.')
    if prompt:st.html('<p class="mm-journal-prompt-copy">'+escape(prompt)+'</p>')
    entry=entry or {}
    with st.form('mm_journal_entry_form'):
        title=st.text_input('Title (optional)',value=entry.get('title',''),max_chars=120)
        left,right=st.columns(2)
        with left:
            chosen=st.date_input('Entry date',value=optional_date(entry.get('entry_date')) or date.today())
        with right:
            feelings=['Not specified',*FEELINGS]
            feeling=st.selectbox('How it felt (optional)',feelings,index=feelings.index(entry['feeling']) if entry.get('feeling') in FEELINGS else 0)
        body=st.text_area('Your thoughts',value=entry.get('body',initial_body),height=240,max_chars=20000,placeholder=prompt or 'Start wherever you are. A sentence is enough.')
        st.caption('No automatic saving. Closing this window discards unsaved changes. Feelings are your own labels, not inferred scores.')
        save=st.form_submit_button('Save changes' if entry else 'Save entry',type='primary')
    if save:
        try:
            fields={'title':title,'body':body,'entry_date':chosen.isoformat(),'feeling':None if feeling=='Not specified' else feeling}
            if entry:
                changed=service.update_journal_entry(entry['id'],expected_updated_at=entry['updated_at'],**fields)
                if not changed:
                    st.error('This entry changed in another window or was removed. Your draft has not overwritten it. Copy your writing, close this window and reopen the current entry.')
                    return
            else:service.save_journal_entry(**fields)
        except ValueError as error:
            st.error(str(error));return
        except Exception:
            st.error('Your entry could not be saved. Your writing is still here; nothing previously saved was replaced.');return
        _notice('Entry saved on this device.')


def _render_entry(service,row):
    entry_id=int(row['id'])
    with st.container(key=f'mm_journal_entry_{entry_id}'):
        source='Saved from Chat notes' if row.get('source')=='chat_note' else 'Private entry'
        feeling=('<span class="mm-journal-feeling">'+escape(str(row['feeling']))+'</span>') if row.get('feeling') else ''
        body=str(row.get('body') or '')
        st.html('<div class="mm-journal-entry-meta"><span>'+escape(display_date(row.get('entry_date')))+' · '+source+'</span>'+feeling+'</div><h3 class="mm-journal-entry-title">'+escape(str(row.get('title') or 'Untitled entry'))+'</h3><p class="mm-journal-entry-body">'+escape(body[:500])+('…' if len(body)>500 else '')+'</p>')
        if len(body)>500:
            with st.expander('Read full entry'):
                st.html('<p class="mm-journal-entry-body">'+escape(body)+'</p>')
        with st.container(horizontal=True,gap='small'):
            if st.button('Edit entry',key=f'mm_journal_edit_{entry_id}'):_open_editor(entry=row)
            with st.popover('Delete entry'):
                st.write('Remove this entry from Journal? Original Chat notes, other copies, exports and backups are not deleted.')
                if st.button('Delete this entry',key=f'mm_journal_delete_{entry_id}'):
                    try:
                        if service.delete_journal_entry(entry_id,expected_updated_at=row['updated_at']):_notice('Journal entry deleted.')
                        else:st.error('This entry changed or was already removed. Refresh before trying again.')
                    except Exception:st.error('This entry could not be deleted. No other saved data was changed.')


def _render_entries(service, available):
    with st.container(key='mm_journal_starters'):
        st.caption('Need a starting point? These prompts are optional.')
        with st.container(horizontal=True,gap='small'):
            for label,prompt in PROMPTS.items():
                if st.button(label,key='mm_journal_prompt_'+str(list(PROMPTS).index(label)),disabled=not available):_open_editor(prompt=prompt)
    if not available:
        st.warning('Private entries are unavailable because local Journal storage could not be read. Nothing has been reset or deleted.')
        return
    with st.container(key='mm_journal_filters'):
        search,period,feeling=st.columns([2,1,1])
        with search:query=st.text_input('Search entries',placeholder='Find a word or phrase…',key='mm_journal_search')
        with period:window=st.selectbox('Entry dates',['All dates','Past 7 days','Past 30 days'],key='mm_journal_dates')
        with feeling:label=st.selectbox('Feeling',['Any feeling',*FEELINGS],key='mm_journal_feeling')
    days={'Past 7 days':7,'Past 30 days':30}.get(window)
    filters={'query':query.strip(),'feeling':None if label=='Any feeling' else label,'since':(date.today()-timedelta(days=days-1)).isoformat() if days else None,'until':date.today().isoformat() if days else None}
    token=tuple(filters.items())
    if st.session_state.get('mm_journal_filter_token')!=token:
        st.session_state.pop('mm_journal_page',None)
        st.session_state.mm_journal_filter_token=token
    page=max(1,int(st.session_state.get('mm_journal_page',1)))
    try:
        result=service.journal_entries(**filters,limit=10,offset=(page-1)*10)
        pages=max(1,math.ceil(result['count']/10))
        if page>pages:
            st.session_state.mm_journal_page=pages
            result=service.journal_entries(**filters,limit=10,offset=(pages-1)*10)
    except Exception:
        st.error('Entries could not be read. Nothing was changed. Please refresh or try again later.');return
    st.caption(f'{result["count"]} matching '+('entry' if result['count']==1 else 'entries')+' · sorted by entry date, newest first')
    if result['count']>10:st.number_input('Page',min_value=1,max_value=pages,step=1,key='mm_journal_page')
    if not result['entries']:
        filtered=bool(query.strip() or days or label!='Any feeling')
        st.html('<section class="mm-journal-empty">'+mark('book-open',34)+'<h2>'+('No entries match these filters' if filtered else 'Your first page can be a small one.')+'</h2><p>'+('Try another word, date range or feeling. Your other entries have not been deleted.' if filtered else 'There is no right way to journal. Write a thought, save a moment, or leave this page for another day.')+'</p></section>')
    for row in result['entries']:_render_entry(service,row)
    if result['count']:
        st.download_button('Export matching entries',data=lambda:export_entries(service,filters),file_name='mindmate-journal.json',mime='application/json',on_click='ignore',key='mm_journal_export')
        st.caption('Export includes the full text of all entries matching these filters, not just this page. Download only to a device you trust.')


def _context_changed(service,callback):
    try:
        service.set_consent(bool(st.session_state.life_map_consent))
        _invalidate(callback)
        st.session_state.mm_journal_consent_error=''
    except Exception:
        st.session_state.mm_journal_consent_error='Your context choice could not be saved. The previous setting remains in effect.'
        st.session_state.life_map_consent=bool(service.consented)


@st.dialog('Correct saved context',width='large',on_dismiss=_close_editor)
def context_dialog(service,event,callback):
    with st.container(key='mm_journal_context_surface'):
        _context_form(service,event,callback)


def _context_form(service,event,callback):
    st.caption('Changes update this saved context and invalidate dependent associations and cached context. Dated follow-ups are refreshed from your correction.')
    with st.form('mm_journal_context_form'):
        description=st.text_input('Description',value=str(event.get('description') or ''),max_chars=500)
        dates=st.columns(2)
        with dates[0]:chosen=st.date_input('Event date (optional)',value=optional_date(event.get('event_date')))
        with dates[1]:deadline=st.date_input('Deadline (optional)',value=optional_date(event.get('deadline')))
        relationship=st.text_input('Relationship (optional)',value=str(event.get('relationship') or ''),max_chars=150)
        concern=st.text_input('Concern (optional)',value=str(event.get('concern') or ''),max_chars=500)
        save=st.form_submit_button('Save correction',type='primary')
    if save:
        try:
            changed=service.correct_event(int(event['id']),description=description,event_date=chosen.isoformat() if chosen else None,deadline=deadline.isoformat() if deadline else None,relationship=relationship.strip() or None,concern=concern.strip() or None)
            if not changed:st.error('This memory no longer exists. Nothing was recreated.');return
        except ValueError as error:st.error(str(error));return
        except Exception:st.error('The correction could not be completed. Refresh to review the current saved context.');return
        _invalidate(callback)
        _notice('Saved context corrected.')


def _render_context(service,events,callback,crisis):
    if crisis:
        st.info('Remembered context, associations and automatic check-ins are paused for this conversation. Private entries remain available. Chat has verified human-support resources.');return
    if service is None or events is None:
        st.warning('Saved context is unavailable. Nothing has been deleted.');return
    try:consented=bool(service.consented)
    except Exception:st.error('The context privacy setting could not be read. No new choice has been enabled.');return
    st.html('<div class="mm-journal-section-heading"><h2>What MindMate remembers</h2><p>Separate from private writing. These are selected facts from opted-in chats, not a clinical record.</p></div>')
    st.session_state.life_map_consent=consented
    st.toggle('Remember selected context from future chats',key='life_map_consent',on_change=_context_changed,args=(service,callback))
    st.caption('Off stops future extraction and use of remembered context. Previously saved facts stay here for review and removal. Private entries never enter this system; cloud extraction also requires your separate cloud-AI choice.')
    if st.session_state.get('mm_journal_consent_error'):st.error(st.session_state.mm_journal_consent_error)
    if not events:st.html('<section class="mm-journal-empty mm-journal-small-empty">'+mark('leaf',29)+'<h3>No saved life context yet</h3><p>You can keep private journal entries without enabling this. No facts are inferred by opening Journal.</p></section>')
    for event in events:
        event_id=int(event['id'])
        with st.expander(str(event.get('description') or 'Saved life context')):
            st.html('<p class="mm-journal-context-type">'+escape(str(event.get('event_type') or 'event').replace('_',' ').title())+'</p><p class="mm-journal-context-copy">'+escape(str(event.get('description') or ''))+'</p><div class="mm-journal-context-fields"><span>Event: '+escape(display_date(event.get('event_date')))+'</span><span>Deadline: '+escape(display_date(event.get('deadline')))+'</span><span>Relationship: '+escape(str(event.get('relationship') or 'Not specified'))+'</span><span>Concern: '+escape(str(event.get('concern') or 'Not specified'))+'</span></div><p class="mm-journal-context-evidence">'+escape(str(event.get('evidence') or 'No quoted evidence available.'))+'</p>')
            try:confidence=float(event.get('confidence'))
            except (TypeError,ValueError):confidence=math.nan
            st.caption(('Extraction confidence '+f'{max(0,min(1,confidence)):.2f}/1' if math.isfinite(confidence) else 'Extraction confidence unavailable')+' · a model estimate, not fact verification')
            with st.container(horizontal=True,gap='small'):
                if st.button('Correct memory',key=f'mm_journal_correct_{event_id}'):_open_editor('context',event)
                with st.popover('Remove memory'):
                    st.write('Remove this from active context and cancel dependent follow-ups? Private journal entries and other copies are unchanged. A soft-deleted record may remain in the local database.')
                    if st.button('Remove this memory',key=f'mm_journal_remove_{event_id}'):
                        try:
                            if service.delete_event(event_id):
                                _invalidate(callback);_notice('Memory removed from active context.')
                            else:st.error('This memory was already removed. Refresh to review the latest list.')
                        except Exception:st.error('This memory could not be removed. Refresh before trying again.')
    with st.expander('Gentle check-ins'):
        if not consented:st.caption('Check-ins are paused while remembering is off.')
        else:
            try:due=service.due_followups()
            except Exception:due=None;st.error('Check-ins could not be read.')
            if due==[]:st.caption('No check-ins are due. Nothing needs to be done.')
            for item in due or []:
                st.html('<p class="mm-journal-checkin-question">'+escape(str(item.get('question') or 'How did it go?'))+'</p>')
                st.caption('Due '+display_date(item.get('due_at')))
                if st.button('Mark seen',key=f'mm_journal_followup_{int(item["id"])}'):
                    try:
                        if service.mark_followup_notified(int(item['id'])):_notice('Check-in marked seen.')
                        else:st.error('This check-in was already handled or is no longer available.')
                    except Exception:st.error('This check-in could not be updated.')
    with st.expander('Saved context associations'):
        st.caption('Optional local associations, never proof of cause or clinical conclusions. At least 12 valid non-crisis estimates are needed before analysis can find a signal.')
        if st.button('Recompute local associations',key='mm_journal_recompute',disabled=not consented):
            try:service.discover_patterns();_notice('Local association analysis finished.')
            except Exception:st.error('Associations could not be recomputed. No journal entries were changed.')
        try:patterns=service.patterns()
        except Exception:patterns=None;st.error('Saved associations could not be read.')
        if patterns==[]:st.caption('No saved associations. You don’t need to generate any to use Journal.')
        for row in patterns or []:
            st.html('<div class="mm-journal-pattern"><strong>'+escape(str(row.get('feature') or 'Saved association').replace('_',' '))+'</strong><p>'+escape(str(row.get('explanation') or 'No explanation was saved.'))+'</p></div>')
            with st.expander('Statistical details · result '+str(int(row['id']))):
                st.json({key:row.get(key) for key in ('status','correlation','ci_low','ci_high','q_value','n_samples','n_exposed')})


def _render_videos(notes,path,engine,crisis):
    st.html('<div class="mm-journal-section-heading"><h2>Video moments you chose to keep</h2><p>Reviewed summaries only. No raw recordings or camera frames are displayed here.</p></div>')
    if notes is None:st.warning('Saved video summaries could not be read. No data was deleted.')
    elif not notes:st.html('<section class="mm-journal-empty">'+mark('video',32)+'<h3>No saved video check-ins yet</h3><p>After an eligible Video Chat you can review a summary and choose whether to save it. Nothing is added here automatically.</p><a href="?nav=video-chat" target="_self">Open Video Chat →</a></section>')
    for note in notes or []:
        with st.expander('Journal video summary · '+display_date(note.created_at)):
            st.html('<p class="mm-journal-entry-body">'+escape(note.body)+'</p>')
            with st.popover('Delete journal summary'):
                st.write('Remove this saved Journal summary? A separate My Twin copy, if any, is not deleted.')
                if st.button('Delete this summary',key=f'mm_journal_video_delete_{note.id}'):
                    try:
                        with LocalNotesStore(path) as store:changed=store.delete_if_unchanged(note.id,title='Video check-in',updated_at=note.updated_at)
                        if changed:
                            st.session_state.pop('mm_notes_loaded',None)
                            _notice('Journal video summary deleted.')
                        else:st.error('This summary changed or was already removed. Refresh before trying again.')
                    except Exception:st.error('This summary could not be deleted. No other copies were changed.')
    if not crisis:
        with st.expander('Separately saved to My Twin'):
            st.caption('Twin memories are separate from Journal. Removing one does not reverse unrelated learned associations.')
            if engine is None:st.caption('My Twin storage is unavailable. Your Journal summaries are separate.')
            else:
                try:memories=TwinBridge(engine).list()
                except Exception:memories=None;st.error('Twin memories could not be read.')
                if memories==[]:st.caption('No reviewed video memories are saved to My Twin.')
                for event in memories or []:
                    payload=event.get('payload')
                    text=payload.get('summary') if isinstance(payload,dict) else None
                    st.html('<p class="mm-journal-entry-body">'+escape(text if isinstance(text,str) else 'This saved summary could not be read; its original record is unchanged.')+'</p>')
                    with st.popover('Delete Twin memory'):
                        st.write('Remove this reviewed summary from My Twin only? Your Journal copy and unrelated learning remain.')
                        if st.button('Delete this Twin memory',key=f'mm_journal_twin_delete_{int(event["id"])}'):
                            try:
                                if TwinBridge(engine).delete(int(event['id'])):_notice('Twin summary deleted. Other copies are unchanged.')
                                else:st.error('This memory was already removed.')
                            except Exception:st.error('The Twin summary could not be deleted.')
            st.html('<a class="mm-journal-text-link" href="?nav=twin" target="_self">Manage My Twin →</a>')


def render_journal_page(service=None, *, engine=None, notes_path=None, on_memory_change=None):
    path=Path(notes_path) if notes_path is not None else NOTES_PATH
    crisis=bool(st.session_state.get('mm_crisis_latch'))
    total,events,notes=None,None,None
    if service is not None:
        try:total=service.journal_entries(limit=1)['count']
        except Exception:pass
        if not crisis:
            try:events=service.memories()
            except Exception:pass
    try:notes=video_notes(path)
    except Exception:pass
    st.markdown('<div class="mm-journal-spacer" aria-hidden="true"></div>',unsafe_allow_html=True)
    with st.container(key='mm_journal_shell'):
        st.html('<header class="mm-journal-header"><div><span class="mm-journal-mobile-brand">MindMate</span><p class="mm-journal-eyebrow">A LITTLE ROOM FOR YOUR THOUGHTS</p><h1>Journal</h1><p>No perfect words needed. Just a place to begin.</p></div><span class="mm-journal-private">'+mark('lock',16)+'Your writing stays local</span></header>')
        # Keep delta paths stable when notices appear/disappear: inserting an
        # alert above keyed tabs can leave duplicate stale Streamlit blocks.
        with st.container(key='mm_journal_notices'):
            if st.session_state.get('mm_journal_notice'):st.success(st.session_state.pop('mm_journal_notice'))
            if st.session_state.get('mm_journal_context_warning'):st.warning(st.session_state.pop('mm_journal_context_warning'))
            if crisis:st.info('Remembered context and Twin features are paused for this conversation. You can still write privately. Chat has verified human-support resources.')
        with st.container(key='mm_journal_welcome'):
            st.html('<div class="mm-journal-hero"><div><p class="mm-journal-eyebrow">YOUR PACE. YOUR PAGE.</p><h2>A place to put things down.</h2><p>Make space for a thought, a feeling, or a moment you want to remember. Private entries are never automatically shared with Chat or My Twin.</p></div><img src="/app/static/journal-notebook.svg" alt="" aria-hidden="true"></div>')
            if st.button('New entry',key='mm_journal_new',type='primary',disabled=total is None):_open_editor()
        values=[str(total) if total is not None else '—',str(len(notes)) if notes is not None else '—','Paused' if crisis else str(len(events)) if events is not None else '—']
        st.html('<div class="mm-journal-stats">'+''.join('<div><span>'+mark(icon,20)+'</span><div><strong>'+value+'</strong><p>'+label+'</p></div></div>' for icon,value,label in zip(('file-text','video','leaf'),values,('Private entries','Saved video summaries','Saved context memories')))+'</div>')
        entries,context,videos=st.tabs(['Your entries','Saved context','Video check-ins'],key='mm_journal_tabs')
        with entries:_render_entries(service,total is not None)
        with context:_render_context(service,events,on_memory_change,crisis)
        with videos:_render_videos(notes,path,engine,crisis)
        st.html('<div class="mm-journal-footer">Saved only by your choice · No automatic learning from private entries · <a href="?nav=settings" target="_self">Privacy settings</a></div>')
    with st.container(key='mm_mobile_nav'):
        st.html('<nav class="mm-mobile-nav" aria-label="Mobile navigation">'+''.join(f'<a href="?nav={slug}" target="_self"'+(' aria-current="page"' if slug=='journal' else '')+'>'+mark(icon,20)+f'<span>{escape(label)}</span></a>' for label,slug,icon in PRIMARY_NAVIGATION)+'</nav>')
    editor=st.session_state.get('mm_journal_editor')
    if editor and total is not None:
        if editor['kind']=='context':
            if not crisis:context_dialog(service,editor['entry'],on_memory_change)
            else:_close_editor()
        else:entry_dialog(service,editor['entry'],prompt=editor.get('prompt',''))

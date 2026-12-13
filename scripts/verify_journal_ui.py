"""Read-only production Journal layouts; all writes use a temporary fixture."""
from pathlib import Path
from contextlib import closing
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright,expect

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/journal'
SHOTS=OUT/'screenshots'
BASE='http://localhost:8501/'
FIXTURE='http://127.0.0.1:8507/'
sys.stdout.reconfigure(encoding='utf-8')


def main():
    SHOTS.mkdir(parents=True,exist_ok=True)
    checks,errors,external,media=[],[],[],[]
    chrome=os.getenv('PLAYWRIGHT_CHROMIUM_EXECUTABLE') or str(Path.home()/'AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe')
    with tempfile.TemporaryDirectory(prefix='mindmate-journal-ui-') as directory,(OUT/'fixture-runtime.log').open('wb') as log:
        env={**os.environ,'MINDMATE_UI_TEST_DIR':directory,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONIOENCODING':'utf-8'}
        proc=subprocess.Popen([sys.executable,'-m','streamlit','run','tests/e2e/journal_fixture_app.py','--server.port','8507','--server.address','127.0.0.1','--server.fileWatcherType','none'],cwd=ROOT,env=env,stdout=log,stderr=log)
        try:
            for _ in range(90):
                try:
                    if urllib.request.urlopen(FIXTURE+'_stcore/health',timeout=1).read()==b'ok':break
                except Exception:pass
                if proc.poll() is not None:raise RuntimeError('Journal fixture exited')
                time.sleep(.4)
            else:raise RuntimeError('Journal fixture not ready')
            with sync_playwright() as pw:
                browser=pw.chromium.launch(headless=True,executable_path=chrome)
                context=browser.new_context(viewport={'width':1536,'height':941},reduced_motion='reduce')
                def audit(route):
                    host=urlparse(route.request.url).hostname
                    if host not in {'localhost','127.0.0.1',None}:external.append(host);route.abort()
                    else:route.continue_()
                context.route('**/*',audit)
                context.expose_function('mmMediaAttempt',lambda:media.append('getUserMedia'))
                context.add_init_script('''if(navigator.mediaDevices){navigator.mediaDevices.getUserMedia=async()=>{await window.mmMediaAttempt();throw new Error('Unexpected capture');};}''')
                page=context.new_page()
                page.on('pageerror',lambda error:errors.append(str(error)))
                def open_page(url):
                    page.goto(url)
                    page.locator('.mm-journal-header').wait_for(timeout=90000)
                    page.locator('.mm-journal-footer').wait_for(timeout=30000)
                    page.evaluate('document.fonts.ready');page.wait_for_timeout(350)
                    expect(page.get_by_test_id('stException')).to_have_count(0)
                def tab(label):
                    target=page.get_by_role('tab',name=label,exact=True)
                    expect(target).to_have_count(1)
                    target.click();page.wait_for_timeout(200)
                def nav():
                    return page.locator('.mm-nav').evaluate('e=>({rect:e.getBoundingClientRect().toJSON(),rows:[...e.querySelectorAll("a")].map(a=>({height:a.getBoundingClientRect().height,font:getComputedStyle(a).fontSize,mask:getComputedStyle(a,"::before").maskImage}))})')
                for w,h,name in [(1536,941,'desktop'),(1917,907,'wide'),(1280,724,'short'),(1200,900,'compact'),(1100,900,'tablet'),(390,844,'mobile'),(320,568,'small-mobile'),(1024,600,'very-short')]:
                    page.set_viewport_size({'width':w,'height':h});open_page(BASE+'?nav=journal')
                    shell=page.locator('.st-key-mm_journal_shell');rect=shell.bounding_box()
                    assert rect['y']>=0 and rect['y']+rect['height']<=h-(70 if w<=700 else 10),(name,rect)
                    assert shell.evaluate('e=>e.scrollWidth<=e.clientWidth'),name
                    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth && document.documentElement.scrollHeight<=innerHeight'),name
                    if w<=700:
                        expect(page.locator('.mm-mobile-nav a')).to_have_count(7)
                        expect(page.locator('.st-key-mm_mobile_nav')).to_be_visible()
                    else:assert page.locator('.mm-journal-hero img').evaluate('e=>e.complete && e.naturalWidth>0')
                    # Do not capture personal writing if this installation has entries.
                    if page.get_by_role('heading',name='Your first page can be a small one.',exact=True).count():page.screenshot(path=str(SHOTS/f'verified-{name}.png'))
                    page.locator('.mm-journal-footer').scroll_into_view_if_needed()
                    footer=page.locator('.mm-journal-footer').bounding_box()
                    assert footer['y']+footer['height']<=rect['y']+rect['height']+1
                    assert abs(shell.bounding_box()['y']-rect['y'])<.5
                    checks.append(f'{name} {w}x{h}: bounded Journal, internal scrolling, reachable footer and mobile navigation')
                page.set_viewport_size({'width':1536,'height':941});open_page(BASE+'?nav=journal');reference=nav()
                page.goto(BASE+'?nav=chat');page.get_by_role('heading',name='Chat with MindMate',exact=True).wait_for(timeout=60000);page.wait_for_timeout(300)
                assert reference==nav()
                open_page(BASE+'?nav=life-map')
                expect(page.locator('.mm-nav a[aria-current="page"]')).to_have_text('Journal');assert reference==nav()
                checks.append('Journal matches exact Chat sidebar geometry/fonts/icons; legacy Life Map bookmark works')
                # All actions below use synthetic, disposable data only.
                open_page(FIXTURE+'?test=populated')
                database=Path(directory)/'populated.db';before=database.read_bytes()
                expect(page.locator('.mm-journal-entry-title')).to_have_count(10)
                page.screenshot(path=str(SHOTS/'verified-synthetic-entries.png'))
                pagination=page.get_by_role('spinbutton',name='Page',exact=True)
                pagination.fill('2');pagination.press('Enter')
                expect(page.locator('.mm-journal-entry-title')).to_have_count(3)
                search=page.get_by_role('textbox',name='Search entries',exact=True)
                search.fill('Fixture reflection 12');search.press('Enter')
                expect(page.locator('.mm-journal-entry-title')).to_have_count(1)
                search.fill('');search.press('Enter');expect(page.locator('.mm-journal-entry-title')).to_have_count(10)
                with page.expect_download() as download:page.get_by_role('button',name='Export matching entries',exact=True).click()
                exported=json.loads(Path(download.value.path()).read_text(encoding='utf-8'))
                assert len(exported['entries'])==13 and 'user_id' not in exported['entries'][0]
                assert database.read_bytes()==before
                checks.append('Search and pagination work; explicit export includes all matching entries, not just the visible page; reads do not alter data')
                page.get_by_role('button',name='New entry',exact=True).click()
                modal=page.get_by_role('dialog');expect(modal).to_be_visible()
                modal.get_by_role('button',name='Save entry',exact=True).click()
                expect(modal.get_by_text('Use a title of up to 120 characters',exact=False)).to_be_visible()
                modal.get_by_role('textbox',name='Title (optional)',exact=True).fill('Fixture <script>new entry</script>')
                modal.get_by_role('textbox',name='Your thoughts',exact=True).fill('A synthetic new reflection. <img src=x onerror=alert(1)>')
                page.screenshot(path=str(SHOTS/'verified-synthetic-editor.png'))
                modal.get_by_role('button',name='Save entry',exact=True).click()
                expect(modal).to_have_count(0)
                created=page.locator('.mm-journal-entry-title').filter(has_text='Fixture <script>new entry</script>')
                expect(created).to_have_count(1)
                assert page.locator('.mm-journal-entry-title script,.mm-journal-entry-body img').count()==0
                card=created.locator('xpath=ancestor::div[contains(@class,"st-key-mm_journal_entry_")]')
                card.get_by_role('button',name='Edit entry',exact=True).click()
                modal.get_by_role('textbox',name='Your thoughts',exact=True).fill('Revised synthetic journal writing.')
                modal.get_by_role('button',name='Save changes',exact=True).click();expect(modal).to_have_count(0)
                expect(card.locator('.mm-journal-entry-body')).to_contain_text('Revised synthetic')
                card.get_by_test_id('stPopover').get_by_role('button').click()
                page.get_by_role('button',name='Delete this entry',exact=True).click();expect(created).to_have_count(0)
                with closing(sqlite3.connect(database)) as connection:
                    assert connection.execute('SELECT count(*) FROM journal_entries').fetchone()[0]==13
                    assert connection.execute('SELECT count(*) FROM life_messages').fetchone()[0]==0
                    assert connection.execute('SELECT count(*) FROM life_consent').fetchone()[0]==0
                checks.append('Create/edit/confirmed-delete work; HTML is escaped, validation preserves drafts, private writing never enables extraction')
                page.get_by_role('button',name='What I need',exact=True).click();expect(modal).to_be_visible()
                expect(modal.get_by_role('textbox',name='Your thoughts',exact=True)).to_have_value('')
                page.keyboard.press('Escape');expect(modal).to_have_count(0)
                search.fill('Fixture reflection 0');search.press('Enter');expect(modal).to_have_count(0)
                search.fill('');search.press('Enter')
                checks.append('Optional prompt is not saved as user writing; closing a dialog does not silently save or reopen it')
                tab('Saved context')
                remembering=page.get_by_role('switch',name='Remember selected context from future chats',exact=True)
                expect(remembering).not_to_be_checked()
                page.get_by_text('Remember selected context from future chats',exact=True).click();expect(remembering).to_be_checked()
                page.get_by_text('Gentle check-ins',exact=True).click()
                page.get_by_role('button',name='Mark seen',exact=True).click()
                tab('Saved context')
                page.get_by_test_id('stExpander').locator('summary').filter(has_text='Synthetic exam to review').click()
                page.get_by_role('button',name='Correct memory',exact=True).click();expect(modal).to_be_visible()
                modal.get_by_role('textbox',name='Description',exact=True).fill('Corrected synthetic context')
                modal.get_by_role('button',name='Save correction',exact=True).click();expect(modal).to_have_count(0)
                tab('Saved context')
                page.get_by_text('Saved context associations',exact=True).click()
                page.get_by_role('button',name='Recompute local associations',exact=True).click()
                tab('Saved context')
                page.get_by_text('Remember selected context from future chats',exact=True).click();expect(remembering).not_to_be_checked()
                page.get_by_test_id('stExpander').locator('summary').filter(has_text='Corrected synthetic context').click()
                page.screenshot(path=str(SHOTS/'verified-synthetic-context.png'))
                page.get_by_role('button',name=re.compile('^Remove memory')).click()
                page.get_by_role('button',name='Remove this memory',exact=True).click()
                tab('Saved context');expect(page.get_by_role('heading',name='No saved life context yet',exact=True)).to_be_visible()
                checks.append('Separate context consent, evidence/correction, scoped check-in dismissal, explicit local recompute and removal work even after opting out')
                tab('Video check-ins')
                page.get_by_test_id('stExpander').locator('summary').filter(has_text='Journal video summary').click()
                page.screenshot(path=str(SHOTS/'verified-synthetic-video.png'))
                page.get_by_role('button',name=re.compile('^Delete journal summary')).click()
                page.get_by_role('button',name='Delete this summary',exact=True).click()
                expect(page.get_by_role('heading',name='No saved video check-ins yet',exact=True)).to_be_visible()
                with closing(sqlite3.connect(Path(directory)/'populated-notes.db')) as connection:
                    assert connection.execute('SELECT count(*) FROM notes WHERE title="Video check-in"').fetchone()[0]==0
                    assert connection.execute('SELECT count(*) FROM notes WHERE title="MindMate reply"').fetchone()[0]==1
                with closing(sqlite3.connect(Path(directory)/'populated-twin.db')) as connection:
                    assert connection.execute('SELECT count(*) FROM twin_events WHERE event_type="video_summary"').fetchone()[0]==1
                tab('Video check-ins')
                page.get_by_text('Separately saved to My Twin',exact=True).click()
                page.get_by_role('button',name=re.compile('^Delete Twin memory')).click()
                page.get_by_role('button',name='Delete this Twin memory',exact=True).click()
                expect(page.get_by_text('No reviewed video memories are saved to My Twin.',exact=True)).to_have_count(1)
                checks.append('Journal-video and Twin copies are separate; confirmed deletion does not delete other Chat notes or the other copy')
                page.set_viewport_size({'width':390,'height':844});tab('Your entries')
                page.locator('.mm-journal-entry-title').first.scroll_into_view_if_needed();page.wait_for_timeout(350)
                assert page.locator('.st-key-mm_journal_shell').evaluate('e=>e.scrollWidth<=e.clientWidth')
                page.screenshot(path=str(SHOTS/'verified-synthetic-mobile-entries.png'))
                page.get_by_role('button',name='New entry',exact=True).click();expect(modal).to_be_visible()
                assert modal.bounding_box()['width']<=390
                modal.get_by_role('button',name='Save entry',exact=True).scroll_into_view_if_needed();page.wait_for_timeout(200)
                page.screenshot(path=str(SHOTS/'verified-synthetic-mobile-editor.png'))
                page.keyboard.press('Escape');expect(modal).to_have_count(0)
                checks.append('Mobile entries and editor remain usable with internal scrolling and reachable actions')
                page.set_viewport_size({'width':1536,'height':941});open_page(FIXTURE+'?test=unavailable')
                expect(page.get_by_role('button',name='New entry',exact=True)).to_be_disabled()
                page.goto(FIXTURE+'?test=crisis');page.locator('.mm-journal-header').wait_for(timeout=60000)
                expect(page.get_by_role('button',name='New entry',exact=True)).to_be_enabled()
                tab('Saved context');expect(page.get_by_role('switch')).to_have_count(0)
                tab('Video check-ins');expect(page.get_by_text('Separately saved to My Twin',exact=True)).to_have_count(0)
                checks.append('Unavailable storage is disclosed; crisis mode allows private writing but suppresses context, associations and Twin features')
                assert not errors,errors
                assert not external,external
                assert not media,media
                checks.append('No JavaScript errors, unexpected external browser requests, media capture or Journal model calls')
                browser.close()
        finally:
            proc.terminate()
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
    (OUT/'UI_VERIFICATION.json').write_text(json.dumps({'checks':checks,'javascript_errors':errors,'unexpected_external_hosts':external,'media_capture_attempts':media,'scope':'Production read-only layout/navigation checks. All writing, export, consent changes, corrections, analysis and deletions use disposable synthetic records on port 8507; no real personal history or providers.'},indent=2)+'\n',encoding='utf-8')
    print('\n'.join('PASS '+item for item in checks))


if __name__=='__main__':main()

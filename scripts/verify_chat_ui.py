"""Reproducible Chat browser checks. Requires `pip install playwright`.

Uses the running production app only for read-only fixture screenshots. Starts
an isolated fake-provider app on 8502 for interaction tests; never writes user
notes/consent or opens a real OAuth authorization URL.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
import numpy as np
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / 'artifacts/chat/screenshots'
sys.stdout.reconfigure(encoding='utf-8')
CHROME = os.getenv('PLAYWRIGHT_CHROMIUM_EXECUTABLE')
if not CHROME:
    candidate = Path.home() / 'AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe'
    CHROME = str(candidate) if candidate.exists() else None


def run():
    SHOTS.mkdir(parents=True, exist_ok=True)
    results = []
    send_timings = []
    with tempfile.TemporaryDirectory(prefix='mindmate-ui-') as directory:
        data = Path(directory)
        env = {**os.environ, 'MINDMATE_UI_TEST_DIR': directory, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONIOENCODING': 'utf-8'}
        with (data / 'server.log').open('w', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', 'tests/e2e/chat_fixture_app.py', '--server.port', '8502', '--server.address', '127.0.0.1', '--server.fileWatcherType', 'none'], cwd=ROOT, env=env, stdout=log, stderr=log)
            try:
                for _ in range(80):
                    try:
                        if urllib.request.urlopen('http://127.0.0.1:8502/_stcore/health', timeout=1).read() == b'ok':
                            break
                    except Exception:
                        time.sleep(.25)
                else:
                    raise AssertionError('Test server failed to start')
                tone=data/'synthetic-voice.wav'
                samples=np.sin(np.arange(48000*3)*2*np.pi*280/48000)*.2
                with wave.open(str(tone),'wb') as wav:
                    wav.setparams((1,2,48000,0,'NONE','not compressed'));wav.writeframes((samples*32767).astype('<i2').tobytes())
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(executable_path=CHROME, headless=True, args=['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--use-file-for-fake-audio-capture='+str(tone)+'%noloop'])
                    context = browser.new_context(viewport={'width':1672, 'height':941}, permissions=['microphone', 'clipboard-write'])
                    unexpected = []
                    def network(route):
                        url = route.request.url
                        if url.endswith('InterVariable.woff2'):
                            route.fulfill(path=str(ROOT / 'ai_engine/static/InterVariable.woff2'), content_type='font/woff2')
                        elif urlparse(url).hostname not in {'127.0.0.1','localhost',None}:
                            unexpected.append(urlparse(url).hostname)
                            route.abort()
                        else:
                            route.continue_()
                    context.route('**/*', network)
                    page = context.new_page()
                    errors = []
                    page.on('pageerror', lambda error: errors.append(str(error)))
                    def open_page(url):
                        page.goto(url, wait_until='domcontentloaded')
                        page.get_by_role('heading', name='Chat with MindMate', exact=True).wait_for(timeout=60000)
                        page.wait_for_timeout(800)
                        expect(page.get_by_test_id('stException')).to_have_count(0)
                    def snap(name):
                        page.screenshot(path=str(SHOTS / (name + '.png')))
                    def send(text):
                        field = page.get_by_test_id('stChatInputTextArea')
                        field.fill(text)
                        count=page.locator('.mm-message.user').count();started=time.perf_counter()
                        field.press('Enter')
                        expect(page.locator('.mm-message.user')).to_have_count(count+1,timeout=5000)
                        send_timings.append(round((time.perf_counter()-started)*1000,1))
                    def finished():
                        expect(page.locator('.mm-typing')).to_have_count(0, timeout=15000)
                        page.wait_for_timeout(300)
                        if page.locator('.mm-message.user').count():
                            expect(page.locator('.st-key-mm_suggestions')).to_have_count(0)
                    def reset():
                        page.locator('.st-key-mm_menu button').click()
                        page.get_by_role('button', name='New conversation', exact=True).click()
                        page.wait_for_timeout(500)
                        expect(page.locator('.st-key-mm_suggestions button')).to_have_count(3)
                    for w,h,name in [(1672,941,'desktop'),(1917,907,'wide'),(1536,724,'short-desktop'),(1280,800,'small-desktop'),(1200,900,'compact-desktop'),(1200,724,'compact-short'),(1100,900,'tablet'),(390,844,'mobile')]:
                        page.set_viewport_size({'width':w,'height':h})
                        open_page('http://127.0.0.1:8501/?fixture=reference')
                        box = page.locator('.st-key-mm_chat_panel').bounding_box()
                        composer = page.get_by_test_id('stChatInput').bounding_box()
                        assert box['y'] >= 0 and box['y']+box['height'] <= h-(55 if w<=700 else 15), (name,box)
                        assert composer['y']+composer['height'] <= box['y']+box['height'], (name,composer,box)
                        assert page.locator('.mm-chat-topbar').count() == 0
                        if w>1100:
                            notes = page.locator('.st-key-mm_notes_card').bounding_box()
                            assert notes['y']+notes['height'] <= h-15
                            assert notes['x']+notes['width'] <= w-15, (name,notes)
                        if w>700:
                            sidebar = page.locator('section[data-testid=stSidebar]')
                            assert sidebar.evaluate('(e)=>getComputedStyle(e).position') == 'fixed'
                            nav = page.locator('.mm-nav').bounding_box()
                            expected_width = 205 if w>=1700 else 190 if w>1250 else 160 if w>1100 else 62
                            assert abs(nav['width']-expected_width)<.5, (name,nav)
                            settings = page.locator('.mm-nav a[data-nav=settings]').bounding_box()
                            assert abs(settings['height']-(53 if w<=1100 else 49 if h<=820 else 58))<.5
                            if w>1100:
                                encouragement = page.locator('.mm-side-card').bounding_box()
                                assert encouragement['y']>=settings['y']+settings['height']+23, (name,settings,encouragement)
                                assert abs(encouragement['width']-nav['width'])<.5
                            assert page.locator('[data-testid=stSidebarResizeHandle]:visible').count()==0
                        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                        snap('verified-'+name)
                        results.append(f'{name} {w}x{h}: panels/input inside viewport; fixed Video-sized sidebar, no Settings/card overlap; top-right controls removed')
                    page.set_viewport_size({'width':1536,'height':600})
                    page.wait_for_timeout(500)
                    settings = page.locator('.mm-nav a[data-nav=settings]')
                    encouragement = page.locator('.mm-side-card')
                    assert encouragement.bounding_box()['y'] >= settings.bounding_box()['y']+settings.bounding_box()['height']+23
                    encouragement.scroll_into_view_if_needed()
                    assert page.locator('[data-testid=stSidebarContent]').evaluate('(e)=>e.scrollTop')>0
                    assert page.locator('.st-key-mm_chat_panel').bounding_box()['y']==24
                    results.append('600px-short window: sidebar scrolls internally without card overlap or moving Chat')
                    page.set_viewport_size({'width':1672,'height':941})
                    open_page('http://127.0.0.1:8502/')
                    expect(page.get_by_test_id('stChatInputSubmitButton')).to_be_disabled()
                    field = page.get_by_test_id('stChatInputTextArea')
                    expect(page.locator('.st-key-mm_suggestions button')).to_have_count(3)
                    field.click()
                    assert field.evaluate('(e)=>getComputedStyle(e).outlineStyle')=='none'
                    assert page.get_by_test_id('stChatInput').locator(':scope > div').first.evaluate('(e)=>getComputedStyle(e).borderTopWidth')=='0px'
                    assert page.get_by_test_id('stChatInput').evaluate('(e)=>getComputedStyle(e).borderTopWidth')=='1px'
                    snap('verified-composer-focus')
                    page.keyboard.press('Tab')
                    assert page.evaluate("document.activeElement.tagName==='BUTTON' && getComputedStyle(document.activeElement).outlineStyle==='solid'")
                    results.append('Focused composer has one outer border, no text-area/native nested rings; keyboard button focus retained')
                    field.fill('I feel overwhelmed')
                    field.press('Shift+Enter')
                    field.type('by my work')
                    assert '\n' in field.input_value()
                    field.press('Enter')
                    expect(page.locator('.mm-message.assistant').last).to_contain_text('one small step', timeout=15000)
                    finished()
                    assert page.locator('.mm-message.user').count() == 1
                    snap('verified-conversation-started')
                    results.append('Enter sends; Shift+Enter newline; safe streamed reply visible; starters disappear after first send and stay hidden')
                    send('Please go slow')
                    expect(page.locator('.mm-typing')).to_have_count(1)
                    expect(page.locator('.mm-message.assistant').last).to_contain_text('one moment at a time', timeout=10000)
                    snap('verified-streaming')
                    page.get_by_role('button', name='Stop generating', exact=True).click()
                    finished()
                    assert 'provider.cancel' in (data/'events.txt').read_text()
                    results.append('Visible partial sentence before completion; Stop reaches provider cancellation')
                    page.locator('.st-key-mm_thread').hover()
                    page.get_by_role('button', name='Save to notes', exact=True).click()
                    expect(page.locator('.mm-note-row')).to_have_count(1)
                    page.get_by_role('button', name='Edit', exact=True).click()
                    page.get_by_role('textbox', name='Edit note').fill('A small step I chose to save.')
                    page.get_by_role('button', name='Save edit', exact=True).click()
                    expect(page.locator('.mm-note-row')).to_contain_text('A small step')
                    page.get_by_role('button', name='Delete', exact=True).click()
                    expect(page.locator('.mm-notes-empty')).to_be_visible()
                    results.append('Notes save / edit / delete rendered correctly in the complete card')
                    send('Please show an error')
                    expect(page.locator('.st-key-mm_error')).to_be_visible(timeout=10000)
                    users = page.locator('.mm-message.user').count()
                    page.locator('.st-key-mm_error').get_by_role('button', name='Retry').click()
                    expect(page.locator('.st-key-mm_error')).to_be_visible(timeout=10000)
                    finished()
                    assert page.locator('.mm-message.user').count() == users
                    snap('verified-error')
                    results.append('Provider failure and Retry without duplicating user turns')
                    reset()
                    page.locator('input[type=file]').set_input_files({'name':'reflection.txt','mimeType':'text/plain','buffer':b'A local reflection for the fake provider.'})
                    expect(page.get_by_role('button', name='Remove reflection.txt', exact=True)).to_be_visible()
                    page.get_by_test_id('stChatInputTextArea').fill('Help me reflect on this')
                    expect(page.get_by_test_id('stChatInputSubmitButton')).to_be_enabled()
                    page.get_by_test_id('stChatInputSubmitButton').click()
                    expect(page.get_by_role('button', name='Send with attachment', exact=True)).to_be_visible()
                    assert page.locator('.mm-message.user').count() == 0
                    snap('verified-attachment-notice')
                    page.get_by_role('button', name='Send with attachment', exact=True).click()
                    expect(page.locator('.mm-message.assistant').last).to_contain_text('one small step', timeout=15000)
                    finished()
                    results.append('Paperclip upload and explicit attachment notice before any reply')
                    reset()
                    page.get_by_test_id('stChatInputMicButton').click()
                    page.wait_for_timeout(700)
                    # Submit recording means send: no second transcript Send.
                    page.get_by_role('button', name='Submit recording', exact=True).click()
                    expect(page.get_by_role('button',name='Cancel transcription',exact=True)).to_be_visible()
                    expect(page.get_by_test_id('stChatInputTextArea')).to_be_disabled()
                    expect(page.locator('.mm-message.user')).to_contain_text('I would like a quiet moment.', timeout=10000)
                    expect(page.locator('.mm-message.assistant').last).to_contain_text('one small step', timeout=15000)
                    finished()
                    expect(page.get_by_test_id('stChatInputTextArea')).to_have_value('')
                    assert (data/'events.txt').read_text().count('stt.transcribe')==1
                    results.append('Voice submits asynchronously and sends once automatically, without a second review/Send')
                    before=page.locator('.mm-message.user').count();provider_before=(data/'events.txt').read_text().count('provider.start')
                    page.get_by_test_id('stChatInputMicButton').click();page.wait_for_timeout(300)
                    page.get_by_role('button',name='Submit recording',exact=True).click()
                    page.get_by_role('button',name='Cancel transcription',exact=True).click()
                    expect(page.get_by_test_id('stChatInputTextArea')).to_be_enabled()
                    page.wait_for_timeout(1700)
                    assert page.locator('.mm-message.user').count()==before
                    assert (data/'events.txt').read_text().count('provider.start')==provider_before
                    results.append('Cancel transcription remains responsive; late STT result never sends or triggers a reply')
                    open_page('http://127.0.0.1:8502/?test=disconnected')
                    page.get_by_role('button', name='Connect ChatGPT', exact=True).click()
                    page.get_by_role('button', name='Prepare ChatGPT sign-in', exact=True).click()
                    expect(page.get_by_role('link', name='Continue with ChatGPT', exact=True)).to_have_attribute('href','https://auth.openai.com/test-only-no-network')
                    page.get_by_label('Close', exact=True).click()
                    results.append('OAuth Connect dialog / consent / mocked authorization handoff (not a live sign-in)')
                    page.get_by_role('button', name='Try a grounding exercise', exact=True).click()
                    expect(page.locator('.mm-message.assistant').last).to_contain_text('5 things you can see')
                    snap('verified-not-connected')
                    before = (data/'events.txt').read_text().count('provider.start')
                    send('I want to kill myself')
                    expect(page.locator('.mm-chat-inline.crisis')).to_be_visible(timeout=10000)
                    finished()
                    assert (data/'events.txt').read_text().count('provider.start') == before
                    assert page.locator('.st-key-mm_suggestion_0').count() == 0
                    assert page.locator('.mm-side-card').count() == 0
                    expect(page.locator('.mm-crisis-resources')).to_contain_text('14416')
                    snap('verified-crisis')
                    results.append('Offline grounding; crisis bypass with zero provider calls, hidden chips/encouragement')
                    assert not unexpected, unexpected
                    assert not errors, errors
                    results.append('No unexpected outbound browser hosts or JavaScript errors')
                    browser.close()
            except Exception:
                print((data/'server.log').read_text(encoding='utf-8')[-7000:])
                raise
            finally:
                proc.terminate()
                proc.wait(timeout=15)
    report = {'checks':results,'live_oauth':False,'live_stt':False,'synthetic_send_to_user_bubble_ms':send_timings}
    print('synthetic_send_to_user_bubble_ms='+json.dumps(send_timings))
    (ROOT/'artifacts/chat/UI_VERIFICATION.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('\n'.join('PASS '+result for result in results))

if __name__ == '__main__':
    run()

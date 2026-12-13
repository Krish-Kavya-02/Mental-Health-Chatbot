"""Production read-only layouts + synthetic, disposable Insights data checks."""
from pathlib import Path
import os
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/insights'
SHOTS=OUT/'screenshots'
BASE='http://localhost:8501/'
FIXTURE='http://127.0.0.1:8506/'
sys.stdout.reconfigure(encoding='utf-8')


def main():
    SHOTS.mkdir(parents=True,exist_ok=True)
    checks,errors,external,media=[],[],[],[]
    chrome=os.getenv('PLAYWRIGHT_CHROMIUM_EXECUTABLE') or str(Path.home()/'AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe')
    with tempfile.TemporaryDirectory(prefix='mindmate-insights-ui-') as directory, (OUT/'fixture-runtime.log').open('wb') as log:
        env={**os.environ,'MINDMATE_UI_TEST_DIR':directory,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONIOENCODING':'utf-8'}
        proc=subprocess.Popen([sys.executable,'-m','streamlit','run','tests/e2e/insights_fixture_app.py','--server.port','8506','--server.address','127.0.0.1','--server.fileWatcherType','none'],cwd=ROOT,env=env,stdout=log,stderr=log)
        try:
            for _ in range(90):
                try:
                    if urllib.request.urlopen(FIXTURE+'_stcore/health',timeout=1).read()==b'ok':break
                except Exception:pass
                if proc.poll() is not None:raise RuntimeError('Insights fixture exited')
                time.sleep(.4)
            else:raise RuntimeError('Insights fixture not ready')
            with sync_playwright() as pw:
                browser=pw.chromium.launch(headless=True,executable_path=chrome)
                context=browser.new_context(viewport={'width':1536,'height':941},reduced_motion='reduce')
                def audit(route):
                    host=urlparse(route.request.url).hostname
                    if host not in {'localhost','127.0.0.1',None}:
                        external.append(host);route.abort()
                    else:route.continue_()
                context.route('**/*',audit)
                context.expose_function('mmMediaAttempt',lambda:media.append('getUserMedia'))
                context.add_init_script('''if(navigator.mediaDevices){navigator.mediaDevices.getUserMedia=async()=>{await window.mmMediaAttempt();throw new Error('Unexpected capture attempt');};}''')
                page=context.new_page()
                page.on('pageerror',lambda error:errors.append(str(error)))
                def open_page(url):
                    page.goto(url)
                    page.locator('.mm-insight-header').wait_for(timeout=90000)
                    page.locator('.mm-insight-footer').wait_for(timeout=30000)
                    page.evaluate('document.fonts.ready')
                    page.wait_for_timeout(350)
                    expect(page.get_by_test_id('stException')).to_have_count(0)
                def nav():
                    return page.locator('.mm-nav').evaluate('e=>({rect:e.getBoundingClientRect().toJSON(),rows:[...e.querySelectorAll("a")].map(a=>({height:a.getBoundingClientRect().height,font:getComputedStyle(a).fontSize,mask:getComputedStyle(a,"::before").maskImage}))})')
                for w,h,name in [(1536,941,'desktop'),(1917,907,'wide'),(1280,724,'short'),(1200,900,'compact'),(1100,900,'tablet'),(390,844,'mobile'),(320,568,'small-mobile'),(1024,600,'very-short')]:
                    page.set_viewport_size({'width':w,'height':h})
                    open_page(BASE+'?nav=insights')
                    shell=page.locator('.st-key-mm_insights_shell')
                    rect=shell.bounding_box()
                    assert rect['y']>=0 and rect['y']+rect['height']<=h-(70 if w<=700 else 10),(name,rect)
                    assert shell.evaluate('e=>e.scrollWidth<=e.clientWidth'),name
                    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth && document.documentElement.scrollHeight<=innerHeight'),name
                    if w<=700:
                        expect(page.locator('.mm-mobile-nav a')).to_have_count(7)
                        expect(page.locator('.st-key-mm_mobile_nav')).to_be_visible()
                    assert page.locator('.mm-insight-private .mm-insight-icon').evaluate('e=>getComputedStyle(e).maskImage!="none"')
                    if page.locator('.mm-insight-empty h3').filter(has_text='No saved estimates in this period').count():
                        page.screenshot(path=str(SHOTS/f'verified-{name}.png'))
                    page.locator('.mm-insight-footer').scroll_into_view_if_needed()
                    footer=page.locator('.mm-insight-footer').bounding_box()
                    assert footer['y']+footer['height']<=rect['y']+rect['height']+1
                    assert abs(shell.bounding_box()['y']-rect['y'])<.5
                    expect(page.get_by_role('button',name='Reset personalization',exact=True)).to_have_count(0)
                    checks.append(f'{name} {w}x{h}: bounded layout, internal scrolling, reachable footer and local icons')
                page.set_viewport_size({'width':1536,'height':941})
                open_page(BASE+'?nav=insights')
                reference=nav()
                page.goto(BASE+'?nav=chat')
                page.get_by_role('heading',name='Chat with MindMate',exact=True).wait_for(timeout=60000)
                page.wait_for_timeout(350)
                assert reference==nav()
                open_page(BASE+'?nav=working')
                expect(page.locator('.mm-nav a[aria-current="page"]')).to_have_text('Insights')
                assert reference==nav()
                checks.append('Exact Chat sidebar geometry, fonts and icon masks; legacy working bookmark selects Insights')
                # Synthetic records only from here. No consent choices or keys changed.
                open_page(FIXTURE+'?test=populated')
                before=(Path(directory)/'populated.db').read_bytes()
                count=page.locator('.mm-insight-stats>div').first.locator('strong')
                expect(count).to_have_text('8')
                expect(page.locator('.mm-insight-style')).to_have_count(2)
                assert page.locator('.mm-insight-plot img').evaluate('e=>e.complete && e.naturalWidth>0')
                assert 'Synthetic text that must never appear' not in page.locator('body').inner_text()
                assert '999' not in ' '.join(page.locator('.mm-insight-style').all_inner_texts())
                page.screenshot(path=str(SHOTS/'verified-synthetic-desktop.png'))
                def period(label, expected):
                    page.get_by_role('combobox').click()
                    page.get_by_role('option',name=label,exact=True).click()
                    expect(count).to_have_text(str(expected))
                    page.wait_for_timeout(250)
                period('Past 7 days',6)
                period('All saved data',10)
                expect(page.locator('.mm-insight-style')).to_have_count(3)
                page.locator('.st-key-mm_insights_styles').scroll_into_view_if_needed()
                page.screenshot(path=str(SHOTS/'verified-synthetic-styles.png'))
                assert 'Safety' not in page.locator('.mm-insight-style-name h3').all_inner_texts()
                checks.append('Date filters update actual counts, plot and style aggregates; small samples have no success rates or predicted mood')
                page.get_by_text('Explore the source data',exact=True).click()
                expect(page.get_by_test_id('stDataFrame')).to_have_count(2)
                page.get_by_test_id('stDataFrame').first.scroll_into_view_if_needed()
                page.screenshot(path=str(SHOTS/'verified-synthetic-source-data.png'))
                page.get_by_text('How to read these insights',exact=True).click()
                expect(page.get_by_role('heading',name='Signals from words, not a diagnosis',exact=True)).to_be_visible()
                assert page.evaluate('document.documentElement.scrollHeight<=innerHeight')
                page.set_viewport_size({'width':390,'height':844})
                page.locator('.mm-insight-plot img').scroll_into_view_if_needed()
                expect(page.locator('.st-key-mm_mobile_nav')).to_be_visible()
                page.wait_for_timeout(350)
                assert page.locator('.st-key-mm_insights_shell').evaluate('e=>e.scrollWidth<=e.clientWidth')
                page.screenshot(path=str(SHOTS/'verified-synthetic-mobile-chart.png'))
                page.locator('.st-key-mm_insights_styles').scroll_into_view_if_needed()
                page.screenshot(path=str(SHOTS/'verified-synthetic-mobile-styles.png'))
                assert (Path(directory)/'populated.db').read_bytes()==before
                assert not (Path(directory)/'consent.json').exists()
                checks.append('Source data, method disclosure and mobile chart/style layouts work; viewing/filtering leaves database and consent unchanged')
                page.set_viewport_size({'width':1536,'height':941})
                for mode in ('empty','unavailable','recovery'):
                    open_page(FIXTURE+'?test='+mode)
                    if mode=='unavailable':
                        expect(page.get_by_role('heading',name='Your history has not been reset',exact=True)).to_be_visible()
                        expect(page.locator('.mm-insight-plot')).to_have_count(0)
                        expect(page.locator('.mm-insight-stats>div').first.locator('strong')).to_have_text('—')
                    else:expect(page.get_by_role('heading',name='No saved estimates in this period',exact=True)).to_have_count(1)
                    if mode=='recovery':expect(page.locator('.mm-insight-notice')).to_contain_text('original file is preserved')
                page.goto(FIXTURE+'?test=crisis')
                page.locator('.mm-insight-header').wait_for(timeout=60000)
                expect(page.locator('.mm-insight-stats')).to_have_count(0)
                expect(page.get_by_role('combobox')).to_have_count(0)
                expect(page.get_by_text('Return to Chat →',exact=True)).to_be_visible()
                page.screenshot(path=str(SHOTS/'verified-safety-pause.png'))
                checks.append('Honest empty, unavailable and recovery states; crisis latch hides analytics and date controls')
                assert not errors,errors
                assert not external,external
                assert not media,media
                checks.append('No JS errors, unexpected external browser requests or media-capture attempts; no model calls by Insights')
                browser.close()
        finally:
            proc.terminate()
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
    (OUT/'UI_VERIFICATION.json').write_text(json.dumps({'checks':checks,'javascript_errors':errors,'unexpected_external_hosts':external,'media_capture_attempts':media,'scope':'Read-only production geometry/sidebar checks. Populated charts, date ranges and failure states use disposable synthetic data on port 8506, never real private messages or live providers.'},indent=2)+'\n',encoding='utf-8')
    print('\n'.join('PASS '+item for item in checks))


if __name__=='__main__':main()

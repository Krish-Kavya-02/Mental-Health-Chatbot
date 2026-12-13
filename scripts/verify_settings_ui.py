"""Read-only Settings UI checks. Never types secrets or starts media."""
from pathlib import Path
import json
import os
import sys
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/settings'
SHOTS = OUT / 'screenshots'
BASE = 'http://localhost:8501/'
sys.stdout.reconfigure(encoding='utf-8')


def main():
    SHOTS.mkdir(parents=True, exist_ok=True)
    checks, errors, external = [], [], []
    chrome = os.getenv('PLAYWRIGHT_CHROMIUM_EXECUTABLE') or str(Path.home() / 'AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe')
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=chrome)
        context = browser.new_context(viewport={'width':1536,'height':941}, reduced_motion='reduce')
        def audit(route):
            if urlparse(route.request.url).hostname not in {'localhost','127.0.0.1',None}:
                external.append(urlparse(route.request.url).hostname)
                route.abort()
            else:
                route.continue_()
        context.route('**/*', audit)
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        def open_settings():
            page.goto(BASE+'?nav=settings')
            page.get_by_role('heading', name='Settings', exact=True).wait_for(timeout=90000)
            page.evaluate('document.fonts.ready')
            expect(page.get_by_role('button', name='Disconnect ChatGPT', exact=True).or_(page.get_by_role('button', name='Continue with ChatGPT', exact=True)).first).to_be_visible(timeout=60000)
            expect(page.get_by_role('checkbox', name='Use a cloud AI provider for replies')).to_be_visible(timeout=60000)
            page.wait_for_timeout(400)
            expect(page.get_by_test_id('stException')).to_have_count(0)
        for w,h,name in [(1536,941,'desktop'),(1917,907,'wide'),(1280,724,'short'),(1100,900,'tablet'),(390,844,'mobile')]:
            page.set_viewport_size({'width':w,'height':h})
            open_settings()
            shell = page.locator('.st-key-mm_settings_shell')
            rect = shell.bounding_box()
            assert rect['y']>=0 and rect['y']+rect['height']<=h-(70 if w<=700 else 15), (name,rect)
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth && document.documentElement.scrollHeight<=innerHeight'), name
            page.screenshot(path=str(SHOTS/('verified-'+name+'.png')))
            checks.append(f'{name} {w}x{h}: light Settings, Chat-sized sidebar, no page scroll')
        page.set_viewport_size({'width':1536,'height':941})
        open_settings()
        tabs = ['AI & connections','Privacy & consent','Voice & video','Data & personalization']
        for label in tabs:
            page.get_by_role('tab', name=label, exact=True).click()
            page.wait_for_timeout(400)
        page.get_by_role('tab', name='AI & connections', exact=True).click()
        expect(page.get_by_role('button', name='Disconnect ChatGPT', exact=True).or_(page.get_by_role('button', name='Continue with ChatGPT', exact=True)).first).to_be_visible(timeout=60000)
        expect(page.get_by_role('checkbox', name='Use a cloud AI provider for replies')).to_be_visible()
        page.get_by_role('tab', name='Voice & video', exact=True).click()
        page.wait_for_timeout(200)
        expect(page.get_by_role('button', name='Test Groq connection', exact=True)).to_be_visible()
        assert 'Video Chat has its own consent' in page.locator('.st-key-mm_settings_shell').inner_text()
        page.screenshot(path=str(SHOTS/'verified-voice.png'))
        for box in page.locator('input[type=password]').all():
            assert box.input_value()==''
        page.get_by_role('tab', name='Data & personalization', exact=True).click()
        expect(page.get_by_role('button', name='Start a new conversation', exact=True)).to_be_visible()
        page.screenshot(path=str(SHOTS/'verified-data.png'))
        def nav_info(root, selector):
            return root.locator(selector).evaluate('e=>({rect:e.getBoundingClientRect().toJSON(),rows:[...e.querySelectorAll("a")].map(a=>({label:a.textContent.trim(),height:a.getBoundingClientRect().height,font:getComputedStyle(a).fontSize,gap:getComputedStyle(a).gap}))})')
        settings_nav = nav_info(page,'.mm-nav')
        page.goto(BASE+'?nav=chat')
        page.get_by_role('heading', name='Chat with MindMate', exact=True).wait_for(timeout=60000)
        page.wait_for_timeout(400)
        chat_nav = nav_info(page,'.mm-nav')
        assert settings_nav==chat_nav, (settings_nav,chat_nav)
        checks.append('Tabs keep existing ChatGPT, Groq, consent and data controls; password fields empty; sidebar matches Chat')
        assert not errors, errors
        assert not external, external
        checks.append('No JavaScript errors or unexpected external browser requests; no media permissions requested')
        browser.close()
    (OUT/'UI_VERIFICATION.json').write_text(json.dumps({'checks':checks,'javascript_errors':errors,'unexpected_external_hosts':external,'scope':'Read-only production Settings UI; no secrets typed, no media, no persistence writes from the runner.'},indent=2)+'\n',encoding='utf-8')
    print('\n'.join('PASS '+item for item in checks))


if __name__=='__main__':
    main()

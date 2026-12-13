"""Read-only production Video check. Never starts a session, devices or uploads."""
from pathlib import Path
import json
import os
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/video-chat'


def main():
    (OUT / 'screenshots').mkdir(parents=True, exist_ok=True)
    errors, external, media = [], [], []
    chrome = os.getenv('PLAYWRIGHT_CHROMIUM_EXECUTABLE') or str(Path.home() / 'AppData/Local/ms-playwright/chromium-1248/chrome-win64/chrome.exe')
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=chrome)
        context = browser.new_context(viewport={'width':1536, 'height':941}, reduced_motion='reduce')
        def audit(route):
            host = urlparse(route.request.url).hostname
            if host not in {None, 'localhost', '127.0.0.1'}:
                external.append(host)
                route.abort()
            else:
                route.continue_()
        context.route('**/*', audit)
        context.expose_function('recordUnexpectedMedia', lambda: media.append(True))
        context.add_init_script("if(navigator.mediaDevices){navigator.mediaDevices.getUserMedia=async()=>{window.recordUnexpectedMedia();throw new Error('Read-only verification prohibits media capture');};}")
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto('http://localhost:8501/?nav=video-chat')
        expect(page.get_by_test_id('stException')).to_have_count(0)
        iframe = page.locator('iframe[src*="/ui?session_id="]')
        expect(iframe).to_have_count(1, timeout=90000)
        frame = iframe.content_frame
        expect(frame.locator('#startButton')).to_be_visible(timeout=60000)
        expect(frame.locator('#sttStatus')).to_contain_text('automatically', timeout=30000)
        expect(frame.locator('#connectionLabel')).to_have_text('Ready when you are', timeout=30000)
        assert frame.locator('.message').count() == 0
        assert not frame.locator('#textInput').is_enabled()
        page.screenshot(path=str(OUT / 'screenshots/verified-production-voice-lobby.png'))
        frame.locator('#startButton').click()  # Opens choices only. Never confirm.
        expect(frame.locator('#consentDialog')).to_be_visible()
        assert frame.locator('#consentGroq, #consentCloud, #groqStatus, #replyStatus').count() == 0
        expect(frame.locator('#consentDialog')).to_contain_text('Voice and text are processed online')
        assert 'Groq' not in frame.locator('#consentDialog').inner_text()
        assert 'Luna' not in frame.locator('#consentDialog').inner_text()
        assert frame.locator('#consentError').is_hidden()
        assert 'local Whisper' not in frame.locator('#consentDialog').inner_text()
        page.screenshot(path=str(OUT / 'screenshots/verified-production-voice-consent.png'))
        assert not media and not errors and not external
        browser.close()
    report = {'checks':['Fresh production Video route loads automatic voice UI', 'Short provider-free start dialog; removed switches/status text stay absent', 'No session start, capture, transcript, upload or saved-preference mutation', 'No JavaScript errors or external browser requests'], 'javascript_errors':errors, 'unexpected_external_hosts':external, 'media_requests':len(media), 'scope':'Production read-only; opening choices does not save them. No real Groq transcription or physical-device test.'}
    (OUT / 'GROQ_ONLY_PRODUCTION_VERIFICATION.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\n'.join('PASS ' + check for check in report['checks']))


if __name__ == '__main__':
    main()

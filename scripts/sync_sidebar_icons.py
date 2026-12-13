"""Export Video's offline sprite from the same Lucide source as Chat/Home.

Run after changing ai_engine/icons.py; tests detect an out-of-date export.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ai_engine.icons import ICONS, SIDEBAR_BRAND_MARKUP
from ai_engine.navigation import PRIMARY_NAVIGATION


def sidebar_sprite() -> str:
    names = dict.fromkeys([name for _, _, name in PRIMARY_NAVIGATION] + ['leaf'])
    symbols = [f'<symbol id="{name}" viewBox="0 0 24 24">{ICONS[name]}</symbol>' for name in names]
    symbols.append(f'<symbol id="brand" viewBox="0 0 48 48">{SIDEBAR_BRAND_MARKUP}</symbol>')
    return '<svg xmlns="http://www.w3.org/2000/svg"><!-- Generated from ai_engine/icons.py; Lucide icons MIT. -->\n'+'\n'.join(symbols)+'\n</svg>\n'


if __name__ == '__main__':
    target = ROOT / 'ai_engine/video_chat/web/sidebar-icons.svg'
    target.write_text(sidebar_sprite(), encoding='utf-8')
    print('Updated', target.relative_to(ROOT))

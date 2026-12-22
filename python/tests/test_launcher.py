"""The desktop browser must not inherit OpenCV's private Qt plugin path."""
import subprocess
import sys
from pathlib import Path


def test_dashboard_import_preserves_desktop_qt_environment():
    probe = '''
import os, sys
keys = ('QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR')
before = [os.environ.get(key) for key in keys]
import control_panel
assert [os.environ.get(key) for key in keys] == before
assert 'cv2' not in sys.modules
'''
    subprocess.run([sys.executable, '-c', probe], cwd=Path(__file__).resolve().parents[1],
                   check=True, timeout=10)

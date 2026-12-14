"""Headless smoke test: runs the Streamlit app, clicks Predict, fails on any exception."""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

at = AppTest.from_file(str(Path(__file__).resolve().parent / "app.py"), default_timeout=120).run()
if at.exception:
    sys.exit(f"[FAIL] App raised: {at.exception}")
at.button[0].click().run()
if at.exception:
    sys.exit(f"[FAIL] Prediction raised: {at.exception}")
results = [m.value for m in at.success] + [m.value for m in at.warning]
print(f"[PASS] App loaded the committed model and returned: {results}")

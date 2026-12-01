"""Headless smoke tests for the Streamlit entry point and every page.

Run: python -m tests.test_app_smoke
"""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FILES = [
    "app.py",
    "pages/1_Executive_Overview.py",
    "pages/2_Customer_Analytics.py",
    "pages/3_Churn_Prediction.py",
    "pages/4_High_Risk_Customers.py",
    "pages/5_Retention_Strategies.py",
    "pages/6_Model_Performance.py",
]


def main() -> None:
    for file in FILES:
        print(f"Testing {file} ...", end=" ")
        test = AppTest.from_file(file, default_timeout=120).run()
        if test.exception:
            errors = "; ".join(str(ex.value) for ex in test.exception)
            print(f"FAILED: {errors}")
            raise SystemExit(1)
        print(f"OK ({len(test.warning)} warnings)")


if __name__ == "__main__":
    main()

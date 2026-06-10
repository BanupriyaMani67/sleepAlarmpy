"""
main.py
-------
Entry point for AI Smart Sleep Alarm.

Run:
    python main.py
"""

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui import SleepAlarmApp


def main():
    app = SleepAlarmApp()
    app.mainloop()


if __name__ == "__main__":
    main()

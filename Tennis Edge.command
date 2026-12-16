#!/bin/zsh
# Double-click to start the Tennis Edge web app. It opens in your browser.
# Close this Terminal window (or press Ctrl+C) to stop it.
cd "$(dirname "$0")"
.venv/bin/streamlit run app.py --server.headless false --browser.gatherUsageStats false

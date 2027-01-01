"""
Start the web demo:  python run_demo.py            then open http://127.0.0.1:8620
                     python run_demo.py --port 9000
"""

import argparse
import logging

import uvicorn

from webapp.models import Models
from webapp.server import create_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI-RAN web demo")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = this computer only")
    parser.add_argument("--port", type=int, default=8620)
    parser.add_argument("--max-sessions", type=int, default=8, help="simulations at the same time")
    options = parser.parse_args()

    logging.disable(logging.WARNING)  # the engine writes several lines per decision
    print("Loading the two trained models...")
    app = create_app(Models(), options.max_sessions)
    print(f"Open http://{options.host}:{options.port}  (Ctrl+C to stop)")
    uvicorn.run(app, host=options.host, port=options.port, log_level="warning")

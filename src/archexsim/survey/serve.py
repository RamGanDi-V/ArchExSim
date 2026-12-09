"""Run the survey server.  python -m archexsim.survey.serve --config survey/config.json

Access logs are off so no IP addresses are written. Put it behind HTTPS (reverse
proxy on the EU/LRZ VM) whose access log does not record IPs either. Never use a
Gradio/ngrok-style public tunnel for real data collection.
"""

from __future__ import annotations

import argparse

import uvicorn

from .app import create_app
from .config import SurveyConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    app = create_app(SurveyConfig.load(a.config))
    uvicorn.run(app, host=a.host, port=a.port, access_log=False, server_header=False,
                proxy_headers=False)


if __name__ == "__main__":
    main()

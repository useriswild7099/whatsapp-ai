import os
import sys

# Ensure project root is importable when Vercel runs api/index.py
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from server import ChatInsightsHandler


class handler(ChatInsightsHandler):
    """Vercel Python serverless entrypoint."""
    pass

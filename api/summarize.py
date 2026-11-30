import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from api.index import handler as BaseHandler, app as base_app


class handler(BaseHandler):
    target_action = "summarize"


def app(environ, start_response):
    environ["FORCED_ACTION"] = "summarize"
    return base_app(environ, start_response)

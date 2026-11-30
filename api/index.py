from http.server import BaseHTTPRequestHandler
import os
import sys
import traceback

# Ensure project root is importable when Vercel runs api/index.py
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from server import dispatch_request


class handler(BaseHTTPRequestHandler):
    """Vercel native Python serverless handler."""
    target_action = None

    def _send_result(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            req_path = self.path
            if self.target_action and (req_path in ("/", "/api", "/api/index", "") or not req_path.startswith("/api/")):
                req_path = f"/api/{self.target_action}"
            status, content_type, body = dispatch_request("GET", req_path, headers=self.headers)
            self._send_result(status, content_type, body)
        except Exception:
            err = traceback.format_exc().encode("utf-8")
            self._send_result(500, "text/plain; charset=utf-8", err)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length > 0 else b""
            req_path = self.path
            if self.target_action and (req_path in ("/", "/api", "/api/index", "") or not req_path.startswith("/api/")):
                req_path = f"/api/{self.target_action}"
            status, content_type, resp = dispatch_request("POST", req_path, body, headers=self.headers)
            self._send_result(status, content_type, resp)
        except Exception:
            err = traceback.format_exc().encode("utf-8")
            self._send_result(500, "text/plain; charset=utf-8", err)

    def log_message(self, format, *args):
        return


def app(environ, start_response):
    """Vercel WSGI entrypoint."""
    try:
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = environ.get("PATH_INFO", "/")
        query_string = environ.get("QUERY_STRING", "")
        if query_string:
            path = f"{path}?{query_string}"

        forced = environ.get("FORCED_ACTION")
        if forced:
            path = f"/api/{forced}"

        headers_dict = {}
        for k, v in environ.items():
            if k.startswith("HTTP_"):
                headers_dict[k[5:].replace("_", "-").lower()] = str(v)

        # In Vercel rewrites, x-matched-path holds original request path
        matched = environ.get("HTTP_X_MATCHED_PATH") or environ.get("HTTP_X_VERCEL_FORWARDED_FOR")
        if matched and matched.startswith("/api/"):
            headers_dict["x-matched-path"] = matched

        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            length = 0
        body_bytes = environ["wsgi.input"].read(length) if length > 0 else b""

        status_code, content_type, resp_bytes = dispatch_request(method, path, body_bytes, headers=headers_dict)
        status_text = {
            200: "200 OK",
            400: "400 Bad Request",
            404: "404 Not Found",
            405: "405 Method Not Allowed",
            500: "500 Internal Server Error",
        }.get(status_code, f"{status_code} Error")

        start_response(status_text, [
            ("Content-Type", content_type),
            ("Content-Length", str(len(resp_bytes))),
        ])
        return [resp_bytes]
    except Exception:
        err = traceback.format_exc().encode("utf-8")
        start_response("500 Internal Server Error", [
            ("Content-Type", "text/plain; charset=utf-8"),
            ("Content-Length", str(len(err))),
        ])
        return [err]

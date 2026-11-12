"""HTTP code that the clients of qwen38_server share. Python standard library only.

The clients run as `python3 -I tools/X.py`. That mode does not put the tools folder on the import
path, so a client adds it first (see the top of tools/toolcall_client.py).
"""

import http.client
import urllib.error
import urllib.request
from urllib.parse import urlsplit

CHAT_PATH = "/v1/chat/completions"
# Model card, instruct (thinking off) mode. The server defaults are the same; a client sends them
# so that its record shows what was used.
INSTRUCT_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}


class RequestFailed(Exception):
    """No complete HTTP answer: connection refused or reset, timeout, or a cut body."""


class HttpServer:
    def __init__(self, url):
        parts = urlsplit(url)
        if parts.scheme != "http" or not parts.hostname or parts.port is None:
            raise ValueError(f"URL must look like http://host:port, got {url!r}")
        self.url, self.host, self.port = f"http://{parts.hostname}:{parts.port}", parts.hostname, parts.port

    def request(self, path, body=None, timeout=7200):
        """Returns (status, body bytes). Raises RequestFailed when there is no complete answer."""
        headers = {"Content-Type": "application/json"} if body is not None else {}
        request = urllib.request.Request(self.url + path, body, headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            try:
                return e.code, e.read()
            except (OSError, http.client.HTTPException) as cut:
                raise RequestFailed(f"status {e.code}, body cut: {cut!r}") from cut
            finally:
                e.close()
        except (OSError, http.client.HTTPException) as e:  # URLError, timeout, reset, IncompleteRead
            raise RequestFailed(repr(e)) from e

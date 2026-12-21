import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from karpo_decision import remote_images
from karpo_decision.assets import AssetError


@pytest.fixture
def upstream(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/image.png?signature=abc%2Fxyz")
                self.end_headers()
            elif self.path == "/private":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1/image.png")
                self.end_headers()
            else:
                assert self.headers["Host"] == "images.example.com"
                assert self.path == "/image.png?signature=abc%2Fxyz"
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"image contents")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        connect_public = remote_images._public_connection

        def connect(address, timeout, source_address):
            if address == ("images.example.com", 80):
                return socket.create_connection(httpd.server_address, timeout)
            return connect_public(address, timeout, source_address)

        monkeypatch.setattr(remote_images, "_public_connection", connect)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            yield "http://images.example.com"
        finally:
            httpd.shutdown()


def test_download_follows_relative_redirect_and_keeps_encoded_query(upstream):
    images = remote_images.RemoteImages()
    assert images.read(upstream + "/redirect") == b"image contents"


def test_download_rejects_redirect_to_private_address(upstream):
    with pytest.raises(AssetError, match="could not download"):
        remote_images.RemoteImages().read(upstream + "/private")


def test_download_enforces_byte_limit_without_content_length(upstream, monkeypatch):
    monkeypatch.setattr(remote_images, "MAX_BYTES", 8)
    with pytest.raises(AssetError, match="exceed 8 bytes"):
        remote_images.RemoteImages().read(upstream + "/redirect")

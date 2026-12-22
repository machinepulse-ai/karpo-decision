import socket
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from karpo_decision import remote_images
from karpo_decision.assets import AssetError

HOST = "images.example.com"
PUBLIC_IPV6 = "2001:4860:4860::8888"


@pytest.fixture
def upstream(monkeypatch):
    release = threading.Event()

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
            elif self.path == "/other-port":
                self.send_response(302)
                self.send_header("Location", f"http://{HOST}:8443/image.png")
                self.end_headers()
            elif self.path == "/loop":
                self.send_response(302)
                self.send_header("Location", "/loop")
                self.end_headers()
            elif self.path == "/missing":
                self.send_error(404)
            elif self.path == "/incomplete":
                self.send_response(200)
                self.send_header("Content-Length", "12")
                self.end_headers()
                self.wfile.write(b"short")
            elif self.path == "/slow-headers":
                release.wait(2)
            elif self.path in ("/chunked", "/chunked-copy", "/slow"):
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"5\r\nsmall\r\n")
                if self.path == "/slow":
                    release.wait(2)
                with suppress(OSError):
                    self.wfile.write(b"7\r\n chunks\r\n0\r\n\r\n")
            else:
                assert self.headers["Host"] in (HOST, f"{HOST}:443", f"[{PUBLIC_IPV6}]")
                assert self.path == "/image.png?signature=abc%2Fxyz"
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"image contents")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        connect_public = remote_images._public_connection

        def connect(address, deadline):
            if address[0] == HOST:
                assert address[1] in (80, 443)
                return socket.create_connection(httpd.server_address, timeout=2)
            if address == (PUBLIC_IPV6, 80):
                return socket.create_connection(httpd.server_address, timeout=2)
            return connect_public(address, deadline)

        monkeypatch.setattr(remote_images, "_public_connection", connect)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            yield f"http://{HOST}"
        finally:
            release.set()
            httpd.shutdown()


@pytest.mark.parametrize("port_suffix", ["", ":80", ":443"])
def test_download_follows_relative_redirect_and_keeps_encoded_query(upstream, port_suffix):
    images = remote_images.RemoteImages()
    assert images.read(upstream + port_suffix + "/redirect") == b"image contents"


def test_download_rejects_redirect_to_private_address(upstream):
    with pytest.raises(AssetError, match="could not download"):
        remote_images.RemoteImages().read(upstream + "/private")


@pytest.mark.parametrize("port", [0, 8080, 8443])
def test_download_rejects_other_ports_before_connecting(monkeypatch, port):
    def unexpected_connection(*args):
        pytest.fail("a disallowed port must be rejected before connecting")

    monkeypatch.setattr(remote_images, "_public_connection", unexpected_connection)
    with pytest.raises(AssetError, match="require port 80 or 443"):
        remote_images.RemoteImages().read(f"https://{HOST}:{port}/image.png")


def test_download_rechecks_port_after_a_redirect(upstream):
    with pytest.raises(AssetError, match="require port 80 or 443"):
        remote_images.RemoteImages().read(upstream + "/other-port")


def test_download_enforces_byte_limit_without_content_length(upstream, monkeypatch):
    monkeypatch.setattr(remote_images, "MAX_BYTES", 8)
    with pytest.raises(AssetError, match="exceed 8 bytes"):
        remote_images.RemoteImages().read(upstream + "/redirect")


def test_public_ipv6_literal_uses_the_default_port(upstream):
    url = f"http://[{PUBLIC_IPV6}]/image.png?signature=abc%2Fxyz"
    assert remote_images.RemoteImages().read(url) == b"image contents"


@pytest.mark.parametrize("host", ["::1", "fd00::1", "::ffff:127.0.0.1"])
def test_nonpublic_ipv6_literals_are_rejected(host):
    with pytest.raises(AssetError, match="could not download") as error:
        remote_images.RemoteImages().read(f"http://[{host}]/image.png")
    assert str(error.value.__cause__) == "the image host has no reachable address"


@pytest.mark.parametrize(("path", "error"), [
    ("/missing", "HTTP 404"),
    ("/incomplete", "incomplete response"),
    ("/loop", "redirected too many times"),
])
def test_rejected_http_responses(upstream, path, error):
    with pytest.raises(AssetError, match=error):
        remote_images.RemoteImages().read(upstream + path)


def test_chunked_body_respects_the_remaining_request_budget(upstream, monkeypatch):
    monkeypatch.setattr(remote_images, "MAX_BYTES", 20)
    monkeypatch.setattr(remote_images, "READ_CHUNK_SIZE", 4)
    images = remote_images.RemoteImages()
    assert images.read(upstream + "/chunked") == b"small chunks"
    with pytest.raises(AssetError, match="exceed 20 bytes"):
        images.read(upstream + "/chunked-copy")


@pytest.mark.parametrize("path", ["/slow-headers", "/slow"])
def test_headers_and_chunked_body_use_the_overall_deadline(upstream, monkeypatch, path):
    monkeypatch.setattr(remote_images, "DOWNLOAD_TIMEOUT", 0.25)
    start = time.monotonic()
    with pytest.raises(AssetError, match="timed out"):
        remote_images.RemoteImages().read(upstream + path)
    assert time.monotonic() - start < 2

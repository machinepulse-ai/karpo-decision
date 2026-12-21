"""Download HTTP(S) images once per request, with a shared byte limit."""

from __future__ import annotations

import http.client
import ipaddress
import socket
from contextlib import closing
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

from .assets import AssetError
from .protocol import is_web_image_url

MAX_BYTES = 32 * 1024 * 1024
SOCKET_TIMEOUT = 5.0
MAX_REDIRECTS = 5
REDIRECTS = (301, 302, 303, 307, 308)
IPV6_GLOBAL_UNICAST = ipaddress.IPv6Network("2000::/3")


def _public_connection(address: tuple[str, int], timeout: float, source_address: None = None) -> socket.socket:
    """Connect to a checked address directly. The HTTP Host header and TLS still use the original hostname."""
    error = OSError("the image host has no reachable address")
    for family, kind, proto, _, sockaddr in socket.getaddrinfo(*address, type=socket.SOCK_STREAM):
        ip = ipaddress.ip_address(sockaddr[0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            continue
        if isinstance(ip, ipaddress.IPv6Address) and (
            ip not in IPV6_GLOBAL_UNICAST or ip.sixtofour is not None or ip.teredo is not None
        ):
            continue
        sock = socket.socket(family, kind, proto)
        try:
            sock.settimeout(timeout)
            sock.connect(sockaddr)
            return sock
        except OSError as failure:
            sock.close()
            error = failure
    raise error


def _download(url: str, limit: int) -> bytes:
    for _ in range(MAX_REDIRECTS + 1):
        try:
            if not is_web_image_url(url) or any(c.isspace() or ord(c) < 32 or c in "\x7f\\" for c in url):
                raise ValueError
            parts = urlsplit(url)
            port = parts.port
            if not parts.hostname or parts.username is not None or port == 0:
                raise ValueError
            host = parts.hostname.encode("idna").decode("ascii")
        except ValueError as error:
            raise AssetError("invalid HTTP(S) image URL") from error

        connection_type = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        target = quote(parts.path or "/", safe="/%:@!$&'()*+,;=")
        if parts.query:
            target += "?" + quote(parts.query, safe="/%?:@!$&'()*+,;=[]")
        with closing(connection_type(host, port, timeout=SOCKET_TIMEOUT)) as connection:
            # Use the same checked address for the connection, without resolving the hostname again.
            connection._create_connection = _public_connection
            try:
                connection.request("GET", target)
                with connection.getresponse() as response:
                    if response.status in REDIRECTS and (location := response.getheader("Location")):
                        url = urljoin(url, location)
                        continue
                    if response.status != 200:
                        raise AssetError(f"image URL returned HTTP {response.status}")
                    if response.length is not None and response.length > limit:
                        raise AssetError(f"downloaded images exceed {MAX_BYTES} bytes")
                    data = response.read(limit + 1)
                    if len(data) > limit:
                        raise AssetError(f"downloaded images exceed {MAX_BYTES} bytes")
                    if response.length:
                        raise AssetError("image URL returned an incomplete response")
                    return data
            except AssetError:
                raise
            except (OSError, http.client.HTTPException, ValueError) as error:
                raise AssetError("could not download image from HTTP(S) URL") from error
    raise AssetError("image URL redirected too many times")


class RemoteImages:
    def __init__(self) -> None:
        self.downloads: dict[str, bytes] = {}
        self.remaining = MAX_BYTES

    def read(self, value: Any) -> Any:
        if not is_web_image_url(value):
            return value
        if value not in self.downloads:
            data = _download(value, self.remaining)
            self.downloads[value] = data
            self.remaining -= len(data)
        return self.downloads[value]

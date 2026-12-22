"""Download HTTP(S) images once per request, with a shared byte budget and deadline."""

from __future__ import annotations

import http.client
import ipaddress
import socket
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import ExitStack, closing, contextmanager, suppress
from threading import BoundedSemaphore, Thread, Timer
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

from .assets import AssetError
from .protocol import is_web_image_url

MAX_BYTES = 32 * 1024 * 1024
SOCKET_TIMEOUT = 5.0
DOWNLOAD_TIMEOUT = 15.0
READ_CHUNK_SIZE = 64 * 1024
MAX_REDIRECTS = 5
REDIRECTS = (301, 302, 303, 307, 308)
IPV6_GLOBAL_UNICAST = ipaddress.IPv6Network("2000::/3")
DNS_SLOTS = BoundedSemaphore(8)


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _addresses(address: tuple[str, int], deadline: float) -> list[Any]:
    """Bound the caller's DNS wait and the number of lookups that can stay pending after a timeout."""
    try:
        return socket.getaddrinfo(*address, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST)
    except socket.gaierror:
        pass
    if not DNS_SLOTS.acquire(timeout=_remaining(deadline)):
        raise TimeoutError
    result: Future[list[Any]] = Future()

    def resolve() -> None:
        try:
            result.set_result(socket.getaddrinfo(*address, type=socket.SOCK_STREAM))
        except Exception as error:
            result.set_exception(error)
        finally:
            DNS_SLOTS.release()

    try:
        Thread(target=resolve, daemon=True).start()
    except RuntimeError as error:
        DNS_SLOTS.release()
        raise OSError("could not start image host lookup") from error
    return result.result(timeout=_remaining(deadline))


def _public_connection(address: tuple[str, int], deadline: float) -> socket.socket:
    """Connect to a checked address directly. The HTTP Host header and TLS still use the original hostname."""
    error = OSError("the image host has no reachable address")
    for family, kind, proto, _, sockaddr in _addresses(address, deadline):
        ip = ipaddress.ip_address(sockaddr[0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            continue
        if isinstance(ip, ipaddress.IPv6Address) and (
            ip not in IPV6_GLOBAL_UNICAST or ip.sixtofour is not None or ip.teredo is not None
        ):
            continue
        sock = socket.socket(family, kind, proto)
        try:
            sock.settimeout(min(SOCKET_TIMEOUT, _remaining(deadline)))
            sock.connect(sockaddr)
            return sock
        except OSError as failure:
            sock.close()
            error = failure
    raise error


@contextmanager
def _close_at_deadline(sock: socket.socket, deadline: float) -> Iterator[None]:
    """Interrupt blocked TLS, header and body reads, including reads that keep receiving data."""
    with closing(sock.dup()) as connection:
        # Keep a reference to the same connection when TLS or HTTP takes ownership of the original socket.
        def shutdown() -> None:
            with suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)

        timer = Timer(_remaining(deadline), shutdown)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            timer.join()


def _read_body(response: http.client.HTTPResponse, limit: int, deadline: float) -> bytes:
    if response.length is not None and response.length > limit:
        raise AssetError(f"downloaded images exceed {MAX_BYTES} bytes")
    data = bytearray()
    while True:
        _remaining(deadline)
        chunk = response.read1(min(READ_CHUNK_SIZE, limit - len(data) + 1))
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > limit:
            raise AssetError(f"downloaded images exceed {MAX_BYTES} bytes")
    _remaining(deadline)
    if response.length:
        raise AssetError("image URL returned an incomplete response")
    return bytes(data)


def _download(url: str, limit: int, deadline: float) -> bytes:
    for _ in range(MAX_REDIRECTS + 1):
        try:
            if not is_web_image_url(url) or any(c.isspace() or ord(c) < 32 or c in "\x7f\\" for c in url):
                raise ValueError
            parts = urlsplit(url)
            host, port = parts.hostname, parts.port
            if not host or parts.username is not None:
                raise ValueError
            try:
                ipaddress.ip_address(host)
            except ValueError:
                host = host.encode("idna").decode("ascii")
        except ValueError as error:
            raise AssetError("invalid HTTP(S) image URL") from error

        connection_type = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        port = connection_type.default_port if port is None else port
        if port not in (80, 443):
            raise AssetError("HTTP(S) image downloads require port 80 or 443")
        try:
            target = quote(parts.path or "/", safe="/%:@!$&'()*+,;=")
            if parts.query:
                target += "?" + quote(parts.query, safe="/%?:@!$&'()*+,;=[]")
            with ExitStack() as stack:
                connection = stack.enter_context(closing(connection_type(host, port, timeout=SOCKET_TIMEOUT)))

                def connect(address: tuple[str, int], _timeout: float, _source_address: None) -> socket.socket:
                    sock = _public_connection(address, deadline)
                    try:
                        stack.enter_context(_close_at_deadline(sock, deadline))
                    except BaseException:
                        sock.close()
                        raise
                    return sock

                connection._create_connection = connect
                connection.request("GET", target)
                with connection.getresponse() as response:
                    _remaining(deadline)
                    if response.status in REDIRECTS and (location := response.getheader("Location")):
                        url = urljoin(url, location)
                        continue
                    if response.status != 200:
                        raise AssetError(f"image URL returned HTTP {response.status}")
                    return _read_body(response, limit, deadline)
        except TimeoutError as error:
            raise AssetError("image download timed out") from error
        except AssetError:
            raise
        except (OSError, http.client.HTTPException, ValueError) as error:
            if time.monotonic() >= deadline:
                raise AssetError("image download timed out") from error
            if isinstance(error, http.client.IncompleteRead):
                raise AssetError("image URL returned an incomplete response") from error
            raise AssetError("could not download image from HTTP(S) URL") from error
    raise AssetError("image URL redirected too many times")


class RemoteImages:
    def __init__(self, *, allow: bool = True) -> None:
        self.allow = allow
        self.downloads: dict[str, bytes] = {}
        self.decoded: dict[bytes, Any] = {}
        self.remaining = MAX_BYTES
        self.deadline: float | None = None

    def read(self, value: Any) -> Any:
        if not is_web_image_url(value):
            return value
        if not self.allow:
            raise AssetError("HTTP(S) image downloads are disabled on this server")
        if value not in self.downloads:
            if self.deadline is None:
                self.deadline = time.monotonic() + DOWNLOAD_TIMEOUT
            data = _download(value, self.remaining, self.deadline)
            self.downloads[value] = data
            self.remaining -= len(data)
        return self.downloads[value]

    def open(self, value: Any, decode: Callable[[Any], Any]) -> tuple[Any, Any]:
        """Return the source and its pixels, reusing decoded remote content in this request."""
        source = self.read(value)
        if source is value:
            return source, decode(source)
        if source not in self.decoded:
            self.decoded[source] = decode(source)
        return source, self.decoded[source]

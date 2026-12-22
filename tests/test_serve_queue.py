"""Requests in line for the GPU, over real HTTP on CPU: one past the limit on its tokens or its images is refused
without waiting, one whose client left while it waited does not run, and the wait shows as ``queue``. The runner is
the server's own; the decider is a fake whose pass holds the GPU until the test lets it go. The check of the client
runs on real sockets, and on the channel to another rank without a process group."""

import http.client
import json
import socket
import struct
import threading
import time
import types

import pytest

from karpo_decision.serve import server

#: How long a test waits for a response, a thread or a log line before calling it stuck.
WAIT_SECONDS = 10.0
#: How long a request is kept in line behind a busy GPU.
QUEUED_SECONDS = 0.2
#: The server's limit on a request's tokens, and the tokens of a question's sequence by its key (any other: 7).
LIMIT = 100
TOKENS = {"huge": LIMIT + 1}
#: The server's limit on a request's images, and the images a question's sequence reads by its key (any other: none).
IMAGE_LIMIT = 3
IMAGES = {"pictures": IMAGE_LIMIT + 1, "picture": 1}
QUESTION = {"type": "noul", "instructions": "Is the page blank?"}


class Decider:
    """Plans one sequence per question; each pass holds the GPU until ``gate`` is set."""

    def __init__(self):
        self.gate, self.running = threading.Event(), threading.Event()
        self.prepared, self.ran = [], []

    def plan(self, request, **image_limits):
        return [types.SimpleNamespace(key=key, length=TOKENS.get(key, 7),
                                      images=(None,) * IMAGES[key] if key in IMAGES else None)
                for key in request["questions"]]

    def prepare(self, plan):
        self.prepared += [part.key for part in plan]
        return plan

    def decide(self, request, plans):
        self.ran += list(request["questions"])
        self.running.set()
        self.gate.wait(WAIT_SECONDS)
        return {"answers": {key: {"answer": "A"} for key in request["questions"]},
                "usage": {"input_tokens": sum(part.length for part in plans[0])}}


class Logs:
    """The server's log lines as they come: a request logs after it answers."""

    def __init__(self):
        self.lines, self.added = [], threading.Condition()

    def __call__(self, **fields):
        with self.added:
            self.lines.append(fields)
            self.added.notify_all()

    def wait(self, count):
        with self.added:
            assert self.added.wait_for(lambda: len(self.lines) >= count, WAIT_SECONDS)
            return list(self.lines)


@pytest.fixture
def gpu(monkeypatch):
    """A server running its requests on one fake GPU, its decider and its log lines."""
    monkeypatch.setattr(server.torch.cuda, "set_device", lambda device: None)
    decider, logs = Decider(), Logs()
    monkeypatch.setattr(server, "log", logs)
    httpd = server.Server(("127.0.0.1", 0), server.Ranks(server.Runner(decider, "cpu"), []), "test", {},
                          max_request_tokens=LIMIT, max_request_images=IMAGE_LIMIT)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd, decider, logs
    decider.gate.set()
    httpd.shutdown()
    httpd.server_close()


def send(httpd, key):
    """Sends a request with one question, ``key``, and returns its connection, to read the response from."""
    connection = http.client.HTTPConnection(*httpd.server_address, timeout=WAIT_SECONDS)
    connection.request("POST", "/v1/systemone", json.dumps({"state": "page", "questions": {key: QUESTION}}),
                       {"Content-Type": "application/json"})
    return connection


def answer(connection):
    """The response on ``connection``, read whole before it is closed: its status, its Server-Timing metrics (their
    durations, in order; None without the header) and its body."""
    response = connection.getresponse()
    header, body = response.getheader("Server-Timing"), json.loads(response.read())
    connection.close()
    timing = header and {name: float(duration.removeprefix("dur=")) for name, duration in
                         (metric.strip().split(";") for metric in header.split(","))}
    return response.status, timing, body


def until(condition):
    end = time.monotonic() + WAIT_SECONDS
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    return condition()


def test_a_request_past_the_limit_is_refused_while_the_gpu_is_busy(gpu):
    httpd, decider, logs = gpu
    first = send(httpd, "first")
    assert decider.running.wait(WAIT_SECONDS)  # the first request holds the GPU
    status, _, body = answer(send(httpd, "huge"))
    message = "the request needs 101 tokens; the limit is 100"
    assert status == 422 and body["error"]["message"] == message
    assert not decider.gate.is_set()  # refused while the GPU was still busy
    assert logs.wait(1) == [{"event": "request", "status": 422, "error": message, "tokens": 101, "sequences": 1}]
    decider.gate.set()
    assert answer(first)[0] == 200
    assert decider.prepared == ["first"] and decider.ran == ["first"]


def test_a_request_past_the_limit_on_its_images_is_refused_while_the_gpu_is_busy(gpu):
    httpd, decider, logs = gpu
    first = send(httpd, "picture")
    assert decider.running.wait(WAIT_SECONDS)  # the first request holds the GPU
    status, _, body = answer(send(httpd, "pictures"))
    message = "the request needs 4 images; the limit is 3"
    assert status == 422 and body["error"]["message"] == message
    assert not decider.gate.is_set()  # refused while the GPU was still busy
    assert logs.wait(1) == [{"event": "request", "status": 422, "error": message, "tokens": 7, "sequences": 1,
                             "images": 4}]
    decider.gate.set()
    assert answer(first)[0] == 200
    assert logs.wait(2)[1]["images"] == 1  # what the request that ran read
    assert decider.prepared == ["picture"] and decider.ran == ["picture"]


def test_requests_whose_clients_left_while_they_waited_do_not_run(gpu):
    httpd, decider, logs = gpu
    first = send(httpd, "first")
    assert decider.running.wait(WAIT_SECONDS)
    second = send(httpd, "second")
    assert until(lambda: decider.prepared == ["first", "second"])  # in line for the GPU lock, its pixels ready
    third = send(httpd, "third")
    assert until(lambda: httpd.ranks.busy == [3])  # in line for a slot to prepare in, both held
    second.close()
    third.close()
    decider.gate.set()
    assert answer(first)[0] == 200
    gone = [line for line in logs.wait(3) if line["status"] == server.CLIENT_GONE]
    assert len(gone) == 2 and all(line.keys() == {"event", "status", "error", "tokens", "sequences", "images",
                                                  "queue_ms", "total_ms"} and line["tokens"] == 7 for line in gone)
    assert decider.ran == ["first"] and decider.prepared == ["first", "second"]
    assert answer(send(httpd, "fourth"))[0] == 200  # they gave their slots and the GPU back
    assert decider.ran == ["first", "fourth"] and httpd.ranks.busy == [0]


def test_a_queued_request_shows_its_wait_as_queue_within_model(gpu):
    httpd, decider, logs = gpu
    first = send(httpd, "first")
    assert decider.running.wait(WAIT_SECONDS)
    second = send(httpd, "second")
    assert until(lambda: decider.prepared == ["first", "second"])
    time.sleep(QUEUED_SECONDS)
    decider.gate.set()
    ran, queued = answer(first)[1], answer(second)[1]
    assert list(queued) == ["encode", "share", "model", "queue"]  # the first three where they were
    assert queued["model"] >= queued["queue"] > QUEUED_SECONDS * 1000 / 2 > ran["queue"]
    assert sorted(line["queue_ms"] for line in logs.wait(2)) == [ran["queue"], queued["queue"]]


class Line(server.Channel):
    """A channel to another rank that answers at once, without a process group."""

    def __init__(self):
        super().__init__(None, 1)
        self.sent = []

    def send(self, message):
        self.sent.append(message)

    def receive(self):
        return "answers"


def test_another_rank_is_not_handed_a_request_whose_client_left():
    here, client = socket.socketpair()
    line = Line()
    assert line.call("request", server.Ticket(here))[0] == "answers"
    client.close()
    with pytest.raises(server.ClientGone):
        line.call("request", server.Ticket(here))
    assert line.sent == ["request"] and not line.lock.locked()
    here.close()


@pytest.fixture
def connection():
    """The server's end of a TCP connection on loopback, with the handler's timeout, and the client's end."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        client = socket.create_connection(listener.getsockname())
        accepted, _ = listener.accept()
    accepted.settimeout(server.Handler.timeout)
    yield accepted, client
    accepted.close()
    client.close()


def test_an_idle_connection_is_connected_at_once(connection):
    start = time.monotonic()
    assert server.connected(connection[0])
    assert time.monotonic() - start < 1  # never waits out the socket's timeout


def test_a_connection_with_more_to_read_is_connected_and_keeps_it(connection):
    accepted, client = connection
    client.sendall(b"GET")
    assert server.connected(accepted)
    assert accepted.recv(3) == b"GET"


def test_a_connection_its_client_closed_is_not(connection):
    accepted, client = connection
    client.close()
    assert until(lambda: not server.connected(accepted))


def test_a_connection_its_client_reset_is_not(connection):
    accepted, client = connection
    client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    client.close()
    assert until(lambda: not server.connected(accepted))

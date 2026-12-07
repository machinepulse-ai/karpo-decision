"""Requests in line for the GPU, over real HTTP on CPU: one past the limit on its tokens is refused without waiting.
The runner is the server's own; the decider is a fake whose pass holds the GPU until the test lets it go."""

import http.client
import json
import threading
import types

import pytest

from karpo_decision.serve import server

#: How long a test waits for a response, a thread or a log line before calling it stuck.
WAIT_SECONDS = 10.0
#: The server's limit on a request's tokens, and the tokens of a question's sequence by its key (any other: 7).
LIMIT = 100
TOKENS = {"huge": LIMIT + 1}
QUESTION = {"type": "noul", "instructions": "Is the page blank?"}


class Decider:
    """Plans one sequence per question; each pass holds the GPU until ``gate`` is set."""

    def __init__(self):
        self.gate, self.running = threading.Event(), threading.Event()
        self.prepared, self.ran = [], []

    def plan(self, request):
        return [types.SimpleNamespace(key=key, length=TOKENS.get(key, 7)) for key in request["questions"]]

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
                          max_request_tokens=LIMIT)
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


def test_a_request_past_the_limit_is_refused_while_the_gpu_is_busy(gpu):
    httpd, decider, logs = gpu
    first = send(httpd, "first")
    assert decider.running.wait(WAIT_SECONDS)  # the first request holds the GPU
    response = send(httpd, "huge").getresponse()
    message = "the request needs 101 tokens; the limit is 100"
    assert response.status == 422 and json.loads(response.read())["error"]["message"] == message
    assert not decider.gate.is_set()  # refused while the GPU was still busy
    assert logs.wait(1) == [{"event": "request", "status": 422, "error": message, "tokens": 101, "sequences": 1}]
    decider.gate.set()
    assert first.getresponse().status == 200
    assert decider.prepared == ["first"] and decider.ran == ["first"]

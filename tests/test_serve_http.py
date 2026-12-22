"""POST /v1/systemone over real HTTP on CPU: status codes as TypeSafe's System One gives them, usage keys, compressed
and multipart bodies. The ranks and the decider are fakes; the decider checks the contract and the assets."""

import gzip
import http.client
import json
import sys
import threading
import types

import pytest
import torch

from karpo_decision.assets import resolve
from karpo_decision.encoding import ImageError, LengthError
from karpo_decision.protocol import validate
from karpo_decision.serve import server, wire

zstd = pytest.importorskip("compression.zstd" if sys.version_info >= (3, 14) else "backports.zstd")

#: The sequences the fake decider plans for a question, by its key (any other: one of 7 tokens): "huge" passes the
#: default limit on the tokens of a request by 2, "full" reaches it.
SEQUENCES = {"huge": [60_001, 60_001], "full": [60_000, 60_000]}
#: The images each of a question's sequences reads, by its key (any other: one sequence without images): "gallery"
#: passes the default limit on a request's images by 1, "album" reaches it.
IMAGES = {"gallery": [33, 32], "album": [32, 32]}


class FakeDecider:
    def plan(self, request, **image_limits):
        validate(request)
        resolve(request)
        if "long" in request["questions"]:
            raise LengthError("question 'long' needs 9 tokens; the limit is 8")
        if request.get("images") == ["data:image/png;base64,broken"]:
            raise OSError("cannot identify image file")
        self.seen = request
        plan = []
        for key in request["questions"]:
            if key in IMAGES:
                plan += [types.SimpleNamespace(length=7, images=(None,) * n) for n in IMAGES[key]]
            else:
                plan += [types.SimpleNamespace(length=n, images=None) for n in SEQUENCES.get(key, [7])]
        return plan


class FakeRanks:
    decider = FakeDecider()

    def run(self, questions, plan, ticket=None):
        if "undecodable" in questions:
            raise ImageError("an image does not decode: image file is truncated")
        if "crash" in questions:
            raise RuntimeError("rank 1: OutOfMemoryError")
        return {"answers": {key: {"answer": "A"} for key in questions}, "usage": {"input_tokens": 7}}, 0.0


@pytest.fixture
def post(request):
    """POSTs to a server with the default limits on a request's tokens and images, or those a test passes
    (``indirect``: ``{"tokens": ..., "images": ...}``)."""
    limits = getattr(request, "param", {})
    httpd = server.Server(("127.0.0.1", 0), FakeRanks(), "test", {},
                          max_request_tokens=limits.get("tokens", server.DEFAULT_MAX_REQUEST_TOKENS),
                          max_request_images=limits.get("images", server.DEFAULT_MAX_REQUEST_IMAGES))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def send(body, headers=None, data=None):
        connection = http.client.HTTPConnection(*httpd.server_address, timeout=10)
        content = json.dumps(body).encode() if data is None else data
        connection.request("POST", "/v1/systemone", content, {"Content-Type": "application/json", **(headers or {})})
        response = connection.getresponse()
        result = response.status, json.loads(response.read())
        connection.close()
        return result

    yield send
    httpd.shutdown()
    httpd.server_close()


QUESTION = {"type": "noul", "instructions": "Is the page blank?"}
BODY = {"state": "page", "questions": {"blank": QUESTION}}


def test_usage_reports_input_and_output_tokens_in_snake_case(post):
    status, body = post(BODY)
    assert status == 200
    assert body["usage"] == {"input_tokens": 7, "output_tokens": 0}


def test_a_question_too_long_answers_422(post):
    status, body = post({"state": "page", "questions": {"long": QUESTION}})
    assert status == 422
    assert "the limit is 8" in body["error"]["message"]


def test_a_request_past_the_limit_on_its_tokens_answers_422(post):
    status, body = post({"state": "page", "questions": {"huge": QUESTION}})
    assert status == 422
    assert body["error"]["message"] == ("the request needs 120002 tokens in 2 parts, each with the whole state and "
                                        "images; the limit is 120000")


def test_a_request_at_the_limit_on_its_tokens_runs(post):
    assert post({"state": "page", "questions": {"full": QUESTION}})[0] == 200


@pytest.mark.parametrize("post", [{"tokens": 0}], indirect=True)
def test_a_limit_of_0_lets_a_request_of_any_size_run(post):
    assert post({"state": "page", "questions": {"huge": QUESTION}})[0] == 200


def test_the_limit_on_a_requests_tokens_comes_from_the_environment():
    assert server.request_token_limit({}) == server.DEFAULT_MAX_REQUEST_TOKENS == 120_000
    assert server.request_token_limit({server.MAX_REQUEST_TOKENS_ENV: " "}) == 120_000
    assert server.request_token_limit({server.MAX_REQUEST_TOKENS_ENV: "50000"}) == 50_000
    assert server.request_token_limit({server.MAX_REQUEST_TOKENS_ENV: "0"}) == 0


@pytest.mark.parametrize("value", ["-1", "1e5", "12.5", "all"])
def test_a_limit_that_is_not_a_whole_number_is_refused(value):
    with pytest.raises(ValueError, match=server.MAX_REQUEST_TOKENS_ENV):
        server.request_token_limit({server.MAX_REQUEST_TOKENS_ENV: value})
    with pytest.raises(ValueError, match=server.MAX_REQUEST_IMAGES_ENV):
        server.request_image_limit({server.MAX_REQUEST_IMAGES_ENV: value})


def test_full_bf16_reductions_are_off_unless_the_environment_asks():
    matmul = torch.backends.cuda.matmul
    before = matmul.allow_bf16_reduced_precision_reduction
    try:
        matmul.allow_bf16_reduced_precision_reduction = True
        for unset in ({}, {server.BF16_FULL_REDUCTION_ENV: " "}, {server.BF16_FULL_REDUCTION_ENV: "0"}):
            assert server.bf16_full_reduction(unset) is False
            assert matmul.allow_bf16_reduced_precision_reduction is True
        assert server.bf16_full_reduction({server.BF16_FULL_REDUCTION_ENV: "1"}) is True
        assert matmul.allow_bf16_reduced_precision_reduction is False
    finally:
        matmul.allow_bf16_reduced_precision_reduction = before


@pytest.mark.parametrize("value", ["2", "true", "yes"])
def test_a_full_bf16_reduction_setting_other_than_0_or_1_is_refused(value):
    with pytest.raises(ValueError, match=server.BF16_FULL_REDUCTION_ENV):
        server.bf16_full_reduction({server.BF16_FULL_REDUCTION_ENV: value})


def test_a_request_past_the_limit_on_its_images_answers_422(post):
    status, body = post({"state": "page", "questions": {"gallery": QUESTION}})
    assert status == 422
    assert body["error"]["message"] == ("the request needs 65 images in 2 parts, each with the whole state and "
                                        "images; the limit is 64")


def test_a_request_at_the_limit_on_its_images_runs(post):
    assert post({"state": "page", "questions": {"album": QUESTION}})[0] == 200


@pytest.mark.parametrize("post", [{"images": 0}], indirect=True)
def test_a_limit_of_0_lets_a_request_read_any_number_of_images(post):
    assert post({"state": "page", "questions": {"gallery": QUESTION}})[0] == 200


@pytest.mark.parametrize("post", [{"images": 3}], indirect=True)
def test_a_request_in_one_sequence_past_the_limit_on_its_images_answers_422(post):
    status, body = post({"state": "page", "questions": {"q": QUESTION},
                         "images": ["data:image/png;base64,AAAA"] * 4})
    assert status == 422 and body["error"]["message"] == "the request needs 4 images; the limit is 3"


def test_the_limit_on_a_requests_images_comes_from_the_environment():
    assert server.request_image_limit({}) == server.DEFAULT_MAX_REQUEST_IMAGES == 64
    assert server.request_image_limit({server.MAX_REQUEST_IMAGES_ENV: " "}) == 64
    assert server.request_image_limit({server.MAX_REQUEST_IMAGES_ENV: "32"}) == 32
    assert server.request_image_limit({server.MAX_REQUEST_IMAGES_ENV: "0"}) == 0


def test_a_request_outside_the_contract_answers_422(post):
    status, body = post({"state": "page", "questions": {"where": {"type": "box", "instructions": "Find the cat"}}})
    assert status == 422 and "type must be" in body["error"]["message"]
    status, body = post([1])
    assert status == 422 and "JSON object" in body["error"]["message"]


def test_a_body_that_is_not_json_answers_400(post):
    status, _ = post(None, data=b"{not json")
    assert status == 400


PNG = "data:image/png;base64,iVBORw0KGgo="


def test_an_image_request_reaches_the_decider(post):
    status, body = post({"state": {"viewport_screenshot": {"type": "image_url", "image_url": {"url": PNG}}},
                         "questions": {"q": QUESTION}, "images": [PNG]})
    assert status == 200 and FakeRanks.decider.seen["images"] == [PNG]


def test_an_image_path_is_refused(post):
    status, body = post({"state": "", "questions": {"q": QUESTION}, "images": ["/etc/passwd"]})
    assert status == 400 and "data:image" in body["error"]["message"]


def test_an_image_that_does_not_decode_is_a_bad_request(post):
    status, _ = post({"state": "", "questions": {"q": QUESTION}, "images": ["data:image/png;base64,broken"]})
    assert status == 400


def test_an_image_whose_pixels_do_not_decode_when_it_runs_answers_400(post):
    status, body = post({"state": "", "questions": {"undecodable": QUESTION}})
    assert status == 400 and "does not decode" in body["error"]["message"]


def test_any_other_failure_while_it_runs_answers_500(post):
    status, body = post({"state": "", "questions": {"crash": QUESTION}})
    assert status == 500 and body["error"]["message"] == "inference failed"


ASSET = {"type": "image", "format": "png", "data_base64": "iVBORw0KGgo="}


def test_assets_reach_the_decider(post):
    status, _ = post({"state": {"shot": "<a>"}, "questions": {"q": QUESTION}, "assets": {"<a>": ASSET}})
    assert status == 200 and FakeRanks.decider.seen["assets"] == {"<a>": ASSET}


def test_asset_rules_answer_400_and_asset_fields_422(post):
    status, body = post({"state": "no reference", "questions": {"q": QUESTION}, "assets": {"<a>": ASSET}})
    assert status == 400 and "not referenced" in body["error"]["message"]
    status, _ = post({"state": "<a>", "questions": {"q": QUESTION}, "assets": {}})
    assert status == 422
    status, _ = post({"state": "<a>", "questions": {"q": QUESTION}, "assets": {"<a>": {"data_base64": "AA=="}}})
    assert status == 422


@pytest.mark.parametrize(("coding", "compress"), [("gzip", gzip.compress), ("x-gzip", gzip.compress),
                                                  ("zstd", zstd.compress)])
def test_compressed_bodies_are_read(post, coding, compress):
    status, _ = post(None, {"Content-Encoding": coding}, compress(json.dumps(BODY).encode()))
    assert status == 200 and FakeRanks.decider.seen["state"] == "page"


def test_compression_errors(post):
    assert post(None, {"Content-Encoding": "br"}, b"x")[0] == 415
    assert post(None, {"Content-Encoding": "gzip, zstd"}, b"x")[0] == 415
    assert post(None, {"Content-Encoding": "gzip"}, b"not gzip")[0] == 400
    assert post(None, {"Content-Encoding": "gzip"}, gzip.compress(b" " * (server.MAX_BODY_BYTES + 1)))[0] == 413


def test_a_content_length_past_the_limit_answers_413(post):
    assert post(None, {"Content-Length": str(server.MAX_BODY_BYTES + 1)}, b"")[0] == 413


def multipart(request, parts, boundary="b0undary"):
    chunks = []
    for name, data in [("request", json.dumps(request).encode()), *parts]:
        chunks += [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n'
                   f"Content-Type: application/octet-stream\r\n\r\n".encode(), data, b"\r\n"]
    chunks.append(f"--{boundary}--\r\n".encode())
    return {"Content-Type": f"multipart/form-data; boundary={boundary}"}, b"".join(chunks)


def test_a_multipart_body_gives_each_asset_its_part(post):
    headers, data = multipart({"state": "<a>", "questions": {"q": QUESTION},
                               "assets": {"<a>": {"type": "image", "part": "asset-0"}}}, [("asset-0", b"\x89PNG..")])
    status, _ = post(None, {**headers, "Content-Encoding": "zstd"}, zstd.compress(data))
    assert status == 200
    assert FakeRanks.decider.seen["assets"] == {"<a>": {"type": "image", "data": b"\x89PNG.."}}


def test_multipart_rules_answer_400(post):
    headers, data = multipart({"state": "s", "questions": {"q": QUESTION}}, [("asset-0", b"x")])
    status, body = post(None, headers, data)
    assert status == 400 and "exactly one asset" in body["error"]["message"]
    status, _ = post({"state": "<a>", "questions": {"q": QUESTION}, "assets": {"<a>": {"part": "asset-0"}}})
    assert status == 400


def test_a_text_state_with_an_object_typed_image_url_stays_text(post):
    status, _ = post({"state": {"form": [{"name": "avatar", "type": "image_url"}]}, "questions": {"q": QUESTION}})
    assert status == 200


def test_a_claimed_asset_of_another_type_answers_422(post):
    headers, data = multipart({"state": "<a>", "questions": {"q": QUESTION},
                               "assets": {"<a>": {"type": "video", "part": "asset-0"}}}, [("asset-0", b"x")])
    assert post(None, headers, data)[0] == 422


def test_a_body_of_too_many_gzip_members_answers_400(post):
    assert post(None, {"Content-Encoding": "gzip"}, gzip.compress(b" ") * (wire.MAX_MEMBERS + 1))[0] == 400


def test_the_warm_up_answers_several_questions_and_then_the_first_alone():
    asked = []
    decider = types.SimpleNamespace(decide=lambda request: asked.append(list(request["questions"])))
    server.warm_up(decider, server.screenshot_request())
    assert asked == [list(server.SCREENSHOT_WARMUP_QUESTIONS), list(server.SCREENSHOT_WARMUP_QUESTIONS)[:1]]
    assert len(server.SCREENSHOT_WARMUP_QUESTIONS) > 1
    asked.clear()
    server.warm_up(decider, {"state": "page", "questions": {"only": {"type": "noul", "instructions": "?"}}})
    assert asked == [["only"]]

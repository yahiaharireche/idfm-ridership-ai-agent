# Automatic tests for the API, api.py. Free: the fake model of test_agent.py
# plays the model's part, so no question is ever really asked.
#
# Two kinds of test here. Most call answer_question directly, which is where
# the limits and the money are decided. The ones at the end go through HTTP,
# with TestClient, to check what a caller actually receives: the status codes,
# the key, and the shape of the JSON.
#
# Run from the project root:  .venv/bin/python -m pytest tests

import types

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api
from agent import agent, limits, settings, tools
from tests.test_agent import BrokenClient, FakeClient, reply

QUERY = '{"sql": "SELECT 41 + 1 AS n"}'
BAD_QUERY = '{"sql": "SELECT nothing_here"}'
WARNINGS = '{"start": "2016-01-01", "end": "2016-12-31"}'


@pytest.fixture(scope="module")
def db():
    connection = tools.connect()
    yield connection
    connection.close()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(limits, "DATABASE", str(tmp_path / "limits.sqlite"))
    monkeypatch.setattr(limits, "QUESTIONS_PER_MINUTE", 3)
    monkeypatch.setattr(limits, "DAILY_SPENDING_LIMIT", 0.50)
    monkeypatch.setattr(limits, "RESERVED_PER_QUESTION", 0.10)
    monkeypatch.setattr(settings, "API_KEYS", ())


def today_spent():
    db = limits.connect()
    row = db.execute("SELECT SUM(spent) FROM spending").fetchone()
    db.close()
    return row[0] or 0.0


def ask(question, ip, client, db, with_steps=True):
    return api.answer_question(question, ip, client, db, with_steps)


def refused(question, ip, client, db):
    """The HTTP error one question is refused with."""
    with pytest.raises(HTTPException) as refusal:
        ask(question, ip, client, db)
    return refusal.value


# --- the evidence behind an answer ---

def test_the_answer_carries_the_evidence(db):
    client = FakeClient([
        reply(calls=[("a", "run_query", QUERY), ("b", "warnings_for_period", WARNINGS)]),
        reply("The answer is 42."),
    ])
    body = ask("question", "1.1.1.1", client, db)
    assert body["answer"] == "The answer is 42."
    assert body["step_count"] == 2 and body["cost"] == pytest.approx(0.002)
    assert body["queries"] == [{"sql": "SELECT 41 + 1 AS n", "failed": False}]
    assert "known problems" in body["warnings"][0]
    assert [step["step"] for step in body["steps"]] == [1, 2]
    assert body["steps"][1]["tool_calls"] == []    # the step that wrote the answer
    assert body["model"] == "fake" or body["model"]


def test_a_failed_query_is_marked(db):
    client = FakeClient([reply(calls=[("a", "run_query", BAD_QUERY)]), reply("Sorry.")])
    assert ask("question", "1.1.1.1", client, db)["queries"][0]["failed"] is True


def test_warnings_read_with_a_query_count(db):
    query = '{"sql": "SELECT flag_id FROM warnings_between(\'2016-01-01\', \'2016-12-31\')"}'
    client = FakeClient([reply(calls=[("a", "run_query", query)]), reply("ok")])
    assert ask("question", "1.1.1.1", client, db)["warnings"] != []


def test_unchecked_warnings_come_back_empty(db):
    assert ask("question", "1.1.1.1", FakeClient([reply("ok")]), db)["warnings"] == []


def test_broken_arguments_do_not_break_the_answer(db):
    client = FakeClient([reply(calls=[("a", "run_query", '{"sql": ')]), reply("ok")])
    body = ask("question", "1.1.1.1", client, db)
    assert body["answer"] == "ok"
    assert body["queries"][0]["sql"] == '{"sql": '    # what the model wrote, unparsed


def test_long_results_are_cut_in_the_steps(db):
    query = '{"sql": "SELECT repeat(\'x\', 25000) AS long"}'
    client = FakeClient([reply(calls=[("a", "run_query", query)]), reply("ok")])
    result = ask("question", "1.1.1.1", client, db)["steps"][0]["tool_calls"][0]["result"]
    assert "cut here" in result and len(result) < 25000


def test_an_early_stop_is_reported(db):
    expensive = reply(calls=[("a", "run_query", QUERY)])
    expensive["usage"]["cost"] = 0.06
    client = FakeClient([expensive, reply("What I have.")])
    assert ask("question", "1.1.1.1", client, db)["limit_reached"] == "cost"


def test_a_normal_answer_reports_no_limit(db):
    assert ask("question", "1.1.1.1", FakeClient([reply("ok")]), db)["limit_reached"] is None


# --- the limits, and the money ---

def test_an_empty_question_uses_no_turn_and_no_money(db):
    client = FakeClient([reply("no")])
    error = refused("  ", "1.1.1.1", client, db)
    assert error.status_code == 400 and error.detail == "Please type a question."
    assert client.sent == []
    assert today_spent() == 0


def test_too_long_a_question_is_refused_before_the_model(db):
    client = FakeClient([reply("no")])
    error = refused("x" * (agent.MAX_QUESTION_LENGTH + 1), "1.1.1.1", client, db)
    assert error.status_code == 400 and "too long" in error.detail
    assert client.sent == []
    assert today_spent() == 0


def test_the_real_cost_is_what_stays_counted(db):
    ask("question", "1.1.1.1", FakeClient([reply("ok")]), db)
    assert today_spent() == pytest.approx(0.001)


def test_the_person_limit_is_429(db):
    client = FakeClient([reply("ok")])
    for _ in range(3):
        ask("question", "1.1.1.1", client, db)
    calls = len(client.sent)
    error = refused("question", "1.1.1.1", client, db)
    assert error.status_code == 429 and error.detail == limits.TOO_MANY
    assert error.headers["Retry-After"] == str(limits.WINDOW_SECONDS)
    assert len(client.sent) == calls    # the model was not called


def test_the_daily_limit_is_503(db, monkeypatch):
    monkeypatch.setattr(limits, "DAILY_SPENDING_LIMIT", 0.05)
    client = FakeClient([reply("ok")])
    error = refused("question", "1.1.1.1", client, db)
    assert error.status_code == 503 and error.detail == limits.DAY_IS_OVER
    assert client.sent == []


def test_a_full_queue_is_refused_and_costs_nothing(db, monkeypatch):
    # Every place taken, and no wait: the question is refused at once.
    monkeypatch.setattr(settings, "QUEUE_WAIT_SECONDS", 0.01)
    for _ in range(settings.CONCURRENT_QUESTIONS):
        api.RUNNING.acquire()
    try:
        client = FakeClient([reply("ok")])
        error = refused("question", "1.1.1.1", client, db)
        assert error.status_code == 503 and error.detail == api.BUSY
        assert client.sent == []
        assert today_spent() == 0    # it never ran, so it was not charged for
    finally:
        for _ in range(settings.CONCURRENT_QUESTIONS):
            api.RUNNING.release()


def free_place():
    """Whether a question could start right now. Puts the place back."""
    if not api.RUNNING.acquire(blocking=False):
        return False
    api.RUNNING.release()
    return True


def test_a_place_is_given_back_after_each_question(db):
    ask("question", "1.1.1.1", FakeClient([reply("ok")]), db)
    assert free_place()


# --- when things go wrong ---

def test_a_service_failure_is_503_and_gives_the_money_back(db):
    error = refused("question", "1.1.1.1", BrokenClient([]), db)
    assert error.status_code == 503 and error.detail == agent.UNAVAILABLE
    assert today_spent() == 0


def test_a_crash_is_500_and_keeps_the_reservation(db, monkeypatch):
    # What the question spent is unknown, so its reservation stays counted.
    def crash(*args):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(agent, "ask", crash)
    error = refused("question", "1.1.1.1", FakeClient([reply("no")]), db)
    assert error.status_code == 500 and error.detail == api.UNEXPECTED
    assert "secret detail" not in error.detail
    assert today_spent() == pytest.approx(0.10)


def test_a_crash_gives_its_place_back(db, monkeypatch):
    def crash(*args):
        raise RuntimeError("boom")
    monkeypatch.setattr(agent, "ask", crash)
    refused("question", "1.1.1.1", FakeClient([reply("no")]), db)
    assert free_place()


def test_if_limits_cannot_be_checked_nothing_runs(db, monkeypatch):
    def crash(*args):
        raise OSError("disk full")
    monkeypatch.setattr(limits, "connect", crash)
    client = FakeClient([reply("no")])
    error = refused("question", "1.1.1.1", client, db)
    assert error.status_code == 500 and error.detail == api.UNEXPECTED
    assert client.sent == []


# --- who is asking ---

def request(host, forwarded=None):
    headers = {"x-forwarded-for": forwarded} if forwarded else {}
    return types.SimpleNamespace(client=types.SimpleNamespace(host=host), headers=headers)


def test_without_a_proxy_the_header_is_ignored(monkeypatch):
    # Anyone can write this header, so it must not decide who they are.
    monkeypatch.setattr(settings, "BEHIND_PROXY", False)
    assert api.client_ip(request("1.1.1.1", "9.9.9.9")) == "1.1.1.1"


def test_behind_a_proxy_the_last_address_counts(monkeypatch):
    # The last one is what our proxy added. Those before it came from the caller.
    monkeypatch.setattr(settings, "BEHIND_PROXY", True)
    assert api.client_ip(request("10.0.0.1", "9.9.9.9, 5.5.5.5")) == "5.5.5.5"


def test_an_unknown_caller_is_still_counted(monkeypatch):
    monkeypatch.setattr(settings, "BEHIND_PROXY", False)
    assert api.client_ip(types.SimpleNamespace(client=None, headers={})) == "unknown"


# --- over HTTP ---

@pytest.fixture
def http(db):
    """A caller talking to the real app, with the fake model behind it."""
    client = FakeClient([reply("The answer is 42.")])
    api.app.dependency_overrides[api.get_client] = lambda: client
    api.app.dependency_overrides[api.get_db] = lambda: db
    caller = TestClient(api.app)
    caller.model = client
    yield caller
    api.app.dependency_overrides.clear()


def test_health_says_what_it_can_answer_about(http):
    body = http.get("/health").json()
    assert body["status"] == "ok"
    assert body["first_day"] == "2015-01-01" and body["last_day"] == "2025-12-31"


def test_a_question_over_http_returns_the_fields(http):
    response = http.post("/ask", json={"question": "How many taps in 2019?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "The answer is 42."
    assert set(body) == set(api.Answer.model_fields)


def test_the_trace_is_only_sent_when_asked_for(http):
    without = http.post("/ask", json={"question": "a question"}).json()
    assert without["steps"] is None
    assert without["step_count"] == 1    # still said, so a caller knows there is one

    with_steps = http.post("/ask?steps=true", json={"question": "a question"}).json()
    assert len(with_steps["steps"]) == 1


def test_a_refusal_over_http_keeps_its_status_code(http):
    response = http.post("/ask", json={"question": "  "})
    assert response.status_code == 400
    assert response.json()["detail"] == "Please type a question."


def test_a_body_without_a_question_is_422(http):
    assert http.post("/ask", json={"q": "wrong field"}).status_code == 422
    assert http.post("/ask", content="not json").status_code == 422
    assert http.model.sent == []


def test_with_no_key_set_anyone_may_ask(http, monkeypatch):
    monkeypatch.setattr(settings, "API_KEYS", ())
    assert http.post("/ask", json={"question": "a question"}).status_code == 200


def test_with_a_key_set_the_key_is_required(http, monkeypatch):
    monkeypatch.setattr(settings, "API_KEYS", ("right",))

    missing = http.post("/ask", json={"question": "a question"})
    assert missing.status_code == 401 and missing.json()["detail"] == api.NO_KEY

    wrong = http.post("/ask", json={"question": "a question"}, headers={"X-API-Key": "guess"})
    assert wrong.status_code == 401 and wrong.json()["detail"] == api.BAD_KEY

    assert http.model.sent == []    # neither one reached the model

    right = http.post("/ask", json={"question": "a question"}, headers={"X-API-Key": "right"})
    assert right.status_code == 200


def test_without_a_model_the_api_says_so(db, monkeypatch):
    # No client was made at startup, e.g. the key was missing.
    monkeypatch.setattr(api, "CLIENT", None)
    api.app.dependency_overrides[api.get_db] = lambda: db
    try:
        response = TestClient(api.app).post("/ask", json={"question": "a question"})
        assert response.status_code == 503 and response.json()["detail"] == agent.UNAVAILABLE
    finally:
        api.app.dependency_overrides.clear()


def test_the_api_describes_itself(http):
    schema = http.get("/openapi.json").json()
    assert "/ask" in schema["paths"] and "/health" in schema["paths"]
    assert "Answer" in schema["components"]["schemas"]

# Automatic tests for the agent, agent/agent.py.
#
# No real model is called. A fake model plays its part with replies written in
# advance. So these tests are free, work offline, and give the same result
# every time: they check our agent, not a model's mood.
#
# Run from the project root:  .venv/bin/python -m pytest tests

import json
import os

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent import agent, tools


def reply(content="", calls=None, finish="stop", cost=0.001):
    """One reply from the fake model.

    calls: a list of (call id, tool name, arguments as JSON text). Arguments
    that are not valid JSON become a broken call, as with the real model.
    cost: None means the service did not say what the reply cost.
    """
    good, broken = [], []
    for call_id, name, arguments in calls or []:
        try:
            good.append({"id": call_id, "name": name, "args": json.loads(arguments)})
        except json.JSONDecodeError:
            broken.append({"id": call_id, "name": name, "args": arguments, "error": "bad JSON",
                           "type": "invalid_tool_call"})
    metadata = {"finish_reason": finish}
    if cost is not None:
        metadata["cost"] = cost
    return AIMessage(content=content, tool_calls=good, invalid_tool_calls=broken,
                     response_metadata=metadata,
                     usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})


class FakeModel(BaseChatModel):
    """Stands in for the real model. Answers each call with the next reply in
    the list (the last one again once the list runs out). A reply that is an
    exception is raised instead, like a service failing.

    It also keeps what it was sent, and the tool_choice of each call."""

    replies: list
    sent: list = []
    tool_choices: list = []
    choice: str | None = None

    def __init__(self, replies):
        super().__init__(replies=list(replies), sent=[], tool_choices=[])

    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, tool_choice=None, **kwargs):
        self.choice = tool_choice
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.sent.append(list(messages))
        self.tool_choices.append(self.choice)
        if len(self.replies) > 1:
            next_reply = self.replies.pop(0)
        else:
            next_reply = self.replies[0]
        if isinstance(next_reply, Exception):
            raise next_reply
        # A fresh copy each time: the agent writes on the replies it gets.
        return ChatResult(generations=[ChatGeneration(message=next_reply.model_copy(deep=True))])


def BrokenModel():
    """A service that cannot be reached."""
    return FakeModel([ConnectionError("network down")])


@pytest.fixture(scope="module")
def db():
    connection = tools.connect()
    yield connection
    connection.close()


@pytest.fixture(autouse=True)
def runs_in_temp_folder(tmp_path, monkeypatch):
    # Trace files go to a temporary folder, not the project's runs/.
    monkeypatch.setattr(agent, "RUNS", str(tmp_path))


def tool_messages(conversation):
    found = []
    for message in conversation:
        if isinstance(message, ToolMessage):
            found.append(message)
    return found


# --- the basic loop ---

def test_answer_without_tools(db):
    run = agent.ask("Hi", FakeModel([reply("Hello.")]), db)
    assert run["answer"] == "Hello."
    assert run["steps"] == 1
    assert run["cost"] == pytest.approx(0.001)


def test_instructions_come_first(db):
    model = FakeModel([reply("ok")])
    agent.ask("Hi", model, db)
    first = model.sent[0]
    assert isinstance(first[0], SystemMessage)
    assert "fact_rail_daily" in first[0].content    # the table list is included
    assert isinstance(first[1], HumanMessage) and first[1].content == "Hi"


def test_tool_result_goes_back_with_its_id(db):
    model = FakeModel([
        reply(calls=[("call_1", "run_query", '{"sql": "SELECT 41 + 1 AS n"}')]),
        reply("The answer is 42."),
    ])
    run = agent.ask("question", model, db)
    results = tool_messages(model.sent[1])
    assert len(results) == 1
    assert results[0].tool_call_id == "call_1"
    assert "42" in results[0].content
    assert run["answer"] == "The answer is 42."
    assert run["steps"] == 2


def test_several_tools_in_one_reply(db):
    model = FakeModel([
        reply(calls=[("a", "run_query", '{"sql": "SELECT 1 AS x"}'),
                     ("b", "warnings_for_period", '{"start": "2016-01-01", "end": "2016-01-31"}')]),
        reply("done"),
    ])
    agent.ask("question", model, db)
    results = tool_messages(model.sent[1])
    assert [r.tool_call_id for r in results] == ["a", "b"]
    assert "known problems" in results[1].content


# --- when the model makes a mistake ---

def test_invented_tool_gets_an_error_and_the_loop_goes_on(db):
    model = FakeModel([reply(calls=[("c", "apply_patch", '{"patch": "x"}')]), reply("Sorry, done.")])
    run = agent.ask("question", model, db)
    assert "not a valid tool" in tool_messages(model.sent[1])[0].content
    assert run["answer"] == "Sorry, done."


def test_a_missing_input_gets_an_error(db):
    model = FakeModel([reply(calls=[("c", "run_query", '{"query": "SELECT 1"}')]), reply("done")])
    agent.ask("question", model, db)
    error = tool_messages(model.sent[1])[0].content
    assert error.startswith("Error") and "sql" in error


def test_broken_json_gets_an_error_and_a_second_chance(db):
    model = FakeModel([reply(calls=[("c", "run_query", '{"sql": "SELECT 1"')]), reply("done")])
    run = agent.ask("question", model, db)
    assert "not valid JSON" in tool_messages(model.sent[1])[0].content
    assert run["answer"] == "done"
    assert run["step_details"][0]["tool_calls"][0]["arguments"] == '{"sql": "SELECT 1"'


# --- the step limit ---

TOOL_CALL = [("c", "run_query", '{"sql": "SELECT 1"}')]


def test_a_model_that_never_answers_is_stopped(db):
    run = agent.ask("question", FakeModel([reply(calls=TOOL_CALL)]), db)
    assert run["steps"] == agent.MAX_STEPS
    assert run["limit_reached"] == "steps"
    assert run["answer"] == f"Stopped: no answer after {agent.MAX_STEPS} steps."


def test_last_step_must_be_an_answer(db):
    # On the last step tools are switched off and the model is told to answer.
    model = FakeModel([reply(calls=TOOL_CALL)])
    agent.ask("question", model, db)
    assert "none" not in model.tool_choices[:-1]
    assert model.tool_choices[-1] == "none"
    assert model.sent[-1][-1].content.startswith("Step limit reached")


def test_a_model_that_answers_at_the_limit_is_not_stopped(db):
    replies = [reply(calls=TOOL_CALL)] * (agent.MAX_STEPS - 1)
    run = agent.ask("question", FakeModel(replies + [reply("Here is what I found.")]), db)
    assert run["answer"] == "Here is what I found."
    assert run["steps"] == agent.MAX_STEPS


# --- the cost limit ---

def test_cost_limit_forces_an_answer(db):
    model = FakeModel([reply(calls=TOOL_CALL, cost=0.03), reply(calls=TOOL_CALL, cost=0.03),
                       reply("What I have.", cost=0.01)])
    run = agent.ask("question", model, db)
    assert run["answer"] == "What I have."
    assert run["limit_reached"] == "cost"
    assert run["steps"] == 3
    assert model.tool_choices[-1] == "none" and "none" not in model.tool_choices[:-1]
    assert model.sent[-1][-1].content.startswith("Cost limit reached")


def test_under_the_cost_limit_nothing_changes(db):
    model = FakeModel([reply(calls=TOOL_CALL, cost=0.01), reply("Done.", cost=0.01)])
    run = agent.ask("question", model, db)
    assert run["limit_reached"] is None
    assert "none" not in model.tool_choices


def test_tools_are_not_run_once_told_to_answer(db):
    # A model that asks for tools anyway is stopped, and its call never runs.
    model = FakeModel([reply(calls=TOOL_CALL, cost=0.06),
                       reply(calls=[("x", "run_query", '{"sql": "SELECT 2"}')], cost=0.01)])
    run = agent.ask("question", model, db)
    assert run["answer"].startswith("Stopped: the cost limit")
    assert run["step_details"][-1]["tool_calls"] == []
    assert run["steps"] == 2


def test_unreported_cost_still_counts(db):
    # If the service stops reporting costs, the limit must still work.
    run = agent.ask("question", FakeModel([reply(calls=TOOL_CALL, cost=None)]), db)
    assert run["limit_reached"] == "cost"
    assert run["cost"] >= agent.MAX_COST


# --- when the service fails ---

def test_unreachable_service(db):
    run = agent.ask("question", BrokenModel(), db)
    assert run["answer"] == agent.UNAVAILABLE
    assert run["steps"] == 0 and run["cost"] == 0


def test_the_user_never_sees_the_technical_error(db):
    run = agent.ask("question", BrokenModel(), db)
    assert "network down" not in run["answer"]
    assert "network down" in run["error"]    # it stays in the saved run


def test_a_failure_half_way_keeps_the_steps_already_paid_for(db):
    model = FakeModel([reply(calls=TOOL_CALL), ConnectionError("network down")])
    run = agent.ask("question", model, db)
    assert run["answer"] == agent.UNAVAILABLE
    assert run["steps"] == 1 and run["cost"] == pytest.approx(0.001)


def test_an_empty_reply_says_so(db):
    run = agent.ask("question", FakeModel([reply("")]), db)
    assert run["answer"].startswith("Stopped: the model returned an empty reply")


def test_answer_cut_off_is_flagged(db):
    run = agent.ask("question", FakeModel([reply("Half an ans", finish="length")]), db)
    assert "[Cut off" in run["answer"]


# --- the question itself ---

@pytest.mark.parametrize("question", ["", "   \n ", None])
def test_empty_question_is_refused_for_free(db, question):
    model = FakeModel([reply("should not be called")])
    run = agent.ask(question, model, db)
    assert run["answer"] == "Please type a question."
    assert model.sent == []
    assert run["cost"] == 0


def test_long_question_is_refused_for_free(db):
    model = FakeModel([reply("should not be called")])
    run = agent.ask("x" * (agent.MAX_QUESTION_LENGTH + 1), model, db)
    assert "too long" in run["answer"]
    assert model.sent == []


def test_a_refused_question_needs_no_key_or_database(monkeypatch):
    # Refused before anything is connected.
    def must_not_run():
        raise AssertionError("connected")
    monkeypatch.setattr(agent.llm, "connect", must_not_run)
    monkeypatch.setattr(agent.tools, "connect", must_not_run)
    assert agent.ask("")["answer"] == "Please type a question."


def test_question_at_the_limit_is_accepted(db):
    run = agent.ask("x" * agent.MAX_QUESTION_LENGTH, FakeModel([reply("ok")]), db)
    assert run["answer"] == "ok"


# --- the trace ---

def test_every_run_is_saved(db):
    model = FakeModel([reply(calls=[("c", "run_query", '{"sql": "SELECT 1 AS x"}')]), reply("done")])
    run = agent.ask("What is x?", model, db)
    assert os.path.exists(run["file"])
    saved = json.load(open(run["file"], encoding="utf-8"))
    assert saved["question"] == "What is x?"
    assert saved["answer"] == "done"
    assert saved["step_details"][0]["tool_calls"][0]["name"] == "run_query"
    assert "x\n1" in saved["step_details"][0]["tool_calls"][0]["result"]
    assert len(saved["messages"]) == 5     # instructions, question, call, result, answer

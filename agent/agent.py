# The agent: a question goes in, an answer comes out.
#
# LangChain's create_agent runs the loop for us:
#   1. send the conversation and the tools to the model
#   2. if it asks for tools, run them and add the results to the conversation
#   3. repeat until it answers
# Two small "middleware" functions below add what LangChain doesn't do itself:
# our cost and step limits, and a second chance when the model sends broken JSON.
#
# Every run is saved to runs/ so any answer can be traced back to its queries.
#
# Run from the project root:
#   .venv/bin/python agent/agent.py "How many metro and train taps were there in 2019?"

import datetime
import json
import os
import sys
import time

sys.path.insert(0, ".")   # so "agent" can be imported when run as a script

from langchain.agents import create_agent
from langchain.agents.middleware import after_model, wrap_model_call
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, messages_to_dict

from agent import llm, prompt, settings, tools

MAX_STEPS = settings.MAX_STEPS                # stop after this many model calls
MAX_TOKENS = settings.MAX_TOKENS              # longest reply allowed per step
MAX_COST = settings.MAX_COST_PER_QUESTION     # in dollars
MAX_QUESTION_LENGTH = settings.MAX_QUESTION_LENGTH
UNKNOWN_STEP_COST = 0.01   # counted for a step when the service doesn't say what it cost
RUNS = settings.RUNS

UNAVAILABLE = "Stopped: the model could not be reached. Please try again in a moment."


def check_question(question):
    """Why a question is refused, or None if it's fine. Runs before any model call, so it's free."""
    if not isinstance(question, str) or not question.strip():
        return "Please type a question."
    if len(question) > MAX_QUESTION_LENGTH:
        return (f"This question is too long ({len(question)} characters). "
                f"Please keep it under {MAX_QUESTION_LENGTH}.")
    return None


def total_cost(replies):
    """What the model's replies so far have cost, in dollars."""
    total = 0.0
    for reply in replies:
        cost = llm.cost(reply)
        if cost is None:
            total += UNKNOWN_STEP_COST
        else:
            total += cost
    return total


@wrap_model_call
def limits(request, handler):
    """Runs around every model call. When a limit is reached, this is the last
    call: the model gets no more tools and must answer with what it has."""
    replies = []
    for message in request.messages:
        if isinstance(message, AIMessage):
            replies.append(message)

    limit = None
    if total_cost(replies) >= MAX_COST:
        limit = "cost"
    elif len(replies) + 1 >= MAX_STEPS:
        limit = "steps"

    if limit == "cost":
        note = "Cost limit reached: no more tools. "
    elif limit == "steps":
        note = "Step limit reached: no more tools. "
    if limit:
        note += "Answer now with what you have found, and say plainly what remains uncertain."
        request = request.override(messages=request.messages + [HumanMessage(note)], tool_choice="none")

    started = time.time()
    response = handler(request)   # this is where the model is actually called
    reply = response.result[0]
    reply.response_metadata["seconds"] = round(time.time() - started, 1)

    if limit:
        reply.response_metadata["limit_reached"] = limit
        # Told to answer but asked for tools anyway: drop them, so they don't run.
        reply.tool_calls = []
        reply.invalid_tool_calls = []
    return response


@after_model(can_jump_to=["model"])
def broken_json(state, runtime):
    """When the model's tool call is not valid JSON, LangChain would just stop.
    Instead, answer the call with an error and let the model try again."""
    reply = state["messages"][-1]
    if not reply.invalid_tool_calls:
        return None

    errors = []
    for call in reply.invalid_tool_calls:
        errors.append(ToolMessage(
            'Error: the inputs are not valid JSON. Send them again as a JSON object, like {"sql": "SELECT 1"}.',
            tool_call_id=call["id"] or ""))

    if reply.tool_calls:
        return {"messages": errors}                    # the valid calls in the same reply still run
    return {"messages": errors, "jump_to": "model"}    # nothing to run: straight back to the model


def ask(question, model=None, db=None):
    """Run the agent on one question and return everything that happened, as a dict."""
    problem = check_question(question)
    if problem:
        return {"question": question, "model": llm.MODEL, "answer": problem, "steps": 0,
                "seconds": 0.0, "cost": 0.0, "limit_reached": None, "error": None,
                "step_details": [], "messages": [], "file": None}

    model = model or llm.connect()
    db = db or tools.connect()
    instructions = prompt.system_prompt(db)
    agent = create_agent(model, tools.make_tools(db), system_prompt=instructions,
                         middleware=[limits, broken_json])

    started = time.time()
    messages = []
    error = None
    try:
        # stream_mode="values" gives us the whole conversation after every step,
        # so if the model fails half-way we still have the steps it took (and paid for).
        for state in agent.stream({"messages": [HumanMessage(question)]},
                                  {"recursion_limit": 100}, stream_mode="values"):
            messages = state["messages"]
    except Exception as e:
        error = str(e)[:300]   # kept in the saved run; the user only sees UNAVAILABLE

    # What each tool call returned, by the call's id.
    results = {}
    for message in messages:
        if isinstance(message, ToolMessage):
            results[message.tool_call_id] = message.content

    # One step per model reply, with the tools it asked for and what they returned.
    steps = []
    limit_reached = None
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        calls = []
        for call in message.tool_calls:
            calls.append({"name": call["name"],
                          "arguments": json.dumps(call["args"], ensure_ascii=False),
                          "result": results.get(call["id"], "")})
        for call in message.invalid_tool_calls:
            calls.append({"name": call["name"] or "", "arguments": call["args"] or "",
                          "result": results.get(call["id"], "")})
        usage = message.usage_metadata or {}
        steps.append({"step": len(steps) + 1,
                      "seconds": message.response_metadata.get("seconds", 0.0),
                      "tokens_in": usage.get("input_tokens"),
                      "tokens_out": usage.get("output_tokens"),
                      "cost": llm.cost(message),
                      "finish_reason": message.response_metadata.get("finish_reason"),
                      "tool_calls": calls})
        if message.response_metadata.get("limit_reached"):
            limit_reached = message.response_metadata["limit_reached"]

    if error:
        answer = UNAVAILABLE
    else:
        last = messages[-1]
        answer = last.text
        if last.response_metadata.get("finish_reason") == "length":
            answer += f"\n\n[Cut off: the reply reached the {MAX_TOKENS}-token limit.]"
        if not answer.strip():
            if limit_reached == "cost":
                answer = f"Stopped: the cost limit of ${MAX_COST:.2f} was reached before an answer."
            elif limit_reached == "steps":
                answer = f"Stopped: no answer after {MAX_STEPS} steps."
            else:
                answer = "Stopped: the model returned an empty reply. Please try again."

    run = {
        "question": question,
        "model": llm.MODEL,
        "answer": answer,
        "steps": len(steps),
        "seconds": round(time.time() - started, 1),
        "cost": total_cost([m for m in messages if isinstance(m, AIMessage)]),
        "limit_reached": limit_reached,
        "error": error,
        "step_details": steps,
        "messages": messages_to_dict([SystemMessage(instructions)] + messages),
    }
    run["file"] = save(run)
    return run


def save(run):
    """Write the run to the runs folder as JSON, and return the file name."""
    os.makedirs(RUNS, exist_ok=True)
    path = RUNS + "/" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f") + ".json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=2, default=str)
    return path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('Usage: agent/agent.py "question"')

    run = ask(sys.argv[1])
    print()
    print(run["answer"])
    print()
    print(f"{run['steps']} steps, {run['seconds']:.1f} s, ${run['cost']:.4f}  -  saved to {run['file']}")

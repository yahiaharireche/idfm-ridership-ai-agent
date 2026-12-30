# The agent loop: a question goes in, an answer comes out.
#   1. send the conversation and the tools to the model
#   2. if it asks for tools, run them and add the results to the conversation
#   3. repeat until it answers, or a limit is reached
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

from agent import llm, prompt, settings, tools

MAX_STEPS = settings.MAX_STEPS                # stop after this many steps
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


def total_cost(steps):
    """What the steps so far have cost, in dollars."""
    total = 0.0
    for step in steps:
        if step["cost"] is None:
            total += UNKNOWN_STEP_COST
        else:
            total += step["cost"]
    return total


def ask(question, client=None, db=None):
    """Run the agent on one question and return everything that happened, as a dict."""
    problem = check_question(question)
    if problem:
        return {"question": question, "model": llm.MODEL, "answer": problem, "steps": 0,
                "seconds": 0.0, "cost": 0.0, "limit_reached": None, "error": None,
                "step_details": [], "messages": [], "file": None}

    client = client or llm.connect()
    db = db or tools.connect()

    messages = [
        {"role": "system", "content": prompt.system_prompt(db)},
        {"role": "user", "content": question},
    ]
    steps = []
    answer = None
    limit_reached = None
    error = None
    started = time.time()

    for step in range(1, MAX_STEPS + 1):
        step_started = time.time()

        # When a limit is reached, this is the last step: no more tools, the
        # model must answer with what it has.
        if total_cost(steps) >= MAX_COST:
            limit_reached = "cost"
            messages.append({"role": "user", "content": "Cost limit reached: no more tools. Answer now "
                             "with what you have found, and say plainly what remains uncertain."})
        elif step == MAX_STEPS:
            limit_reached = "steps"
            messages.append({"role": "user", "content": "Step limit reached: no more tools. Answer now "
                             "with what you have found, and say plainly what remains uncertain."})
        last = limit_reached is not None

        # Ask the model.
        response = None
        try:
            response = client.chat.completions.create(
                model=llm.MODEL,
                messages=messages,
                tools=tools.TOOLS,
                tool_choice="none" if last else "auto",
                max_tokens=MAX_TOKENS,
                extra_body={"provider": {"sort": "throughput"}},   # OpenRouter: use the fastest provider
            )
            message = response.choices[0].message   # fails here if the reply came back empty
            tokens_in = response.usage.prompt_tokens
            tokens_out = response.usage.completion_tokens
        except Exception as e:
            answer = UNAVAILABLE
            error = str(e)[:300]   # kept in the saved run; the user only sees UNAVAILABLE
            if response is not None:
                # A reply did arrive, so it may have been charged for.
                steps.append({"step": step, "seconds": round(time.time() - step_started, 1),
                              "tokens_in": None, "tokens_out": None, "cost": None,
                              "finish_reason": None, "tool_calls": []})
            break

        # Send the reply back exactly as it came: thinking models need their reasoning back.
        messages.append(message.model_dump(exclude_none=True))

        record = {"step": step, "seconds": round(time.time() - step_started, 1),
                  "tokens_in": tokens_in, "tokens_out": tokens_out, "cost": llm.cost(response),
                  "finish_reason": response.choices[0].finish_reason, "tool_calls": []}
        steps.append(record)

        # No tool asked for: this is the answer.
        if not message.tool_calls:
            answer = message.content or ""
            if record["finish_reason"] == "length":
                answer += f"\n\n[Cut off: the reply reached the {MAX_TOKENS}-token limit.]"
            if not answer.strip():
                answer = "Stopped: the model returned an empty reply. Please try again."
            break

        # Told to answer but asked for tools anyway: don't run them.
        if last:
            break

        # Run each tool, and send the result back with the call's id.
        for call in message.tool_calls:
            print(f"  step {step}: {call.function.name} {call.function.arguments[:150]}")
            result = tools.run_tool(db, call.function.name, call.function.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            record["tool_calls"].append({"name": call.function.name,
                                         "arguments": call.function.arguments,
                                         "result": result})

    if answer is None:
        if limit_reached == "cost":
            answer = f"Stopped: the cost limit of ${MAX_COST:.2f} was reached before an answer."
        else:
            answer = f"Stopped: no answer after {MAX_STEPS} steps."

    run = {
        "question": question,
        "model": llm.MODEL,
        "answer": answer,
        "steps": len(steps),
        "seconds": round(time.time() - started, 1),
        "cost": total_cost(steps),
        "limit_reached": limit_reached,
        "error": error,
        "step_details": steps,
        "messages": messages,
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

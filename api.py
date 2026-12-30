# The HTTP API of the agent: send a question, get back the answer and the
# evidence behind it, as JSON.
#
# Run from the project root, then open http://127.0.0.1:7860/docs :
#   AGENT_DATABASE=data/model/ridership_serving.duckdb .venv/bin/python api.py
#
#   curl -s localhost:7860/ask -H 'content-type: application/json' \
#        -d '{"question": "How many metro and train taps were there in 2019?"}'
#
# The settings it reads are listed in agent/settings.py.
#
# Why fields and not a page: everything behind an answer - each query, each
# warning, each step and what it cost - comes back as data the caller can
# check, store or show its own way. A refusal comes back as a status code it
# can act on, not as a sentence it has to read.

import contextlib
import json
import secrets
import threading
import traceback

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from agent import agent, limits, llm, settings, tools

UNEXPECTED = "Something went wrong on our side. Please try again in a moment."
BUSY = "Too many questions are running at once. Please try again in a moment."
NO_KEY = "Send your API key in the X-API-Key header."
BAD_KEY = "That API key is not valid."

# The longest single tool result returned, in characters. run_query already
# limits how many rows it returns; this guards against one very long value.
MAX_RESULT = 20000

# The model's client, made once when the app starts. Questions share it, but
# each opens its own database connection, as they can run at the same time.
CLIENT = None

# How many questions may run at once. Not about memory: connections to the
# same file share one DuckDB instance, so MEMORY_LIMIT already covers them all
# together. It is about the cores - several scans over 20 million rows at once
# make each one slower, until they start hitting the 10-second query timeout
# and failing. The rest wait their turn.
RUNNING = threading.BoundedSemaphore(settings.CONCURRENT_QUESTIONS)


# --- what goes in and what comes out ---

class Question(BaseModel):
    question: str = Field(description="The ridership question, in English or French.")


class Query(BaseModel):
    sql: str = Field(description="The query, exactly as the model wrote it.")
    failed: bool = Field(description="True if it returned an error, so its result was not used.")


class ToolCall(BaseModel):
    name: str
    arguments: str
    result: str
    failed: bool


class Step(BaseModel):
    step: int
    seconds: float
    cost: float | None = Field(description="In dollars, or null if the service did not report it.")
    tool_calls: list[ToolCall]


class Answer(BaseModel):
    answer: str
    queries: list[Query] = Field(description="Every query run, in order.")
    warnings: list[str] = Field(
        description="The known problems in the data the agent looked up. Empty means it never "
                    "looked: a lookup always comes back with something.")
    steps: list[Step] | None = Field(
        default=None,
        description="Every step the agent took. Only sent when asked for with ?steps=true: "
                    "the queries are in 'queries' already.")
    step_count: int
    seconds: float
    cost: float
    model: str
    limit_reached: str | None = Field(
        description="'cost' or 'steps' if a limit stopped the agent early, so the answer "
                    "may be incomplete; otherwise null.")


# --- reading a finished run ---

def tool_calls(run):
    """Every tool call of a run, in order."""
    calls = []
    for record in run["step_details"]:
        calls = calls + record["tool_calls"]
    return calls


def query_text(call):
    """The SQL of a run_query call. The arguments are what the model wrote, so
    they may not be valid."""
    try:
        return json.loads(call["arguments"])["sql"]
    except (ValueError, KeyError, TypeError):
        return call["arguments"]


def failed(call):
    return call["result"].startswith("Error:")


def queries(run):
    """Every query the agent ran, and whether it failed."""
    found = []
    for call in tool_calls(run):
        if call["name"] == "run_query":
            found.append({"sql": str(query_text(call)), "failed": failed(call)})
    return found


def warnings(run):
    """What the agent found out about known problems in the data."""
    found = []
    for call in tool_calls(run):
        if call["name"] == "warnings_for_period":
            found.append(call["result"])
        elif call["name"] == "run_query" and "warnings_between" in str(query_text(call)):
            found.append(call["result"])
    return found


def cut(result):
    """One tool result, short enough to send."""
    if len(result) <= MAX_RESULT:
        return result
    return result[:MAX_RESULT] + "\n... (cut here, " + str(len(result)) + " characters in all)"


def trace(run):
    """What the agent did at each step."""
    found = []
    for record in run["step_details"]:
        calls = []
        for call in record["tool_calls"]:
            calls.append({"name": call["name"], "arguments": call["arguments"],
                          "result": cut(call["result"]), "failed": failed(call)})
        found.append({"step": record["step"], "seconds": record["seconds"],
                      "cost": record["cost"], "tool_calls": calls})
    return found


def payload(run, with_steps):
    """A finished run, as the fields the API returns.

    The run also holds the whole conversation with the model and where it was
    saved. Those stay on the server: they are ours to debug with, not the
    caller's to read.
    """
    return {
        "answer": run["answer"],
        "queries": queries(run),
        "warnings": warnings(run),
        "steps": trace(run) if with_steps else None,
        "step_count": run["steps"],
        "seconds": run["seconds"],
        "cost": run["cost"],
        "model": run["model"],
        "limit_reached": run["limit_reached"],
    }


# --- who is asking ---

def client_ip(request):
    """Who is asking, to count their questions.

    Behind a proxy (the program that receives callers first and passes them
    on), every request seems to come from the proxy, and the caller's address
    is the last one in the X-Forwarded-For header. Without a proxy that header
    is written by the caller, who could change it at each question, so it is
    only used when we know our own proxy added it.
    """
    if settings.BEHIND_PROXY:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[-1].strip()
    if request.client:
        return request.client.host
    return "unknown"


def check_key(x_api_key: str | None = Header(default=None)):
    """Refuses the question unless it carries a key we know.

    With no key set, anyone may ask. That is the default, so running this on
    your own computer needs no setup; set AGENT_API_KEYS before it is reachable
    from anywhere else.
    """
    if not settings.API_KEYS:
        return
    if not x_api_key:
        raise HTTPException(401, NO_KEY)
    for known in settings.API_KEYS:
        # compare_digest: a wrong key takes the same time to check however much
        # of it is right, so the reply cannot be used to guess it character by
        # character.
        if secrets.compare_digest(x_api_key, known):
            return
    raise HTTPException(401, BAD_KEY)


# --- what each question is given ---

def get_client():
    """The model's client, or a clear refusal if the app has none."""
    if CLIENT is None:
        raise HTTPException(503, agent.UNAVAILABLE, headers={"Retry-After": "10"})
    return CLIENT


def get_db():
    """A fresh read-only connection, closed when the question is done."""
    db = tools.connect()
    try:
        yield db
    finally:
        db.close()


# --- one question ---

def answer_question(question, ip, client, db, with_steps=False):
    """One question, from the limits to the fields to return.

    Every refusal leaves here as an HTTPException, so the caller gets a status
    code: 400 its question, 401 its key, 429 its own rate, 503 ours.
    """
    problem = agent.check_question(question)
    if problem:
        raise HTTPException(400, problem)

    # If the limits cannot be checked, nothing runs: no check, no spending.
    try:
        reservation, refusal = limits.reserve(ip)
    except Exception:
        traceback.print_exc()
        raise HTTPException(500, UNEXPECTED)
    if refusal == limits.TOO_MANY:
        raise HTTPException(429, refusal, headers={"Retry-After": str(limits.WINDOW_SECONDS)})
    if refusal:
        # The day's budget is the service's limit, not this caller's fault, so
        # it is 503 and not 429.
        raise HTTPException(503, refusal, headers={"Retry-After": "3600"})

    if not RUNNING.acquire(timeout=settings.QUEUE_WAIT_SECONDS):
        limits.settle(reservation, 0.0)    # it never ran, so it cost nothing
        raise HTTPException(503, BUSY, headers={"Retry-After": "10"})

    try:
        run = agent.ask(question, client, db)
    except Exception:
        # What this question spent is unknown, so its reservation is kept.
        traceback.print_exc()
        raise HTTPException(500, UNEXPECTED)
    finally:
        RUNNING.release()

    try:
        limits.settle(reservation, run["cost"])
    except Exception:
        traceback.print_exc()    # the reservation stays counted: the safe side

    # The model could not be reached. The agent says so in the answer; over
    # HTTP that is a status code, so a caller can retry without reading it.
    if run["answer"] == agent.UNAVAILABLE:
        raise HTTPException(503, agent.UNAVAILABLE, headers={"Retry-After": "10"})

    return payload(run, with_steps)


# --- the app ---

@contextlib.asynccontextmanager
async def lifespan(app):
    """Checked once when the app starts, not at the first question."""
    global CLIENT
    if limits.RESERVED_PER_QUESTION > limits.DAILY_SPENDING_LIMIT:
        raise SystemExit("The daily spending limit is below what one question reserves: "
                         "nothing could ever run.")
    # A missing key or database stops the app here, rather than answer 500 to
    # the first caller.
    CLIENT = llm.connect()
    tools.connect().close()
    yield
    CLIENT = None


app = FastAPI(
    title="Île-de-France Ridership API",
    summary="Public transport use in the Paris region, 2015-2025, from IDFM validation data.",
    description="Every answer comes with the queries and data warnings behind it, so it can "
                "be checked. Taps are counted, not people: one person can count several times.",
    version="1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """Whether the service is up, and what it can answer about."""
    return {
        "status": "ok",
        "model": llm.MODEL,
        "first_day": tools.FIRST_DAY.isoformat(),
        "last_day": tools.LAST_DAY.isoformat(),
    }


@app.post("/ask", response_model=Answer, dependencies=[Depends(check_key)])
def ask(question: Question, request: Request, steps: bool = False,
        client=Depends(get_client), db=Depends(get_db)):
    """Answer one ridership question, with the evidence behind the answer."""
    return answer_question(question.question, client_ip(request), client, db, steps)


if __name__ == "__main__":
    import uvicorn

    # One worker: the spending counters are shared through SQLite, but the
    # at-once limit above is counted inside one process.
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)

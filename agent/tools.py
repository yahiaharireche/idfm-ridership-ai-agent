# The three tools the AI can use on the ridership database:
#   describe_database    - which tables and columns exist
#   run_query            - run one SELECT and get the result
#   warnings_for_period  - known problems in the data between two dates
#
# The model never touches the database itself. It asks for a tool, we run it,
# and we send the result back as text. All the safety checks are in this file.

import datetime
import json
import threading

import duckdb

from agent import settings

DATABASE = settings.DATABASE
TIMEOUT_SECONDS = 10   # stop any query that runs longer than this
MAX_ROWS = 200         # never send more rows than this to the model
FIRST_DAY = datetime.date(2015, 1, 1)
LAST_DAY = datetime.date(2025, 12, 31)


def connect(database=None):
    """Open the database so it can only be read."""
    db = duckdb.connect(database or DATABASE, read_only=True, config={
        "enable_external_access": False,   # no other files, no internet
        "memory_limit": settings.MEMORY_LIMIT,
    })
    db.sql("SET enable_progress_bar = false")
    db.sql("SET lock_configuration = true")   # last: after this no setting can be changed
    return db


def describe_database(db, table=None):
    """List all the tables, or the columns of one table."""
    if table is None:
        tables = db.sql("SELECT table_name, estimated_size, comment FROM duckdb_tables() "
                        "ORDER BY table_name").fetchall()
        result = "Tables (ask for one by name to see its columns):\n"
        for name, size, comment in tables:
            result += f"- {name} ({size:,} rows): {comment}\n"
        result += ("Known problems for a period: warnings_between('YYYY-MM-DD', 'YYYY-MM-DD'), "
                   "or the warnings_for_period tool.")
        return result

    # The table name goes in as a parameter ($1), so it can never be run as SQL.
    columns = db.execute("SELECT column_name, data_type, comment FROM duckdb_columns() "
                         "WHERE table_name = $1 ORDER BY column_index", [table]).fetchall()
    if not columns:
        names = []
        for row in db.sql("SELECT table_name FROM duckdb_tables() ORDER BY table_name").fetchall():
            names.append(row[0])
        return f"Error: there is no table called '{table}'. The tables are: {', '.join(names)}."

    result = f"Columns of {table}:"
    for name, data_type, comment in columns:
        result += f"\n- {name} ({data_type}): {comment}"
    return result


def run_query(db, sql):
    """Run one SELECT query and return the result as text."""
    # DuckDB's own parser tells us how many statements there are and what kind.
    try:
        statements = db.extract_statements(sql)
    except duckdb.Error as error:
        return f"Error: the SQL could not be read. {str(error)[:500]}"
    if len(statements) != 1:
        return f"Error: send exactly one SQL statement, got {len(statements)}."
    if statements[0].type != duckdb.StatementType.SELECT:
        return "Error: only SELECT queries are allowed. The database can only be read."

    # Start a timer that stops the query if it takes too long.
    timer = threading.Timer(TIMEOUT_SECONDS, db.interrupt)
    timer.start()
    try:
        result = db.execute(sql)
        rows = result.fetchmany(MAX_ROWS + 1)
    except duckdb.InterruptException:
        return (f"Error: the query took more than {TIMEOUT_SECONDS} seconds and was stopped. "
                "Use SUM, COUNT or GROUP BY, or filter on fewer rows.")
    except duckdb.Error as error:
        return f"Error: {str(error)[:500]}"
    finally:
        timer.cancel()

    header = []
    for column in result.description:
        header.append(column[0])
    lines = [" | ".join(header)]

    for row in rows[:MAX_ROWS]:
        values = []
        for value in row:
            if value is None:
                values.append("NULL")
            else:
                values.append(str(value))
        lines.append(" | ".join(values))

    if len(rows) > MAX_ROWS:
        lines.append(f"(only the first {MAX_ROWS} rows are shown - use SUM, COUNT or GROUP BY "
                     "to see everything)")
    else:
        lines.append(f"({len(rows)} rows)")
    return "\n".join(lines)


def warnings_for_period(db, start, end):
    """List the known problems in the data between two dates written YYYY-MM-DD."""
    try:
        start_day = datetime.date.fromisoformat(start)
        end_day = datetime.date.fromisoformat(end)
    except (TypeError, ValueError):
        return f"Error: start and end must be real dates written YYYY-MM-DD, got '{start}' and '{end}'."
    if start_day > end_day:
        return f"Error: start ({start}) is after end ({end})."
    if end_day < FIRST_DAY or start_day > LAST_DAY:
        return (f"Error: there is no data between {start} and {end}. "
                f"The data covers {FIRST_DAY} to {LAST_DAY}.")

    # The dates go in as parameters ($1, $2), never pasted into the SQL.
    rows = db.execute("""
        SELECT flag_id, "table", affects, start_date, end_date, description,
               rows_affected, taps_affected
        FROM warnings_between($1, $2)
        ORDER BY "table", flag_id
    """, [start_day, end_day]).fetchall()

    if not rows:
        return f"No known problems between {start} and {end}."

    result = f"{len(rows)} known problems between {start} and {end}:"
    for flag_id, table, affects, first, last, description, n_rows, n_taps in rows:
        size = f"{n_rows:,} rows"
        if n_taps is not None:
            size += f", {n_taps:,} taps"
        result += f"\n- {flag_id} ({table}, {first} to {last}, makes {affects} unreliable; {size}): {description}"
    return result


# What the model is told about the tools. It can't read the code above, only this.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "describe_database",
            "description": "Lists what is in the ridership database. Without a table name: every "
                           "table, its size and what it holds. With a table name: every column of "
                           "that table, its type and its meaning. Use it before writing a query, "
                           "to get the exact table and column names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {"type": "string",
                              "description": "A table name, e.g. fact_rail_daily. Leave out to list all tables."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_query",
            "description": f"Runs one read-only SQL query on the ridership database (DuckDB SQL) and "
                           f"returns the result as text. Only one SELECT statement is allowed. At most "
                           f"{MAX_ROWS} rows come back, and a query running longer than "
                           f"{TIMEOUT_SECONDS} seconds is stopped: aggregate with SUM, COUNT and "
                           f"GROUP BY rather than reading raw rows. Errors come back as text starting "
                           f"with 'Error:'; read them and fix the query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "One SELECT statement."},
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "warnings_for_period",
            "description": f"Lists the known problems in the data that overlap a period: what each "
                           f"one makes unreliable (totals, per station, per line, per ticket category, "
                           f"hourly shares) and how many rows and taps it covers. Use it for the "
                           f"period of every question before giving an answer, and pass on the "
                           f"warnings that apply. The data covers {FIRST_DAY} to {LAST_DAY}.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "string", "description": "First day of the period, written YYYY-MM-DD."},
                    "end": {"type": "string", "description": "Last day of the period, written YYYY-MM-DD."},
                },
                "required": ["start", "end"],
            },
        },
    },
]


def run_tool(db, name, arguments):
    """Run the tool the model asked for. Nothing the model sends is trusted."""
    # The inputs arrive as JSON text, like '{"sql": "SELECT 1"}'.
    try:
        inputs = json.loads(arguments or "{}")
    except json.JSONDecodeError as error:
        return f"Error: the inputs are not valid JSON ({error})."
    if not isinstance(inputs, dict):
        return 'Error: the inputs must be a JSON object, like {"sql": "SELECT 1"}.'
    for key, value in inputs.items():
        if not isinstance(value, str):
            return f"Error: the input '{key}' must be text."

    if name == "describe_database":
        return describe_database(db, inputs.get("table"))

    if name == "run_query":
        if "sql" not in inputs:
            return "Error: run_query needs the input 'sql'."
        return run_query(db, inputs["sql"])

    if name == "warnings_for_period":
        if "start" not in inputs or "end" not in inputs:
            return "Error: warnings_for_period needs the inputs 'start' and 'end'."
        return warnings_for_period(db, inputs["start"], inputs["end"])

    return (f"Error: there is no tool called '{name}'. "
            "The tools are: describe_database, run_query, warnings_for_period.")

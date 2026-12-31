# The three tools the AI can use on the ridership database:
#   describe_database    - which tables and columns exist
#   run_query            - run one SELECT and get the result
#   warnings_for_period  - known problems in the data between two dates
#
# The model never touches the database itself. It asks for a tool, LangChain
# runs it, and the result goes back to the model as text. All the safety
# checks are in this file.

import datetime
import threading
from typing import Annotated

import duckdb
from langchain_core.tools import tool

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


# The tools as LangChain sees them. The model only reads each name, description
# and inputs, never the code. LangChain checks the inputs before running a
# tool, and sends any mistake back to the model as an error.

DESCRIBE_DATABASE = (
    "Lists what is in the ridership database. Without a table name: every table, its size "
    "and what it holds. With a table name: every column of that table, its type and its "
    "meaning. Use it before writing a query, to get the exact table and column names."
)

RUN_QUERY = (
    f"Runs one read-only SQL query on the ridership database (DuckDB SQL) and returns the "
    f"result as text. Only one SELECT statement is allowed. At most {MAX_ROWS} rows come "
    f"back, and a query running longer than {TIMEOUT_SECONDS} seconds is stopped: aggregate "
    f"with SUM, COUNT and GROUP BY rather than reading raw rows. Errors come back as text "
    f"starting with 'Error:'; read them and fix the query."
)

WARNINGS_FOR_PERIOD = (
    f"Lists the known problems in the data that overlap a period: what each one makes "
    f"unreliable (totals, per station, per line, per ticket category, hourly shares) and how "
    f"many rows and taps it covers. Use it for the period of every question before giving an "
    f"answer, and pass on the warnings that apply. The data covers {FIRST_DAY} to {LAST_DAY}."
)


def make_tools(db):
    """The three tools, all using the same database connection."""

    @tool("describe_database", description=DESCRIBE_DATABASE)
    def describe_database_tool(
        table: Annotated[str | None, "A table name, e.g. fact_rail_daily. Leave out to list all tables."] = None,
    ) -> str:
        return describe_database(db, table)

    @tool("run_query", description=RUN_QUERY)
    def run_query_tool(sql: Annotated[str, "One SELECT statement."]) -> str:
        return run_query(db, sql)

    @tool("warnings_for_period", description=WARNINGS_FOR_PERIOD)
    def warnings_for_period_tool(
        start: Annotated[str, "First day of the period, written YYYY-MM-DD."],
        end: Annotated[str, "Last day of the period, written YYYY-MM-DD."],
    ) -> str:
        return warnings_for_period(db, start, end)

    return [describe_database_tool, run_query_tool, warnings_for_period_tool]

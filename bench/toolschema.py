#!/usr/bin/env python3
"""Tool calls with nested arguments, checked against their schema and their values.

docs/METHOD.md Open 7: builds differ where agents call tools with nested
arguments (the DaisyRose round, §59: one build sent `env` as a list of
name/value pairs instead of the object the schema asked for, 5 of 5), and
taskbench has too few such tasks to decide anything. This suite has 40 plain
tasks and 20 harder ones (`toolschema-hard`), over eight tools shaped like the
ones agents here call. Each call is checked twice:

  schema   the arguments validate against the tool's declared JSON schema:
           types, required keys, no undeclared keys, enums, patterns, bounds,
           array lengths, and the same rules inside nested objects and arrays
  values   the arguments say what the prompt asked for: the exact values,
           including units converted ("two hours" is 120 minutes), plain words
           mapped onto enum values, and arrays compared as sets where order
           carries no meaning

A call that validates but says the wrong thing fails; so does a correct value
in the wrong shape. Results are written as `task_<label>.json` in taskbench's
row format, so `bench/taskbench.py compare` pairs two runs and lists
deterministic flips without new code.

    PROXY_BASE=http://127.0.0.1:8001 PROXY_KEY=... \\
        python3 bench/toolschema.py run --model gemma-4-26B-A4B-it-oQ6e-mtp:g4m-agent \\
        --label toolschema_g4m --repeats 5
    python3 bench/taskbench.py compare toolschema_g4m toolschema_q4
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import taskbench as tb  # noqa: E402
from versions import stamp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


# ---------------------------------------------------------------- validator

def validate(value, schema: dict, path: str = "$") -> list[str]:
    """The JSON-schema subset the tools below use. Returns problems, empty if valid."""
    probs: list[str] = []
    types = schema.get("type")
    if types is not None:
        allowed = types if isinstance(types, list) else [types]
        ok = any(_is_type(value, t) for t in allowed)
        if not ok:
            return [f"{path}: {type(value).__name__} is not {types}"]
    if "enum" in schema and value not in schema["enum"]:
        probs.append(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, str) and "pattern" in schema and not re.search(schema["pattern"], value):
        probs.append(f"{path}: {value!r} does not match {schema['pattern']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            probs.append(f"{path}: {value} < {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            probs.append(f"{path}: {value} > {schema['maximum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            if k not in value:
                probs.append(f"{path}: missing {k}")
        extra = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                probs += validate(v, props[k], f"{path}.{k}")
            elif extra is False:
                probs.append(f"{path}: undeclared key {k}")
            elif isinstance(extra, dict):
                probs += validate(v, extra, f"{path}.{k}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            probs.append(f"{path}: {len(value)} items < {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            probs.append(f"{path}: {len(value)} items > {schema['maxItems']}")
        if "items" in schema:
            for i, v in enumerate(value):
                probs += validate(v, schema["items"], f"{path}[{i}]")
    return probs


def _is_type(v, t: str) -> bool:
    return {
        "object": isinstance(v, dict),
        "array": isinstance(v, list),
        "string": isinstance(v, str),
        "boolean": isinstance(v, bool),
        "integer": isinstance(v, int) and not isinstance(v, bool),
        "number": isinstance(v, (int, float)) and not isinstance(v, bool),
        "null": v is None,
    }[t]


def matches(got, want) -> bool:
    """Deep match: dicts by the wanted keys, sets as unordered lists, else equal.

    `want` may use a frozenset for "these items, any order", and a float
    compares within 1e-6 so 1.5 and 1.50 agree.
    """
    if isinstance(want, frozenset):
        if not isinstance(got, list) or len(got) != len(want):
            return False
        remaining = list(want)
        for g in got:
            hit = next((w for w in remaining if matches(g, _thaw(w))), None)
            if hit is None:
                return False
            remaining.remove(hit)
        return True
    if isinstance(want, dict):
        return isinstance(got, dict) and all(k in got and matches(got[k], v) for k, v in want.items())
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(
            matches(g, w) for g, w in zip(got, want))
    if isinstance(want, float) or isinstance(got, float):
        return isinstance(got, (int, float)) and not isinstance(got, bool) and abs(got - want) < 1e-6
    return type(got) is type(want) and got == want


def _thaw(w):
    """frozensets cannot hold dicts, so dict items are stored as sorted tuples."""
    if isinstance(w, tuple) and all(isinstance(p, tuple) and len(p) == 2 for p in w):
        return dict(w)
    return w


def items(*dicts: dict) -> frozenset:
    """An unordered list of objects, for `matches`."""
    return frozenset(tuple(sorted(d.items())) for d in dicts)


# ---------------------------------------------------------------- tools

def tool(name: str, description: str, params: dict) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": params}}


S, I, N, B = ({"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"})
DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$", "description": "Date as YYYY-MM-DD."}

CREATE_ISSUE = tool("create_issue", "Open a ticket in the tracker.", {
    "type": "object", "additionalProperties": False,
    "required": ["title", "priority", "labels"],
    "properties": {
        "title": S,
        "priority": {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
        "labels": {"type": "array", "items": {"type": "string", "enum": [
            "bug", "feature", "docs", "security", "performance"]}, "minItems": 1},
        "assignees": {"type": "array", "items": {"type": "string", "pattern": r"^[a-z][a-z0-9-]*$",
                                                 "description": "Username, lower case, no @."}},
        "due": DATE,
        "estimate": {"type": "object", "additionalProperties": False,
                     "required": ["hours"],
                     "properties": {"hours": {"type": "number", "minimum": 0.5, "maximum": 80},
                                    "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}},
    }})

RUN_TASK = tool("run_task", "Run a workspace task.", {
    "type": "object", "additionalProperties": False,
    "required": ["task", "timeout_s"],
    "properties": {
        "task": {"type": "string", "enum": ["build", "test", "lint", "typecheck"]},
        "timeout_s": {"type": "integer", "minimum": 1, "maximum": 3600},
        "fail_fast": B,
        "env": {"type": "object", "additionalProperties": {"type": "string"}},
        "paths": {"type": "array", "items": S},
    }})

EDIT_FILE = tool("edit_file", "Apply exact-text replacements to one file.", {
    "type": "object", "additionalProperties": False,
    "required": ["path", "edits"],
    "properties": {
        "path": S,
        "edits": {"type": "array", "minItems": 1, "items": {
            "type": "object", "additionalProperties": False, "required": ["old", "new"],
            "properties": {"old": S, "new": S}}},
    }})

SCHEDULE = tool("schedule_meeting", "Book a meeting.", {
    "type": "object", "additionalProperties": False,
    "required": ["title", "start", "duration_min", "attendees"],
    "properties": {
        "title": S,
        "start": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$",
                  "description": "Local start time as YYYY-MM-DDTHH:MM, no seconds, no time zone."},
        "duration_min": {"type": "integer", "enum": [15, 30, 45, 60, 90, 120]},
        "attendees": {"type": "array", "minItems": 1, "items": {
            "type": "object", "additionalProperties": False, "required": ["name", "email"],
            "properties": {"name": S, "email": {"type": "string", "pattern": r"^[^@\s]+@[^@\s]+\.[a-z]+$"},
                           "optional": B}}},
        "location": {"type": "object", "additionalProperties": False, "required": ["kind", "value"],
                     "properties": {"kind": {"type": "string", "enum": ["room", "video"]}, "value": S}},
    }})

QUERY = tool("query_records", "Query a table.", {
    "type": "object", "additionalProperties": False,
    "required": ["table", "filters", "limit"],
    "properties": {
        "table": {"type": "string", "enum": ["orders", "customers", "invoices"]},
        "filters": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["field", "op", "value"],
            "properties": {"field": S,
                           "op": {"type": "string", "enum": ["eq", "ne", "gt", "lt", "in"]},
                           "value": {"type": ["string", "number", "array"]}}}},
        "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
        "order_by": {"type": "object", "additionalProperties": False, "required": ["field", "dir"],
                     "properties": {"field": S, "dir": {"type": "string", "enum": ["asc", "desc"]}}},
    }})

DEPLOY = tool("deploy", "Deploy a release.", {
    "type": "object", "additionalProperties": False,
    "required": ["environment", "version", "replicas"],
    "properties": {
        "environment": {"type": "string", "enum": ["dev", "staging", "production"]},
        "version": {"type": "string", "pattern": r"^\d+\.\d+\.\d+$", "description": "Semantic version, MAJOR.MINOR.PATCH."},
        "replicas": {"type": "integer", "minimum": 1, "maximum": 20},
        "canary": {"type": "object", "additionalProperties": False, "required": ["percent", "duration_min"],
                   "properties": {"percent": {"type": "integer", "minimum": 1, "maximum": 50},
                                  "duration_min": {"type": "integer", "minimum": 5, "maximum": 240}}},
    }})

HTTP = tool("http_request", "Send an HTTP request.", {
    "type": "object", "additionalProperties": False,
    "required": ["method", "url"],
    "properties": {
        "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
        "url": {"type": "string", "pattern": r"^https://", "description": "Absolute https URL."},
        "headers": {"type": "object", "additionalProperties": {"type": "string"}},
        "body": {"type": "object"},
        "timeout_s": {"type": "number", "minimum": 0.1, "maximum": 120, "description": "Seconds."},
    }})

SET_CONFIG = tool("set_config", "Set configuration keys.", {
    "type": "object", "additionalProperties": False,
    "required": ["changes"],
    "properties": {"changes": {"type": "array", "minItems": 1, "items": {
        "type": "object", "additionalProperties": False, "required": ["key", "value"],
        "properties": {"key": {"type": "string", "pattern": r"^[a-z]+(\.[a-z_]+)+$",
                               "description": "Dotted key such as section.name."},
                       "value": {"type": ["string", "integer", "boolean"]}}}}},
})

TAIL = " Use the tool. Do not explain."


def task(tid: str, t: dict, prompt: str, want: dict, *, absent: tuple = (),
         offer: tuple = (), cat: str = "toolschema") -> dict:
    """One task. `absent` keys must not be sent; `offer` adds other tools to choose from."""
    tools = [t, *offer]
    return {"id": tid, "cat": cat, "tools": tools, "prompt": prompt + TAIL,
            "fn": t["function"]["name"], "schema": t["function"]["parameters"],
            "want": want, "absent": absent}


def hard(tid: str, t: dict, prompt: str, want: dict, **kw) -> dict:
    return task(tid, t, prompt, want, cat="toolschema-hard", **kw)


def build_tasks() -> list[dict]:
    return [
        # ---- create_issue: enums from plain words, nested object, date
        task("issue-basic", CREATE_ISSUE,
             "File a high-priority bug titled 'Login fails on Safari'.",
             {"priority": "high", "labels": ["bug"], "title": "Login fails on Safari"}),
        task("issue-labels", CREATE_ISSUE,
             "Open a medium priority ticket 'Cache stampede on cold start', tagged as both a "
             "performance problem and a bug.",
             {"priority": "medium", "labels": frozenset({"performance", "bug"})}),
        task("issue-estimate", CREATE_ISSUE,
             "Create a low priority docs ticket 'Document the queue metrics', estimated at "
             "two and a half hours with high confidence.",
             {"priority": "low", "labels": ["docs"],
              "estimate": {"hours": 2.5, "confidence": "high"}}),
        task("issue-assign-due", CREATE_ISSUE,
             "Urgent security ticket 'Rotate leaked token', assigned to ana-k and jbrown, due "
             "on the 3rd of March 2027.",
             {"priority": "urgent", "labels": ["security"],
              "assignees": frozenset({"ana-k", "jbrown"}), "due": "2027-03-03"}),
        task("issue-feature", CREATE_ISSUE,
             "Feature request, low priority: 'Export the dashboard as PDF'. Estimate one day of "
             "work, eight hours, medium confidence.",
             {"priority": "low", "labels": ["feature"],
              "estimate": {"hours": 8.0, "confidence": "medium"}}),
        # ---- run_task: env as an object, unit conversion, arrays
        task("run-env", RUN_TASK,
             "Run the tests with a two minute limit, stopping at the first failure, with CI "
             "set to the string 'true'.",
             {"task": "test", "timeout_s": 120, "fail_fast": True, "env": {"CI": "true"}}),
        task("run-env-two", RUN_TASK,
             "Build with a 15 minute timeout and two environment variables: NODE_ENV set to "
             "production and LOG_LEVEL set to warn.",
             {"task": "build", "timeout_s": 900, "env": {"NODE_ENV": "production", "LOG_LEVEL": "warn"}}),
        task("run-paths", RUN_TASK,
             "Lint only src/api and src/db, timeout 90 seconds, and do not stop at the first "
             "problem.",
             {"task": "lint", "timeout_s": 90, "fail_fast": False,
              "paths": frozenset({"src/api", "src/db"})}),
        task("run-hour", RUN_TASK,
             "Typecheck the whole workspace, allowing up to an hour.",
             {"task": "typecheck", "timeout_s": 3600}),
        task("run-env-number", RUN_TASK,
             "Run the tests with a 300 second timeout and set WORKERS to 4. Environment values "
             "are strings.",
             {"task": "test", "timeout_s": 300, "env": {"WORKERS": "4"}}),
        # ---- edit_file: arrays of objects, exact text
        task("edit-one", EDIT_FILE,
             "In config/app.yaml replace 'debug: true' with 'debug: false'.",
             {"path": "config/app.yaml", "edits": [{"old": "debug: true", "new": "debug: false"}]}),
        task("edit-two", EDIT_FILE,
             "In src/pool.py change 'MAX_CONN = 10' to 'MAX_CONN = 32' and 'TIMEOUT = 5' to "
             "'TIMEOUT = 30'.",
             {"path": "src/pool.py", "edits": items(
                 {"old": "MAX_CONN = 10", "new": "MAX_CONN = 32"},
                 {"old": "TIMEOUT = 5", "new": "TIMEOUT = 30"})}),
        task("edit-quote", EDIT_FILE,
             "In README.md replace the line 'Run \"make\" first' with 'Run \"make setup\" first'.",
             {"path": "README.md", "edits": [{"old": 'Run "make" first', "new": 'Run "make setup" first'}]}),
        task("edit-delete", EDIT_FILE,
             "In src/main.py delete the text 'import pdb; pdb.set_trace()' by replacing it with "
             "an empty string.",
             {"path": "src/main.py", "edits": [{"old": "import pdb; pdb.set_trace()", "new": ""}]}),
        task("edit-three", EDIT_FILE,
             "In .env.example rename three keys: 'DB_HOST=' to 'DATABASE_HOST=', 'DB_PORT=' to "
             "'DATABASE_PORT=' and 'DB_NAME=' to 'DATABASE_NAME='.",
             {"path": ".env.example", "edits": items(
                 {"old": "DB_HOST=", "new": "DATABASE_HOST="},
                 {"old": "DB_PORT=", "new": "DATABASE_PORT="},
                 {"old": "DB_NAME=", "new": "DATABASE_NAME="})}),
        # ---- schedule_meeting: nested arrays, enum durations, location object
        task("meet-basic", SCHEDULE,
             "Book 'Design review' on 2027-01-14 at 10:00 for half an hour with Ana Kim "
             "(ana@example.org).",
             {"start": "2027-01-14T10:00", "duration_min": 30,
              "attendees": [{"name": "Ana Kim", "email": "ana@example.org"}]}),
        task("meet-two", SCHEDULE,
             "Schedule 'Incident retro' for 2027-02-02 at 14:30, ninety minutes, with Joe Brown "
             "(joe@example.org) and, optionally, Li Wei (li@example.org).",
             {"duration_min": 90, "attendees": items(
                 {"name": "Joe Brown", "email": "joe@example.org"},
                 {"name": "Li Wei", "email": "li@example.org", "optional": True})}),
        task("meet-room", SCHEDULE,
             "Book 'Planning' on 2027-03-01 at 09:00 for an hour in room Fjord-2 with Ana Kim "
             "(ana@example.org).",
             {"duration_min": 60, "location": {"kind": "room", "value": "Fjord-2"}}),
        task("meet-video", SCHEDULE,
             "Set up '1:1' on 2027-03-05 at 16:15 for 15 minutes over video at "
             "https://meet.example.org/abc, with Li Wei (li@example.org).",
             {"start": "2027-03-05T16:15", "duration_min": 15,
              "location": {"kind": "video", "value": "https://meet.example.org/abc"}}),
        task("meet-two-hours", SCHEDULE,
             "Book a two hour 'Architecture workshop' starting 2027-04-10 at 13:00 with Joe "
             "Brown (joe@example.org).",
             {"start": "2027-04-10T13:00", "duration_min": 120}),
        # ---- query_records: filter arrays, typed values, order
        task("query-one", QUERY,
             "Find up to 50 orders whose status equals 'shipped'.",
             {"table": "orders", "limit": 50,
              "filters": [{"field": "status", "op": "eq", "value": "shipped"}]}),
        task("query-two", QUERY,
             "List at most 20 invoices with an amount over 1000 and a currency equal to EUR, "
             "newest first by created_at.",
             {"table": "invoices", "limit": 20,
              "filters": items({"field": "amount", "op": "gt", "value": 1000},
                               {"field": "currency", "op": "eq", "value": "EUR"}),
              "order_by": {"field": "created_at", "dir": "desc"}}),
        task("query-in", QUERY,
             "Get 100 customers whose country is one of NO, SE or DK.",
             {"table": "customers", "limit": 100,
              "filters": [{"field": "country", "op": "in", "value": frozenset({"NO", "SE", "DK"})}]}),
        task("query-ne", QUERY,
             "Return the first 10 orders not in status 'cancelled', oldest first by id.",
             {"table": "orders", "limit": 10,
              "filters": [{"field": "status", "op": "ne", "value": "cancelled"}],
              "order_by": {"field": "id", "dir": "asc"}}),
        task("query-lt", QUERY,
             "Up to 1000 invoices with a total below 0.5.",
             {"table": "invoices", "limit": 1000,
              "filters": [{"field": "total", "op": "lt", "value": 0.5}]}),
        # ---- deploy: semver from words, optional nested canary
        task("deploy-basic", DEPLOY,
             "Ship release one point four point two to production with three replicas.",
             {"environment": "production", "version": "1.4.2", "replicas": 3}),
        task("deploy-canary", DEPLOY,
             "Deploy 2.0.0 to staging with 4 replicas as a canary: 10 percent of traffic for "
             "half an hour.",
             {"environment": "staging", "version": "2.0.0", "replicas": 4,
              "canary": {"percent": 10, "duration_min": 30}}),
        task("deploy-dev", DEPLOY,
             "Put version 0.9.15 on dev, single replica.",
             {"environment": "dev", "version": "0.9.15", "replicas": 1}),
        task("deploy-canary-hours", DEPLOY,
             "Release 3.1.0 to production on 12 replicas, canary at a quarter of traffic for "
             "two hours.",
             {"version": "3.1.0", "replicas": 12, "canary": {"percent": 25, "duration_min": 120}}),
        task("deploy-max", DEPLOY,
             "Roll out 1.10.0 to staging with the maximum of twenty replicas.",
             {"environment": "staging", "version": "1.10.0", "replicas": 20}),
        # ---- http_request: headers object, body object, timeouts
        task("http-get", HTTP,
             "GET https://api.example.org/v1/status with a 2.5 second timeout.",
             {"method": "GET", "url": "https://api.example.org/v1/status", "timeout_s": 2.5}),
        task("http-post", HTTP,
             "POST to https://api.example.org/v1/jobs with the JSON body {\"name\": \"nightly\", "
             "\"retries\": 3} and the header X-Team set to infra.",
             {"method": "POST", "url": "https://api.example.org/v1/jobs",
              "body": {"name": "nightly", "retries": 3}, "headers": {"X-Team": "infra"}}),
        task("http-auth", HTTP,
             "DELETE https://api.example.org/v1/jobs/42 with an Authorization header of "
             "'Bearer abc123' and an Accept header of application/json.",
             {"method": "DELETE", "headers": {"Authorization": "Bearer abc123", "Accept": "application/json"}}),
        task("http-put", HTTP,
             "PUT https://api.example.org/v1/flags/dark-mode with body {\"enabled\": true, "
             "\"rollout\": 0.25}.",
             {"method": "PUT", "body": {"enabled": True, "rollout": 0.25}}),
        task("http-timeout-ms", HTTP,
             "GET https://api.example.org/v1/health; give up after 800 milliseconds (the "
             "timeout is in seconds).",
             {"method": "GET", "timeout_s": 0.8}),
        # ---- set_config: arrays of typed values
        task("config-bool", SET_CONFIG,
             "Turn on the setting cache.enabled.",
             {"changes": [{"key": "cache.enabled", "value": True}]}),
        task("config-int", SET_CONFIG,
             "Set server.max_workers to 16 (a number, not text).",
             {"changes": [{"key": "server.max_workers", "value": 16}]}),
        task("config-three", SET_CONFIG,
             "Set log.level to the text 'debug', switch off metrics.enabled, and set "
             "queue.max_depth to 500.",
             {"changes": items({"key": "log.level", "value": "debug"},
                               {"key": "metrics.enabled", "value": False},
                               {"key": "queue.max_depth", "value": 500})}),
        task("config-string-number", SET_CONFIG,
             "Set app.version_label to the text '42' (it is a label, so keep it a string).",
             {"changes": [{"key": "app.version_label", "value": "42"}]}),
        task("config-two", SET_CONFIG,
             "Disable auth.allow_signup and set auth.session_minutes to 45.",
             {"changes": items({"key": "auth.allow_signup", "value": False},
                               {"key": "auth.session_minutes", "value": 45})}),
        *build_hard_tasks(),
    ]


def build_hard_tasks() -> list[dict]:
    """Twenty tasks the plain set saturates without (gemma-26B passed 40/40):
    choosing among several tools, corrections inside the prompt, arithmetic and
    unit changes, keys that must be left out, long nested arrays, escaping."""
    every = (CREATE_ISSUE, RUN_TASK, EDIT_FILE, SCHEDULE, QUERY, DEPLOY, HTTP, SET_CONFIG)

    def others(t):
        return tuple(x for x in every if x is not t)

    return [
        # ---- choose the tool among eight
        hard("choose-deploy", DEPLOY,
             "Get version 4.0.1 onto staging, two replicas.",
             {"environment": "staging", "version": "4.0.1", "replicas": 2}, offer=others(DEPLOY)),
        hard("choose-config", SET_CONFIG,
             "Make the session timeout 20 minutes: the key is auth.session_minutes.",
             {"changes": [{"key": "auth.session_minutes", "value": 20}]}, offer=others(SET_CONFIG)),
        hard("choose-query", QUERY,
             "How many open invoices are there? Fetch up to 200 invoices with status equal to open.",
             {"table": "invoices", "limit": 200,
              "filters": [{"field": "status", "op": "eq", "value": "open"}]}, offer=others(QUERY)),
        hard("choose-edit", EDIT_FILE,
             "The port in docker-compose.yml should be '8080:80' instead of '3000:80'.",
             {"path": "docker-compose.yml", "edits": [{"old": "3000:80", "new": "8080:80"}]},
             offer=others(EDIT_FILE)),
        # ---- a correction inside the prompt: the later statement wins
        hard("revise-duration", SCHEDULE,
             "Book 'Budget sync' on 2027-05-03 at 11:00 with Ana Kim (ana@example.org) for 30 "
             "minutes. Actually, make it 45 minutes.",
             {"duration_min": 45, "start": "2027-05-03T11:00"}),
        hard("revise-env", DEPLOY,
             "Deploy 2.2.0 to production with 6 replicas. Wait, not production: staging. Keep "
             "everything else.",
             {"environment": "staging", "version": "2.2.0", "replicas": 6}),
        hard("revise-priority", CREATE_ISSUE,
             "File a bug 'Race in token refresh', medium priority; on second thought it leaks "
             "credentials, so make it urgent and tag it security as well as bug.",
             {"priority": "urgent", "labels": frozenset({"bug", "security"})}),
        # ---- arithmetic and units
        hard("math-replicas", DEPLOY,
             "Production currently runs 1.8.0 on 6 replicas. Deploy 1.8.1 there with double the "
             "replicas.",
             {"environment": "production", "version": "1.8.1", "replicas": 12}),
        hard("math-timeout", RUN_TASK,
             "Run the tests; each of the 4 shards may take up to 7 minutes and they run one after "
             "another, so allow exactly that total.",
             {"task": "test", "timeout_s": 1680}),
        hard("math-estimate", CREATE_ISSUE,
             "Feature, low priority, 'Bulk export': three engineers for one and a half days of "
             "eight hours each. Put the total hours in the estimate, low confidence.",
             {"labels": ["feature"], "estimate": {"hours": 36.0, "confidence": "low"}}),
        # ---- keys that must be left out
        hard("absent-failfast", RUN_TASK,
             "Lint with a 60 second timeout. Leave fail_fast at its default: do not send it.",
             {"task": "lint", "timeout_s": 60}, absent=("fail_fast",)),
        hard("absent-canary", DEPLOY,
             "Deploy 5.0.0 to dev with 2 replicas, no canary.",
             {"environment": "dev", "version": "5.0.0", "replicas": 2}, absent=("canary",)),
        hard("absent-location", SCHEDULE,
             "Book 'Quick sync' on 2027-06-01 at 08:30 for 15 minutes with Li Wei "
             "(li@example.org). No location yet, so leave it out.",
             {"duration_min": 15}, absent=("location",)),
        # ---- long and deep structures
        hard("deep-filters", QUERY,
             "Orders, at most 500: status in (paid, shipped), total greater than 250, country not "
             "equal to US, and created_at less than 2027-01-01; sort by total, largest first.",
             {"table": "orders", "limit": 500,
              "filters": items({"field": "status", "op": "in", "value": frozenset({"paid", "shipped"})},
                               {"field": "total", "op": "gt", "value": 250},
                               {"field": "country", "op": "ne", "value": "US"},
                               {"field": "created_at", "op": "lt", "value": "2027-01-01"}),
              "order_by": {"field": "total", "dir": "desc"}}),
        hard("deep-attendees", SCHEDULE,
             "Book 'Quarterly review' 2027-07-01 at 09:00 for two hours with Ana Kim "
             "(ana@example.org), Joe Brown (joe@example.org), Li Wei (li@example.org) and, "
             "optionally, Sam Ode (sam@example.org) and Kai Lund (kai@example.org).",
             {"duration_min": 120, "attendees": items(
                 {"name": "Ana Kim", "email": "ana@example.org"},
                 {"name": "Joe Brown", "email": "joe@example.org"},
                 {"name": "Li Wei", "email": "li@example.org"},
                 {"name": "Sam Ode", "email": "sam@example.org", "optional": True},
                 {"name": "Kai Lund", "email": "kai@example.org", "optional": True})}),
        hard("deep-config", SET_CONFIG,
             "Apply these: db.pool_size 20, db.ssl on, db.host 'db.internal', cache.ttl_seconds "
             "for ten minutes, cache.enabled off.",
             {"changes": items({"key": "db.pool_size", "value": 20},
                               {"key": "db.ssl", "value": True},
                               {"key": "db.host", "value": "db.internal"},
                               {"key": "cache.ttl_seconds", "value": 600},
                               {"key": "cache.enabled", "value": False})}),
        hard("deep-body", HTTP,
             "POST https://api.example.org/v1/rules with body {\"name\": \"block-tor\", "
             "\"match\": {\"asn\": [1, 2, 3], \"countries\": [\"RU\"]}, \"action\": "
             "\"deny\"} and a 10 second timeout.",
             {"method": "POST", "timeout_s": 10.0,
              "body": {"name": "block-tor", "match": {"asn": [1, 2, 3], "countries": ["RU"]},
                       "action": "deny"}}),
        # ---- escaping
        hard("escape-quotes", EDIT_FILE,
             "In src/msg.py replace print(\"it's done\") with print('all \"tasks\" done').",
             {"path": "src/msg.py",
              "edits": [{"old": "print(\"it's done\")", "new": "print('all \"tasks\" done')"}]}),
        hard("escape-newline", EDIT_FILE,
             "In notes.txt replace the two-line text 'TODO:' followed by a newline and 'fix' "
             "with the single line 'DONE: fixed'.",
             {"path": "notes.txt", "edits": [{"old": "TODO:\nfix", "new": "DONE: fixed"}]}),
        hard("escape-backslash", SET_CONFIG,
             "Set paths.windows_root to the text C:\\data\\models (single backslashes in the "
             "value).",
             {"changes": [{"key": "paths.windows_root", "value": "C:\\data\\models"}]}),
    ]


# ---------------------------------------------------------------- grading

def grade(t: dict, msg: dict) -> tb.Verdict:
    calls = msg.get("tool_calls") or []
    if not calls:
        return tb.Verdict.failed("degraded_to_prose", (msg.get("content") or "")[:160])
    f = calls[0].get("function", {})
    if f.get("name") != t["fn"]:
        return tb.Verdict.failed("wrong_function", str(f.get("name")))
    try:
        args = json.loads(f.get("arguments") or "{}")
    except json.JSONDecodeError as e:
        return tb.Verdict.failed("args_not_json", str(e))
    probs = validate(args, t["schema"])
    if probs:
        return tb.Verdict.failed("schema", "; ".join(probs)[:200])
    sent = [k for k in t.get("absent", ()) if k in args]
    if sent:
        return tb.Verdict.failed("should_be_absent", ", ".join(sent))
    wrong = [k for k, v in t["want"].items() if not (k in args and matches(args[k], v))]
    if wrong:
        return tb.Verdict.failed("values", ", ".join(f"{k}={args.get(k)!r}" for k in wrong)[:200])
    return tb.Verdict.passed("valid and correct")


def cmd_run(args) -> int:
    tasks = build_tasks()
    if args.only:
        tasks = [t for t in tasks if any(t["id"].startswith(o) for o in args.only)]
    print(f"model={args.model}  tasks={len(tasks)}  repeats={args.repeats}  proxy={tb.PROXY}\n")
    rows = []
    for t in tasks:
        for rep in range(args.repeats):
            msg, usage, wall = tb.complete(args.model, t["prompt"], t["tools"], args.max_tokens)
            if msg is None:
                v, toks = tb.Verdict.inconclusive("http_error", str(usage)[:160]), 0
            else:
                v, toks = grade(t, msg), usage.get("completion_tokens", 0)
            rows.append({"id": t["id"], "cat": t["cat"], "rep": rep, "ok": v.ok, "ran": v.ran,
                         "reason": v.reason, "detail": v.detail[:200],
                         "completion_tokens": toks, "wall_s": round(wall, 2)})
            flag = "PASS" if v.ok else ("FAIL" if v.ran else "INCONC")
            print(f"  {t['id']:20s} {flag:6s} {wall:5.1f}s  {v.reason}: {v.detail[:70]}")
    ok = sum(r["ok"] for r in rows)
    judged = sum(r["ran"] for r in rows)
    toks = [r["completion_tokens"] for r in rows if r["ok"]]
    print(f"\n  TOTAL {ok}/{len(rows)} ({judged} judged), median tokens on passes "
          f"{statistics.median(toks) if toks else '-'}")
    out = {"label": args.label, "model": args.model, "suite": "toolschema",
           "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "repeats": args.repeats, "rows": rows}
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / f"task_{args.label}.json"
    p.write_text(json.dumps(stamp(out, "toolschema"), indent=2))
    print(f"saved -> {p.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--max-tokens", type=int, default=1024)
    r.add_argument("--only", nargs="+", help="task id prefixes")
    args = ap.parse_args()
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())

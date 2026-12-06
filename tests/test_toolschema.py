"""Tests for bench/toolschema.py's validator, matcher, grading and task set.

Run: python3 -m unittest discover -s tests -v
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import toolschema as ts  # noqa: E402


def call(fn: str, args: dict) -> dict:
    return {"tool_calls": [{"function": {"name": fn, "arguments": json.dumps(args)}}]}


class Validate(unittest.TestCase):
    schema = ts.RUN_TASK["function"]["parameters"]

    def test_valid(self):
        self.assertEqual(ts.validate({"task": "test", "timeout_s": 120,
                                      "env": {"CI": "true"}}, self.schema), [])

    def test_env_as_a_list_of_pairs_fails(self):
        # The DaisyRose round's failure (§59), in this suite's terms.
        probs = ts.validate({"task": "test", "timeout_s": 120,
                             "env": [{"name": "CI", "value": "true"}]}, self.schema)
        self.assertTrue(any("env" in p for p in probs))

    def test_bounds_enum_extra_keys_and_bool_is_not_int(self):
        self.assertTrue(ts.validate({"task": "deploy", "timeout_s": 5}, self.schema))
        self.assertTrue(ts.validate({"task": "test", "timeout_s": 0}, self.schema))
        self.assertTrue(ts.validate({"task": "test", "timeout_s": 5, "verbose": True}, self.schema))
        self.assertTrue(ts.validate({"task": "test", "timeout_s": True}, self.schema))


class Matches(unittest.TestCase):
    def test_unordered_items_and_floats(self):
        want = ts.items({"old": "a", "new": "b"}, {"old": "c", "new": "d"})
        self.assertTrue(ts.matches([{"old": "c", "new": "d"}, {"old": "a", "new": "b"}], want))
        self.assertFalse(ts.matches([{"old": "a", "new": "b"}], want))
        self.assertTrue(ts.matches(2.50, 2.5))
        self.assertFalse(ts.matches("4", 4))
        self.assertTrue(ts.matches(["NO", "DK", "SE"], frozenset({"NO", "SE", "DK"})))


class Grade(unittest.TestCase):
    def setUp(self):
        self.t = next(t for t in ts.build_tasks() if t["id"] == "run-env")

    def test_pass_prose_wrong_value(self):
        good = {"task": "test", "timeout_s": 120, "fail_fast": True, "env": {"CI": "true"}}
        self.assertTrue(ts.grade(self.t, call("run_task", good)).ok)
        self.assertEqual(ts.grade(self.t, {"content": "ok"}).reason, "degraded_to_prose")
        self.assertEqual(ts.grade(self.t, call("run_task", {**good, "timeout_s": 2})).reason, "values")


class Absent(unittest.TestCase):
    def test_sending_an_excluded_key_fails(self):
        t = next(t for t in ts.build_tasks() if t["id"] == "absent-canary")
        args = {"environment": "dev", "version": "5.0.0", "replicas": 2}
        self.assertTrue(ts.grade(t, call("deploy", args)).ok)
        bad = {**args, "canary": {"percent": 5, "duration_min": 10}}
        self.assertEqual(ts.grade(t, call("deploy", bad)).reason, "should_be_absent")


class TaskSet(unittest.TestCase):
    def test_sixty_unique_tasks_with_tools_named(self):
        tasks = ts.build_tasks()
        self.assertEqual(len(tasks), 60)
        self.assertEqual(len({t["id"] for t in tasks}), 60)
        self.assertEqual(sum(t["cat"] == "toolschema-hard" for t in tasks), 20)
        for t in tasks:
            self.assertEqual(t["fn"], t["tools"][0]["function"]["name"])

    def test_wanted_values_are_themselves_schema_valid(self):
        # A wanted value the schema rejects would make the task unpassable.
        def concrete(v):
            if isinstance(v, frozenset):
                return [concrete(ts._thaw(w)) for w in v]
            if isinstance(v, dict):
                return {k: concrete(x) for k, x in v.items()}
            if isinstance(v, list):
                return [concrete(x) for x in v]
            return v
        for t in ts.build_tasks():
            props = t["schema"]["properties"]
            for k, v in t["want"].items():
                self.assertIn(k, props, t["id"])
                self.assertEqual(ts.validate(concrete(v), props[k], k), [], t["id"])


if __name__ == "__main__":
    unittest.main()

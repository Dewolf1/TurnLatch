import io
import os
import runpy
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from unittest.mock import patch

import models
from turnlatch import Assistant, IST, next_time


class Tests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.log = []
        self.bot = Assistant(":memory:", self.log.append, 0.06)
        self.send = self.bot.submit
        self.addCleanup(self.bot.db.close)

    def wait(self, condition):
        end = time.monotonic() + 2
        while time.monotonic() < end:
            with self.bot.lock:
                if condition():
                    return
            time.sleep(0.002)
        self.fail(self.log)

    def done(self):
        self.wait(lambda: not self.bot.busy)

    def test_uncooperative_model(self):
        entered, release, exited = (threading.Event() for _ in range(3))

        def slow(*args):
            yield "partial"
            entered.set()
            release.wait(1)
            exited.set()
            yield "obsolete"

        self.bot.generate = slow
        self.send("Explain gravity")
        self.assertTrue(entered.wait(1))
        self.send("My name is Adeeb")
        release.set()
        self.assertTrue(exited.wait(1))
        self.assertNotIn("obsolete", str(self.log))
        self.assertNotIn("partial", str(self.bot.history))

    def test_midflight_edit(self):
        self.send("Remind me to call Rahul at 6 PM.")
        self.wait(lambda: bool(self.log))
        self.send("Actually, make that 7 PM.")
        self.done()
        self.assertEqual(
            [r[0][11:16] for r in self.bot.db.execute("SELECT due FROM reminders")],
            ["19:00"],
        )
        self.assertEqual(sum("Scheduled" in s for s in self.log), 1)

    def test_concurrent(self):
        gate = threading.Barrier(12)

        def run(n):
            gate.wait()
            self.send(f"Remind me to task {n} at 9 am")

        with ThreadPoolExecutor(12) as pool:
            list(pool.map(run, range(12)))
        self.done()
        self.assertEqual(
            self.bot.db.execute("SELECT title FROM reminders").fetchall(),
            [(self.bot.focus,)],
        )
        self.assertEqual(self.bot.rev, 12)

    def test_replay_and_delivery(self):
        msg = "Remind me to stretch at 8 am"
        self.send(msg, "A")
        self.send(msg, "A")
        self.done()
        self.send(msg, "B")
        self.done()
        later = datetime.now(IST) + timedelta(days=2)
        self.bot.tick(later)
        self.bot.tick(later)
        self.send(msg, "A")
        self.assertEqual(self.log.count("ALERT   stretch"), 1)
        self.assertEqual(self.bot.rev, 2)
        with self.assertRaises(ValueError):
            self.send("different", "A")

    def test_memory_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = folder + "/test.db"
            a = Assistant(path, self.log.append)
            a.submit("My name is Sam", "first")
            a.submit("Actually, my name is Adeeb")
            a.submit("I live in Delhi")
            a.submit("I prefer tea")
            a.db.close()
            b = Assistant(path, self.log.append)
            b.submit("My name is Sam", "first")
            for query, value in [
                ("What's my name?", "Adeeb"),
                ("Where do I live?", "Delhi"),
                ("What do I prefer?", "tea"),
            ]:
                b.submit("/new")
                self.assertFalse(b.history)
                b.submit(query)
                self.assertIn(value, self.log[-1])
            b.db.close()

    def test_context(self):
        calls = []

        def respond(target, messages, cancel):
            calls.append((target, str(messages)))
            yield "ok"

        self.bot.generate = respond
        self.send("I live in Goa")
        self.send("Actually, I live in Delhi")
        self.send("/new")
        self.send("Suggest nearby walks")
        self.done()
        self.send("Which is shortest?")
        self.done()
        self.assertIn("Delhi", calls[0][1])
        self.assertNotIn("Goa", calls[0][1])
        self.assertIn("nearby walks", calls[1][1])

    @patch.dict(os.environ, {"CLOUD_API_KEY": "test", "ALLOW_CLOUD": "1"})
    def test_outage(self):
        attempts = []

        def fail(provider, *args):
            attempts.append(provider)
            yield "incomplete"
            raise TimeoutError

        self.bot.generate = fail
        self.send("Compare Python and Go")
        self.done()
        self.assertEqual(attempts, ["cloud", "local"])
        self.assertNotIn("incomplete", str(self.log))
        self.assertIn("failed", self.log[-1])
        self.send("My name is Adeeb")
        self.assertIn("Adeeb", self.log[-1])

    @patch.dict(os.environ, {"CLOUD_API_KEY": "test", "ALLOW_CLOUD": "1"})
    def test_private_route(self):
        self.assertEqual(models.route("Compare options", ["private"]), "local")
        self.assertEqual(models.route("Hi", []), "local")

    @patch("models.urlopen")
    def test_stream(self, mock):
        mock.return_value = io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\ndata: [DONE]\n'
        )
        self.send("Hi")
        self.done()
        self.assertEqual(self.log[-1], "TurnLatch   Hello")
        mock.return_value = io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"cut"}}]}\n'
        )
        self.send("Hi again")
        self.done()
        self.assertIn("failed", self.log[-1])

    def test_stop(self):
        self.send("Remind me to run at 5 pm")
        self.send("/stop")
        time.sleep(0.09)
        self.send("/list")
        self.assertIn("No reminders", self.log[-1])

    @patch("models.route", side_effect=AssertionError("Command routed to model"))
    def test_slash_commands_ignore_case_and_whitespace(self, _route):
        self.send("  /LIST?! ")
        self.assertEqual(self.log[-1], "TurnLatch   No reminders.")
        self.send("\t/StOp  ")
        self.assertEqual(self.log[-1], "SYSTEM   Stopped")
        self.assertTrue(self.bot.history)
        self.send(" /NEW\t")
        self.assertEqual(self.log[-1], "SYSTEM   New conversation")
        self.assertFalse(self.bot.history)

    @patch.dict(os.environ, {"TURNLATCH_DB": ":memory:"})
    def test_cli_quit_does_not_dispatch(self):
        for line in ("/quit", "/quit ", " /quit", "/QUIT", "\t/QuIt  "):
            with (
                self.subTest(line=line),
                patch("builtins.input", side_effect=[line, "/quit"]) as read,
                patch("builtins.print"),
                patch("threading.Thread.start"),
                patch("models.route") as route,
            ):
                cli = runpy.run_module("turnlatch", run_name="__main__")
                cli["app"].db.close()
                route.assert_not_called()
                read.assert_called_once_with()

    def test_edit_after_commit_and_cancel(self):
        self.send("Remind me to stretch at 5 PM")
        self.done()
        self.send("Make it 6 PM")
        self.done()
        self.send("/list")
        self.assertEqual(self.log[-1], "TurnLatch   stretch at 18:00 IST")
        self.send("Cancel it")
        self.send("/list")
        self.assertIn("No reminders", self.log[-1])

    def test_cancel_is_a_whole_word(self):
        self.bot.generate = lambda *args: iter(["model answer"])
        for text in ("Cancellation policy for flights", "Cancelled orders"):
            self.send(text)
            self.done()
            self.assertEqual(self.log[-1], "TurnLatch   model answer")
        for text in ("Cancel", "Cancel it"):
            self.send(text)
            self.assertIn("Try “Remind me", self.log[-1])
            self.send("Remind me to stretch at 5 PM")
            self.done()
            self.send(text)
            self.assertEqual(self.log[-1], "TurnLatch   Reminder cancelled.")
            self.send("/list")
            self.assertIn("No reminders", self.log[-1])

    @patch.dict(os.environ, {"CLOUD_API_KEY": "test", "ALLOW_CLOUD": "1"})
    def test_successful_fallback(self):
        def provider(target, *args):
            if target == "cloud":
                yield "partial"
                raise ConnectionError
            yield "local answer"

        self.bot.generate = provider
        self.send("Design a queue")
        self.done()
        self.assertEqual(self.log[-1], "TurnLatch   local answer")
        self.assertNotIn("partial", str(self.bot.history))

    def test_replayed_in_parallel(self):
        with ThreadPoolExecutor(8) as pool:
            list(
                pool.map(
                    lambda _: self.send("Remind me to stretch at 8 AM", "same"),
                    range(32),
                )
            )
        self.done()
        self.assertEqual(self.bot.rev, 1)
        self.assertEqual(self.log.count("SYSTEM   Duplicate ignored"), 31)

    def test_stale_worker_bypasses_cancel_signal(self):
        self.send("Remind me to call Rahul at 6 PM")
        old_revision = self.bot.rev
        self.send("Make that 7 PM")
        # Simulate a worker that already left its wait before the edit arrived.
        from unittest.mock import Mock
        missed = Mock()
        missed.wait.return_value = False
        self.bot._schedule(old_revision, missed, "call Rahul", datetime.now(IST))
        self.done()
        self.assertEqual(sum("Scheduled" in s for s in self.log), 1)
        self.assertIn("07:00 PM", self.log[-1])

    def test_next_time_noon_midnight_and_rollover(self):
        cases = [
            # (label, frozen now, (hour, minute, suffix), expected)
            (
                "12 PM is noon later today",
                datetime(2026, 6, 15, 9, 15, 30, tzinfo=IST),
                ("12", None, "pm"),
                datetime(2026, 6, 15, 12, 0, tzinfo=IST),
            ),
            (
                "12 PM with minutes later today",
                datetime(2026, 6, 15, 9, 15, 30, tzinfo=IST),
                ("12", "45", "PM"),
                datetime(2026, 6, 15, 12, 45, tzinfo=IST),
            ),
            (
                "12 AM is midnight and rolls to next day when earlier",
                datetime(2026, 6, 15, 9, 15, 30, tzinfo=IST),
                ("12", None, "am"),
                datetime(2026, 6, 16, 0, 0, tzinfo=IST),
            ),
            (
                "12 AM with minutes rolls to next day when earlier",
                datetime(2026, 6, 15, 9, 15, 30, tzinfo=IST),
                ("12", "30", "AM"),
                datetime(2026, 6, 16, 0, 30, tzinfo=IST),
            ),
            (
                "exact match rolls forward one day",
                datetime(2026, 6, 15, 12, 0, 0, tzinfo=IST),
                ("12", "00", "pm"),
                datetime(2026, 6, 16, 12, 0, tzinfo=IST),
            ),
            (
                "earlier time rolls forward across month boundary",
                datetime(2026, 1, 31, 23, 30, 0, tzinfo=IST),
                ("11", "15", "pm"),
                datetime(2026, 2, 1, 23, 15, tzinfo=IST),
            ),
            (
                "exact match rolls forward across month boundary",
                datetime(2026, 1, 31, 23, 30, 0, tzinfo=IST),
                ("11", "30", "pm"),
                datetime(2026, 2, 1, 23, 30, tzinfo=IST),
            ),
            (
                "12 AM rolls forward across month boundary",
                datetime(2026, 1, 31, 23, 30, 0, tzinfo=IST),
                ("12", "00", "am"),
                datetime(2026, 2, 1, 0, 0, tzinfo=IST),
            ),
        ]
        for label, now, args, expected in cases:
            with self.subTest(label=label), patch("turnlatch.datetime") as mock_dt:
                mock_dt.now.return_value = now
                due = next_time(*args)
                mock_dt.now.assert_called_once_with(IST)
                self.assertEqual(due, expected)
                self.assertEqual(due.tzinfo, IST)
                self.assertEqual(due.minute, expected.minute)
                self.assertEqual(due.second, 0)
                self.assertEqual(due.microsecond, 0)

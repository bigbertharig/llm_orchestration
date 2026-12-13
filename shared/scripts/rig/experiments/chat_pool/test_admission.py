import multiprocessing as mp
from pathlib import Path
import tempfile
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from admission import Refused, reserve, reconcile

A = dict(model="A", max_tokens=4096, cost={"X": 60, "parent-A": 20})
B = dict(model="B", max_tokens=4096, cost={"X": 40, "parent-B": 20})


def observation(free=110, reflected=None):
    return {"X": (110, 10, free, False, reflected or {}),
            "parent-A": (50, 10, 50, False, {}),
            "parent-B": (50, 10, 50, False, {})}


def race(path, key, barrier, results):
    barrier.wait(timeout=15)
    try:
        results.put(reserve(path, key, key, 4096, A, observation))
    except Refused as err:
        results.put(str(err))


class Admission(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "ledger.db")

    def admit(self, owner="a", key="1", profile=A, observe=observation, tokens=4096):
        return reserve(self.path, owner, key, tokens, profile, observe)

    def test_reflected_and_retained(self):
        self.assertTrue(self.admit())
        reconcile(self.path, "a", "1", "attached", verified=True, profile=A)
        self.assertTrue(self.admit("b", "2", B, lambda: observation(50, {"1": 60})))
        with self.assertRaises(Refused):
            self.admit("c", "3", B)
        reconcile(self.path, "a", "1", "released", verified=True)
        with self.assertRaises(Refused):
            self.admit("c", "3", A, lambda: observation(69, {"2": 40}))
        self.assertTrue(self.admit("c", "3", A, lambda: observation(70, {"2": 40})))

    def test_partial_materialization(self):
        self.admit()
        with self.assertRaises(Refused):
            self.admit("b", "2", B, lambda: observation(79, {"1": 30}))
        self.assertTrue(self.admit("b", "2", B, lambda: observation(80, {"1": 30})))

    def test_timeout_and_tombstone(self):
        self.admit()
        reconcile(self.path, "a", "1", "uncertain")
        self.assertFalse(self.admit())
        for owner, key, evidence in [("a", 1, True), ("b", "1", True), ("a", "2", True), ("a", "1", False)]:
            with self.assertRaises(Refused):
                reconcile(self.path, owner, key, "released", verified=evidence)
        with self.assertRaises(Refused):
            reconcile(self.path, "a", "1", "attached", verified=True, profile=B)
        with self.assertRaises(Refused):
            self.admit("b", "2")
        reconcile(self.path, "a", "1", "released", verified=True)
        self.assertTrue(self.admit("b", "2"))
        with self.assertRaises(Refused):
            self.admit()
        with self.assertRaises(Refused):
            reconcile(self.path, "a", "1", "released", verified=True)

    def test_preflight_atomicity(self):
        with self.assertRaises(Refused):
            self.admit(tokens=4097)
        for card, sample in [("parent-A", (50, 10, 29, False, {})),
                             ("X", (110, 10, 110, True, {}))]:
            with self.assertRaises(Refused):
                self.admit(observe=lambda: observation() | {card: sample})
        self.assertTrue(self.admit())

    def test_last_slot_and_process_exit(self):
        ctx = mp.get_context("spawn")
        barrier, results = ctx.Barrier(2), ctx.Queue()
        workers = [ctx.Process(target=race, args=(self.path, k, barrier, results))
                   for k in ("one", "two")]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(25)
            self.assertEqual(worker.exitcode, 0)
        self.assertCountEqual([results.get(timeout=2) for _ in workers], [True, "capacity: X"])
        with self.assertRaises(Refused):
            self.admit()


if __name__ == "__main__":
    unittest.main()

"""Exercise the full training loop using synthetic data and no network access."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evore.agents import mock_handler
from evore.config import Config
from evore.data import Entity, Item, Spec
from evore.llm import MockLLM, StopRun
from evore.train import Trainer


class TrainingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cfg = Config(dataset="midred", batch_size=4, epochs=2, workers=1)
        self.spec = Spec.load("midred")
        # Two texts per group. The mock predicts a different relation on every text.
        self.pool = [
            Item(str(i), str(i // 2), "A and B",
                 [Entity("E1", "A", "Bacteria", [(0, 1)]), Entity("E2", "B", "Disease", [(6, 7)])],
                 {("E1", "connecting", "E2")})
            for i in range(40)
        ]

    def trainer(self):
        return Trainer(self.cfg, self.spec, MockLLM(handler=mock_handler), self.path, self.pool,
                       log=lambda message: None)

    def rows(self):
        return [json.loads(line) for line in (self.path / "log.jsonl").read_text().splitlines()]

    def test_all_batches_run_when_no_proposals_improve(self):
        trainer = self.trainer()
        self.assertTrue({x.group for x in trainer.update}.isdisjoint(x.group for x in trainer.valid))
        self.assertEqual(len(trainer.valid), 10)
        summary = trainer.run()
        rows = self.rows()
        self.assertEqual(summary["steps"], 16)
        self.assertEqual(summary["rejected_rewrites"], 16)
        self.assertEqual(summary["memory_cases"], 0)
        for epoch in (1, 2):
            batches = [r["items"] for r in rows if r["epoch"] == epoch]
            self.assertEqual(len(batches[-1]), 2)
            self.assertCountEqual([i for batch in batches for i in batch], [x.item_id for x in trainer.update])

    def test_resume_at_next_batch_and_do_not_repeat_completed_epochs(self):
        trainer = self.trainer()
        step = trainer.step

        def interrupt(batch):
            if trainer.state["step"] == 6:
                raise StopRun("mock interruption")
            return step(batch)

        with patch.object(trainer, "step", side_effect=interrupt), self.assertRaises(StopRun):
            trainer.run()
        self.assertEqual(len(self.rows()), 6)
        self.trainer().run()
        self.trainer().run()
        self.assertEqual([r["step"] for r in self.rows()], list(range(1, 17)))
        for epoch in (1, 2):
            self.assertCountEqual([i for r in self.rows() if r["epoch"] == epoch for i in r["items"]],
                                  [x.item_id for x in trainer.update])

    def test_instruction_and_cases_are_selected_together(self):
        self.cfg.epochs = 1
        self.cfg.batch_size = 15
        trainer = self.trainer()
        scores = [{"score": value, "summary": str(value), "failed_calls": 0, "fallback_calls": 0}
                  for value in (0.5, 0.503, 0.51)]
        with patch.object(trainer, "_valid", side_effect=scores):
            summary = trainer.run()
        self.assertEqual([row["kept"] for row in self.rows()], [False, True])
        self.assertEqual(summary["instruction_version"], 1)
        self.assertEqual([c.step for c in trainer.memory.cases], [2])

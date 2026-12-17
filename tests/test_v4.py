"""Train-time and inference invariants, independent of checkpoint availability."""

import unittest
import numpy as np
import torch
from decision.world4 import World, Episode
from decision.maze_env import MazeEnv, DIRECTIONS
from decision.train4 import gae, Policy, update
from decision.heads4 import levels
from decision.decode4 import Map
from decision.targets4 import simulate
from decision.stats4 import calibration


class Dummy:
    class Index:
        def __getitem__(self, key):
            return 0

    index = Index()


def custom(walls):
    env = MazeEnv(9, set(walls), (8, 8), (2, 2))
    row = dict(id="fixture", gold=dict(zip(DIRECTIONS, env.clear_mask())))
    w = World("fixture", Dummy(), [(row, env)])
    w.attach(np.zeros((1, 4)))
    return w


class TestV4(unittest.TestCase):
    def test_gae_critic_and_terminal(self):
        v = torch.tensor([0.2, 0.4, 10.0])
        adv, ret = gae(
            torch.tensor([0.0, 1.0, 99.0]), v, torch.tensor([1.0, 0.0, 0.0]), 0.9, 0.5
        )
        torch.testing.assert_close(adv, torch.tensor([0.43, 0.6, 89.0]))
        torch.testing.assert_close(ret, torch.tensor([0.63, 1.0, 99.0]))

    def test_mc(self):
        adv, ret = gae(
            torch.tensor([0.5, 1.0]),
            torch.tensor([3.0, 4.0]),
            torch.tensor([1.0, 1.0]),
            0.9,
            1.0,
        )
        torch.testing.assert_close(ret, torch.tensor([1.4, 1.0]))

    def test_actor_critic_updated(self):
        torch.manual_seed(123)
        model = Policy()
        x, c = torch.randn(128, 4, 9), torch.randn(128, 4)
        logits, v = model(x, c)
        a = torch.arange(128) % 4
        old = logits.log_softmax(1)[torch.arange(128), a].detach()
        stats = update(
            model,
            torch.optim.Adam(model.parameters(), lr=0.02),
            [x, c, a, old, torch.randn(128), torch.randn(128)],
            "base",
        )
        self.assertGreater(stats["clip_fraction"], 0)
        l2, v2 = model(x, c)
        self.assertFalse(torch.equal(l2, logits))
        self.assertFalse(torch.equal(v2, v))

    def test_score_bins(self):
        p = np.linspace(0, 1, 101)
        dist = levels(p)
        np.testing.assert_allclose(dist.sum(1), 1)
        np.testing.assert_allclose(dist @ np.arange(5), 4 * p)

    def test_soft_targets(self):
        m = calibration(np.array([0.25, 0.75]), np.array([0.25, 0.75]))
        self.assertAlmostEqual(m["brier"], 0.1875)
        self.assertEqual(m["ece"], 0)
        self.assertEqual(m["soft_mse"], 0)
        self.assertAlmostEqual(m["auc"], 0.75)

    def test_unseen_walls_do_not_affect_observations_or_plan(self):
        a = custom([])
        b = custom([(6, c) for c in range(1, 9)])
        self.assertNotEqual(a.dist[a.start][0], b.dist[b.start][0])
        ea, eb = Episode(a, 120), Episode(b, 120)
        for x, y in zip(ea.obs(0), eb.obs(0)):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(
            Map(a).hints(ea, np.array([True])), Map(b).hints(eb, np.array([True]))
        )

    def test_planner_skips_non_triggered(self):
        w = custom([])
        ep = Episode(w, 120)
        planner = Map(w)
        self.assertFalse(planner.hints(ep, np.array([False])).any())
        self.assertEqual(
            planner.hints(ep, np.array([True])).tolist(), [[True, False, True, False]]
        )

    def test_vector_matches_scalar(self):
        w = World("test", Dummy())
        ep = Episode(w, 120)
        rng = np.random.default_rng(12345)
        for _ in range(120):
            a = rng.integers(4, size=w.n)
            ep.move(a)
            for i, e in enumerate(w.envs):
                e.step(a[i])
                self.assertEqual(ep.p[i], w.offset[i] + w.pos(e.position))
                self.assertEqual(ep.steps[i], e.steps)
                self.assertEqual(ep.solved[i], e.reached)

    def test_reference_targets(self):
        w = custom([])
        y = simulate(
            w.start,
            w.goal,
            np.array([1]),
            w.delta,
            w.free,
            w.dist,
            w.manhattan,
            w.stride,
            20,
            0,
        )
        np.testing.assert_array_equal(y, [[0, 0, 1, 0, 1]])

    def test_teacher_never_marks_blocked(self):
        w = World("train", Dummy())
        a = w.teacher(w.cells)
        self.assertFalse((a & ~w.free[w.cells[:, None] + w.delta]).any())


class TestDemo(unittest.TestCase):
    def test_published_demo_matches_cached_batch(self):
        import json
        from decision.cache4 import records, OUT
        from decision.predict4 import Predictor

        if not (OUT / "features.npz").exists():
            self.skipTest("requires cached frozen features")
        from decision.world4 import EncoderTable

        table = EncoderTable()
        model = Predictor()
        with open("results/v4/heads_test.jsonl", encoding="utf8") as f:
            targets = [
                r
                for r in map(json.loads, f)
                if r["seed"] == 0 and r["budget"] == 120 and r["method"] == "base"
            ]
        self.assertEqual(len(targets), 44)
        for (_, e), target in zip(records("test"), targets):
            window = e.render_window()
            embedding = table.x[table.index["\n".join(window)]]
            pred = model.predict(
                window, e.size, e.position, e.goal, embedding=embedding
            )
            np.testing.assert_allclose(pred["Choice"], target["choice"], atol=1e-5)
            np.testing.assert_allclose(
                pred["Score"], np.array(target["score"]) * 4, atol=1e-5
            )
            self.assertAlmostEqual(pred["Noul"], target["noul"], places=5)

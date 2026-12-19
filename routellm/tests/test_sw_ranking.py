import sys
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from routellm.controller import Controller


@unittest.skipUnless(
    all(find_spec(name) for name in ("numpy", "pandas", "sklearn")),
    "Requires the ranking dependencies",
)
class RankingTests(unittest.TestCase):
    def build_router(self, rows):
        import pandas as pd

        from routellm.routers.similarity_weighted import utils

        battles = pd.DataFrame(
            [
                dict(
                    model_a=a,
                    model_b=b,
                    winner_model_a=int(winner == "A"),
                    winner_model_b=int(winner == "B"),
                    prompt='["offline synthetic prompt"]',
                )
                for a, b, winner, _ in rows
            ],
            index=range(1, len(rows) * 2, 2),
        )
        vectors = [row[3] for row in rows]
        datasets = SimpleNamespace(
            load_dataset=lambda *a, **kw: SimpleNamespace(
                to_dict=lambda: {"embeddings": vectors}
            ),
            concatenate_datasets=lambda items: SimpleNamespace(
                to_pandas=lambda: battles
            ),
        )
        # Keep tier membership fixed while exercising the real remapping,
        # similarity normalization, weighted fit and routing decision.
        tiers = {"a": 0, "a2": 0, "b": 1, "b2": 1}
        with patch.dict(sys.modules, datasets=datasets), patch.object(
            utils, "compute_tiers", return_value=tiers
        ):
            return Controller(
                ["sw_ranking"],
                "strong",
                "weak",
                config={
                    "sw_ranking": {
                        "arena_battle_datasets": ["battles"],
                        "arena_embedding_datasets": ["vectors"],
                        "strong_model": "a",
                        "weak_model": "b",
                        "num_tiers": 2,
                    }
                },
            )

    @patch("routellm.routers.routers.get_embedding", return_value=[1.0, 0.0])
    def test_intra_tier_battles_cannot_move_score_or_decision(self, embedding):
        direct = [
            ("a", "b", "A", [0.6, 0.8]),
            ("a", "b", "B", [0.0, 1.0]),
            ("a", "b", "tie", [0.28, 0.96]),
        ]
        baseline = self.build_router(direct)
        threshold = baseline.routers["sw_ranking"].calculate_strong_win_rate("test")
        self.assertGreater(threshold, 0.5)
        self.assertEqual(baseline.route("test", "sw_ranking", threshold), "strong")
        for first, second in [("A", "B"), ("B", "A")]:
            with self.subTest(first=first):
                # Both extra prompts are closer than any inter-tier prompt.
                rows = [
                    direct[0],
                    ("a", "a2", first, [1.0, 0.0]),
                    direct[1],
                    ("b", "b2", second, [1.0, 0.0]),
                    direct[2],
                ]
                client = self.build_router(rows)
                score = client.routers["sw_ranking"].calculate_strong_win_rate("test")
                self.assertAlmostEqual(score, threshold, places=12)
                self.assertEqual(
                    client.route("test", "sw_ranking", threshold), "strong"
                )
                self.assertEqual(client.route("test", "sw_ranking", 0.5), "strong")

    def test_interleaved_weights_follow_battles_by_position(self):
        import pandas as pd

        from routellm.routers.similarity_weighted.utils import compute_elo_mle_with_tie

        rows = pd.DataFrame(
            [(0, 1, "model_a"), (0, 0, "model_b"), (0, 1, "model_b"), (1, 1, "tie")],
            columns=["model_a", "model_b", "winner"],
            index=[2, 4, 6, 9],
        )
        expected = compute_elo_mle_with_tie(rows.iloc[[0, 2]], sample_weight=[7, 2])
        actual = compute_elo_mle_with_tie(rows, sample_weight=[7, 900, 2, 300])
        pd.testing.assert_series_equal(actual, expected)
        with self.assertRaises(ValueError):
            compute_elo_mle_with_tie(rows, sample_weight=[1, 2])

    @patch("routellm.routers.routers.get_embedding")
    def test_only_internal_battles_are_neutral(self, embedding):
        client = self.build_router([("a", "a2", "A", [1, 0]), ("b", "b2", "B", [0, 1])])
        self.assertEqual(client.route("test", "sw_ranking", 0.5), "strong")
        self.assertEqual(client.route("test", "sw_ranking", 0.51), "weak")
        embedding.assert_not_called()

    def test_filtering_can_leave_a_single_winner_label(self):
        import pandas as pd

        from routellm.routers.similarity_weighted.utils import compute_elo_mle_with_tie

        rows = pd.DataFrame(
            [(0, 0, "model_b"), (0, 1, "model_a")],
            columns=["model_a", "model_b", "winner"],
        )
        scores = compute_elo_mle_with_tie(rows)
        self.assertGreater(scores[0], scores[1])

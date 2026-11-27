"""Small synthetic fixtures test the audit, not KIMI 3 numerical behavior."""

import copy
import unittest

from inspect_kimi3 import layer_table


class LayerTableTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "num_hidden_layers": 4,
            "linear_attn_config": {"kda_layers": [1, 2, 3], "full_attn_layers": [4]},
            "num_experts": 2, "first_k_dense_replace": 1, "moe_layer_freq": 1,
            "attn_res_block_size": 2,
        }

    def test_zero_and_one_based_indices_are_distinct(self):
        rows = layer_table(self.config)
        self.assertEqual(rows[0]["code_index"], 0)
        self.assertEqual(rows[0]["display_layer"], 1)
        self.assertEqual([row["ffn"] for row in rows], ["dense", "MoE", "MoE", "MoE"])
        self.assertEqual([row["attention"] for row in rows], ["KDA", "KDA", "KDA", "MLA"])
        self.assertEqual([row["attnres_new_block"] for row in rows], [True, False, True, False])

    def test_missing_layer_is_rejected(self):
        self.config["linear_attn_config"]["kda_layers"] = [1, 2]
        with self.assertRaisesRegex(ValueError, "partition"):
            layer_table(self.config)

    def test_overlapping_layers_are_rejected(self):
        self.config["linear_attn_config"]["full_attn_layers"] = [3, 4]
        with self.assertRaisesRegex(ValueError, "partition"):
            layer_table(self.config)

    def test_duplicate_layer_is_rejected(self):
        self.config["linear_attn_config"]["kda_layers"] = [1, 2, 2, 3]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            layer_table(self.config)

    def test_input_is_not_mutated(self):
        before = copy.deepcopy(self.config)
        layer_table(self.config)
        self.assertEqual(self.config, before)


if __name__ == "__main__":
    unittest.main()

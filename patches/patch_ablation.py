"""Add an optional `ablation` setting to the official continual-backprop code.

Run from the root of the official repository (shibhansh/loss-of-plasticity):

    python lop/permuted_mnist/repro/patches/patch_ablation.py

It edits three files in place and is safe to run twice. With `ablation`
unset (or "none") the code behaves exactly as before. Values:

    replace_most_useful   replace the HIGHEST-utility mature units
    random_outgoing       give new units random outgoing weights instead of zero
    no_bias_correction    skip the next-layer bias adjustment on replacement

Note: in the official code the bias adjustment is always zero, because
test_features() resets the unit's mean activation to 0 before
gen_new_features() uses it. `no_bias_correction` is therefore a no-op.
The random-replacement variant needs no patch: set "util_type": "random".
"""
import sys

EDITS = {
    "lop/permuted_mnist/online_expr.py": [
        ("    classes_per_task = 10\n",
         "    ablation = params.get('ablation', 'none')\n    classes_per_task = 10\n"),
        ("            accumulate=True,\n            device=dev,\n",
         "            accumulate=True,\n            ablation=ablation,\n            device=dev,\n"),
    ],
    "lop/algos/cbp.py": [
        ("            weight_decay=0\n    ):",
         "            weight_decay=0,\n            ablation='none'\n    ):"),
        ("            accumulate=accumulate,\n        )",
         "            accumulate=accumulate,\n            ablation=ablation,\n        )"),
    ],
    "lop/algos/gnt.py": [
        ("            accumulate=False,\n    ):",
         "            accumulate=False,\n            ablation='none',\n    ):"),
        ("        self.accumulate = accumulate\n",
         "        self.accumulate = accumulate\n        self.ablation = ablation\n"),
        ("torch.topk(-self.bias_corrected_util[i][eligible_feature_indices],",
         "torch.topk((1 if self.ablation == 'replace_most_useful' else -1) * self.bias_corrected_util[i][eligible_feature_indices],"),
        ("next_layer.bias.data += (next_layer.weight.data[:, features_to_replace[i]] * \\\n",
         "next_layer.bias.data += float(self.ablation != 'no_bias_correction') * (next_layer.weight.data[:, features_to_replace[i]] * \\\n"),
        ("next_layer.weight.data[:, features_to_replace[i]] = 0\n",
         "if self.ablation == 'random_outgoing':\n"
         "                    next_layer.weight.data[:, features_to_replace[i]] = torch.empty(next_layer.out_features, num_features_to_replace[i]).uniform_(-self.bounds[i + 1], self.bounds[i + 1]).to(self.device)\n"
         "                else:\n"
         "                    next_layer.weight.data[:, features_to_replace[i]] = 0\n"),
    ],
}

for path, edits in EDITS.items():
    src = open(path).read()
    if "ablation" in src:
        print("skip (already patched):", path)
        continue
    for old, new in edits:
        n = src.count(old)
        if n != 1:
            sys.exit(f"ABORT: expected 1 match in {path}, found {n} for: {old[:60]!r}")
        src = src.replace(old, new)
    open(path, "w").write(src)
    print("patched:", path)

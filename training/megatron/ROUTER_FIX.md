# Router corrections

The original router accumulated capacity-padded dispatch counts. With padding,
all experts appeared equally loaded and adaptive bias updates were zero.
The follow-up patch accumulates original assignments, before dropping/padding,
for none, aux_loss and seq_aux_loss routes. Evaluation and no-grad forwards do
not accumulate. Dispatcher outputs and auxiliary loss formulas are unchanged.

For an existing Ling-patched core_v0.13.0 checkout, from Ling-V2:

```bash
bash training/megatron/apply_router_bias_fix.sh
python training/megatron/test_router_bias_counts.py -v
```

Pass another checkout path as the first argument to the shell script. Fresh
installs through apply_patch.sh also include the correction. The regression
fails on the original code and passes after applying the patch.
Bias updates still require a nonzero rate; existing SFT launch scripts set zero.
For a new recovery training run, set ROUTER_BIAS_UPDATE_RATE=1e-3 in its launcher
and monitor real assignment counts and held-out quality. This is a starting
experiment, not a guarantee of uniform routing or recovered model quality.

HF architecture sources now match the Ling Megatron group-scoring rule:
top_k / topk_group scores per group. For top-32/two groups this means 16,
not the previously hard-coded 2. Top-4/two groups is unchanged. Old exports
carry their own Python source and require a separate corrected copy, using
`tools/fix_hf_router_grouping.py --source OLD --output NEW`.

## Checkpoint integrity

`tools/check_router_weights.py MODEL_DIR` screens router weights without loading
expert MLPs. It reports nonfinite, extremely large, or near-zero router tensors.
Thresholds are integrity heuristics, not quality metrics. Zero expert biases
are reported but are not themselves treated as corrupted weights.

Inspection of the supplied alpha iter35200 found broken BF16 routers at layers
1, 5, 6, 9, 10, 14. The same broken tensors exist in DCP, so this damage is not
introduced by the HF conversion. FP32 master parameters in the same checkpoint
have normal scales and can be used for recovery. The exact original BF16 tensors
cannot be inferred from their corrupt contents; recovery casts the saved FP32
master parameters to BF16.

`tools/repair_hf_router_from_dcp.py --source OLD --dcp ITER_DIR --output NEW`
creates a separate HF model. Set PYTHONPATH to the Megatron checkout. It checks
that each broken HF router equals its DCP counterpart, requires full unsharded
FP32 master tensors, replaces only flagged routers and verifies every tensor
in each rewritten shard. Sources are untouched. A router_recovery.json file
records replacements. This does not validate or repair all other model weights;
quality and real-token routing must be measured again after recovery.

Correct dispatch counts and corrected group selection do not guarantee equal
per-token mixture weights. Forcing equal weights or adding a weight floor would
change the learned model and is not part of these correctness fixes.

## Verified local recovery (2026-11-29)

Original model directory: `/media/adamo/usemka/maked/aligning_internal_geometry_modeldir`.
The alpha BF16 router tensors in HF exactly match the damaged tensors in
`poziomka_5_2309_4_dcp/iter_0035200`. All 15 expert-bias buffers in each HF model
are zero. Base router weights passed the broad scale screen; six alpha routers
failed. The two near-zero routers produce exactly 0.5 sigmoid scores on 64
seeded synthetic input vectors, while their restored FP32-master-derived BF16
counterparts produce thousands of distinct scores. This is a numerical smoke
test, not a real-token quality evaluation.

New model names:
- `Poziomka-Baza-2026-09-05-routing-fixed`: corrected HF group scoring.
- `poziomka_5_2309_4_iter35200-alpha-router-repaired`: recovered six router weights.

Re-run the real-token load and weight reports on these new directories. Old
reports describe the original checkpoints. A large ratio between selected
mixture weights can still be valid and is not automatically a corruption flag.

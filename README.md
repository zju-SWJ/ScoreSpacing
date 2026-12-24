# ScoreSpacing

PyTorch implementation of **Beyond Ranking: How Score Spacing Shapes Visual Token Pruning**.

We compare DPP and MMR under two score mappings that preserve relevance ranks and ties. Min–Max rescales the raw scores. Midrank maps descending average rank `m` to `(N - m) / (N - 1)` for `N > 1`. Both rules use the same visual features, raw attention scores and integer budget.

## Verify the paper results on CPU

From the repository root, use Python 3.10+ and NumPy. The verification runs offline once NumPy is installed.

```bash
python -m pip install "numpy>=1.26"
python scripts/verify_results.py
```

The script checks the [evidence files](evidence/sha256.json), recomputes the statistics, compares selected values with the paper and writes `runs/verified.json`. It exits with an error on a failed check. To reproduce the model predictions themselves, follow [Run the experiments](#run-the-experiments).

| Paper | Where to look in `runs/verified.json` |
| --- | --- |
| Figure 1 | `example` gives the rank and retention of the highlighted token in a replay of ChartQA #1892, with the four recorded answers. |
| Table 1, Figure 2 and Table 2 | `selection.power_law`, `selection.cells` and `selection.replacement_pct` report the fits, overlap with top-k and replacement rates. |
| Section 4.2 | `first_disagreement` summarizes the first different choices and subsequent selections. |
| Table 3, Figure 3 and Tables 8–11 | `performance.cells` gives means, per-benchmark scores and paired intervals for the four matched configurations. `performance.reversals` counts reversals and shifts. The other Table 8 baselines require separate runs. |
| Tables 4–5 and Figure 4 | `extensions.powers`, `extensions.scope` and `extensions.weights`. |
| Table 6 | `additional_benchmarks` recomputes scores, gaps and paired intervals from the bundled scores for TextVQA, AI2D and POPE. The image evaluator covers the three primary benchmarks only. |
| Table 7 | `performance.mean_absolute_changes` includes the unrounded contrast and the difference of the displayed values. |
| Appendix C.3 | `image_sensitivity` repeats the ten comparisons with image clusters. The primary intervals use questions or intact pairs. |
| Tables 12–13 | `extensions.qwen25_layers` and `extensions.layers` give the scores at each pruning layer for Qwen2.5-VL and Qwen3-VL, respectively. |
| Table 14 | `extensions.score_sources` reports all four configurations for each of FastV and HAWK. |

The offline check compares every score and mean in Tables 12–14 with the paper. It reuses layer 2 from the matched runs and averages stored benchmark scores for the remaining layers and alternative score sources. The archived FastV scores have two decimal places. To generate new per-question predictions, use the [layer and score-source runs](#pruning-layers-and-score-sources) below.

`image_clusters.json` gives one anonymous group ID per question or intact pair in score order. Within each benchmark, two units belong to the same cluster if they share an image with identical RGB pixels, directly or through a chain of such links. We sample clusters with replacement and include all their units on each draw. The three benchmarks retain equal weight.

Each primary benchmark file contains aligned numeric columns. The four main configurations in `scores` use fractional scores per question or intact VQAv2 pair. Within each model, `selection` stores per-image token counts, fitted parameters and integer intersection sizes with top-k and between mappings. The two images in a VQAv2 pair count separately here. `first` records the first choices and subsequent counts on Qwen2.5-VL. Its `before` flag uses the last rank in the Min–Max winner’s tie group. Extra runs in `extensions` use percentage points. The files omit input images, prompts and full generations.

## Use the selectors

With PyTorch installed, run from the repository root. Supply one feature vector and one raw relevance score per visual token. The returned indices follow the original visual sequence.

```python
import torch
from scorespacing import select_dpp, select_mmr

torch.manual_seed(42)
features, scores, k = torch.randn(64, 32), torch.rand(64), 8

for mapping in ("minmax", "midrank"):
    dpp_ids, fallback_count = select_dpp(features, scores, k, calibration=mapping)
    mmr_ids = select_mmr(features, scores, k, calibration=mapping, alpha=0.5)
    print(mapping, dpp_ids.tolist(), mmr_ids.tolist())
```

See [score mappings](scorespacing/calibrate.py) and [selection rules](scorespacing/selectors.py). DPP floors qualities at 1e-6 and falls back to the largest remaining quality if the maximum gain is at most 1e-10. MMR uses a diversity weight of 0.5 in the main comparison.

## Run the experiments

Use a CUDA GPU and a separate Python 3.10+ environment per row. Install a compatible CUDA build of PyTorch, then run `python -m pip install ".[qwen25]"`, substituting the appropriate extra. The evaluators accept `--model-id` for local checkpoints.

For `scripts/eval_image.py`, use `--revision` to select a Hub commit, branch or tag. The evaluator loads the model and processor from the same resolved commit and records it as `model_revision`. For a local checkpoint, it records weight filenames, sizes and modification times in the revision fingerprint and hashes the contents of supporting files. Use a fresh output directory when changing model versions or rerunning an experiment with incompatible settings. Traced runs have separate filenames. Keep one run per comparison cell in the analysis input directory.

| Extra | Transformers | Backbone | Pruning layer (zero-based) |
| --- | --- | --- | --- |
| `qwen25` | 4.51.3 | `qwen25_vl` | 2 |
| `modern` | 5.20.2 | `qwen3_vl`, `internvl35`, `llava_next` | 2 |
| `qwen4` | ≥5.26.0 | Qwen4-35B-A3B-FP8, direct answers | 3 |

### Data

Prepare ChartQA test (2,500 questions), DocVQA validation (5,349 questions) and [2,000 fixed VQAv2 complementary pairs](./configs/vqav2_pairs_2000.json). For VQAv2, supply the extracted validation questions and annotations JSONs and COCO val2014 JPEGs.

```bash
python scripts/prepare_data.py --output-dir ./data --datasets chartqa docvqa
python scripts/prepare_data.py --output-dir ./data --datasets vqav2_pairs \
  --vqav2-raw-dir ./inputs/vqav2_val2014 --coco-dir ./inputs/coco_val2014
```

### Matched comparisons

Repeat the first command for `docvqa` and `vqav2_pairs`. For each `modern` model, change the backbone and output directory and omit both `--paper-query-span` and `--trace-selection`. For each backbone, keep the model, hardware, software stack, code and generation settings fixed across all three benchmarks and both budgets. Use the same prepared data for every backbone. The analysis checks the ordered records and image contents independently of local file paths. Start with fresh output directories when changing evaluator versions.

```bash
python scripts/eval_image.py --backbone qwen25_vl --dataset chartqa \
  --data-dir ./data --output-dir ./runs/matched/qwen25_vl \
  --methods topk dpp_minmax dpp_midrank mmr_minmax_a50 mmr_midrank_a50 \
  --keep-ratios 0.25 0.125 --use-cuda-graph --save-indices \
  --paper-query-span --trace-selection

python scripts/eval_qwen4_moe.py --mode eval --data-dir ./data \
  --output-dir ./runs/matched/qwen4 --datasets chartqa docvqa vqav2_pairs \
  --methods topk dpp_minmax dpp_midrank mmr_minmax_a50 mmr_midrank_a50 \
  --keep-ratios 0.25 0.125 --use-cuda-graph --save-indices
```

On Qwen2.5-VL, `--paper-query-span` preserves trailing whitespace after removing the prompt suffix. The optional `--trace-selection` replays both rules on the same layer-2 inputs during the 25% Midrank MMR run. Each 12.5% trajectory is a prefix of the longer one. The summary counts each shared first disagreement once and reports late or absent disagreements separately. For DPP, the top 5% criterion uses normalized midranks ≥ 0.95.

### Analyze the results

After all five models finish, run the paired analysis. For scores alone, omit `--with-sets` and skip recording top-k and indices.

```bash
python scripts/analyze_interaction.py --inputs ./runs/matched \
  --output ./runs/comparisons.json --with-sets
```

| Output | Paper result |
| --- | --- |
| `power_law` | Mean token count, decay exponent and log–log R² from the full ranking on each input (Table 1). |
| `traces` | First disagreements and subsequent choices on Qwen2.5-VL (Section 4.2). Requires `--trace-selection`. |
| `cells.*.selection`, `selection_summary` | Top-k Jaccard overlap, replacement rates and question-level comparisons across all ten settings (Figure 2 and Table 2). |
| `cells.*.means`, `cells.*.benchmarks`, `reversals` | Scores, paired contrasts and reversal counts (Table 3 and Tables 8–11 in Appendix C). |
| `mean_absolute_changes` | Changes from switching mappings or rules (Table 7). Overall values use each model's three-benchmark mean before taking absolute differences. |

ChartQA uses relaxed accuracy and DocVQA uses ANLS. A VQAv2 pair scores one only when both answers are correct. Token selection counts the two images separately. We give each benchmark equal weight and use 10,000 paired resamples of questions or intact pairs (seed 42).

The gap is DPP minus MMR. The interaction is the Midrank gap minus the Min–Max gap. For the ten mean comparisons, a shift is significant when the Bonferroni-adjusted 99.5% interval (`interaction.ci995`) excludes zero. The 30 benchmark comparisons form a separate Bonferroni family. A supported reversal also requires the two pointwise 95% gap intervals to lie on opposite sides of zero.

### Other mappings and rules

Run these commands for each benchmark. Repeat the first with `--calibration rank_power:2`. The main runs supply exponent 1.

```bash
python scripts/eval_image.py --backbone qwen25_vl --dataset chartqa \
  --data-dir ./data --output-dir ./runs/extensions/maps --methods dpp_custom mmr_custom \
  --calibration rank_power:0.5 --keep-ratios 0.125 --paper-query-span

python scripts/eval_image.py --backbone qwen25_vl --dataset chartqa \
  --data-dir ./data --output-dir ./runs/extensions/coverage --methods scope_minmax scope_midrank \
  --keep-ratios 0.125 --paper-query-span

python scripts/analyze_extensions.py --matched ./runs/matched --extensions ./runs/extensions \
  --analyses powers scope --output ./runs/extensions.json
```

The analysis returns paired intervals for the DPP–MMR gaps (Table 4) and the change in SCOPE's lead over each rule (Table 5). SCOPE uses the coverage rule with relevance exponent 1.

### Additional comparisons

- **Baselines (Appendix C.1).** Use separate output directories. For the four layer-2 models, pass `--methods full fastv_last divprune dart cdpruner_l0 agilepruner`. On Qwen2.5-VL, run AgilePruner separately without `--paper-query-span`. For Qwen4 use `--methods full divprune agilepruner`. CDPruner and AgilePruner use the adaptations in Appendix C.1.
- **MMR weights (Appendix D.2).** Use the Qwen2.5-VL mapping command with `--methods mmr_custom`, each of `--calibration minmax` and `--calibration midrank`, and one `--mmr-alpha` per run from `0.09090909090909091, 0.17, 0.25925925925925924, 0.33, 0.4117647058823529, 0.60, 0.80`. The main runs supply top-k (weight 0) and weight 0.5.

### Pruning layers and score sources

Run the following commands in the Qwen2.5-VL environment. Repeat each command for `docvqa` and `vqav2_pairs` using the same model revision and software stack. Use the matched layer-2 results above for the second block of Table 12.

For Table 12, run layers 1, 3 and 4. Each layer supplies both the visual features and the question attention scores.

```bash
for layer in 1 3 4; do
  python scripts/eval_image.py --backbone qwen25_vl --dataset chartqa \
    --data-dir ./data --output-dir ./runs/extensions/qwen25_layers \
    --methods dpp_minmax dpp_midrank mmr_minmax_a50 mmr_midrank_a50 \
    --keep-ratios 0.125 --prune-layer "$layer" --paper-query-span --use-cuda-graph
done
```

For Table 14, each command runs DPP and MMR under both mappings. FastV takes attention from the last prompt token at layer 1 and selects with layer-2 features. HAWK uses the full instruction and weighted head scores before rotary position encoding at layer 0, with layer-0 features. Each source determines its own pruning layer. The standalone `fastv_last` baseline in Table 8 uses top-k selection.

```bash
python scripts/eval_image.py --backbone qwen25_vl --dataset chartqa \
  --data-dir ./data --output-dir ./runs/extensions/sources \
  --keep-ratios 0.125 --score-source fastv --use-cuda-graph

python scripts/eval_image.py --backbone qwen25_vl --dataset chartqa \
  --data-dir ./data --output-dir ./runs/extensions/sources \
  --keep-ratios 0.125 --score-source hawk --use-cuda-graph

python scripts/analyze_extensions.py --matched ./runs/matched --extensions ./runs/extensions \
  --analyses qwen25_layers score_sources --output ./runs/qwen25_ablations.json
```

The summary contains `qwen25_layers` and `score_sources`. You can request either analysis alone. For Table 13, repeat the layer command in the Qwen3-VL environment for layers 3 and 4 with `--backbone qwen3_vl`, a separate directory under `./runs/extensions` and no `--paper-query-span`. Run the analysis with `--analyses layers`. Use `--analyses weights` for the weight sweep.

## Offline checks

Run these CPU tests in the Qwen2.5-VL environment.

```bash
PYTHONPATH=. python tests/test_parity.py
PYTHONPATH=. python tests/test_spacing.py
PYTHONPATH=. python tests/test_traces.py
PYTHONPATH=. python tests/test_extensions.py
PYTHONPATH=. python tests/test_score_sources.py
python tests/test_release_hygiene.py --require-install-check
```

The [MIT license](./LICENSE) covers the code. Model weights and datasets retain their own terms.

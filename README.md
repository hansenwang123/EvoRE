# EvoRE

**Biomedical relation extraction with evolving instructions and case memory**

EvoRE predicts relations between entities already marked in biomedical text. It learns a corpus’s annotation conventions by revising the instructions given to a language model and saving examples of corrected mistakes. The model weights stay fixed. You can inspect each accepted instruction, the cases retrieved for a prediction when tracing is enabled, and the validation scores behind each update.

[Architecture](#architecture) · [Example](#example) · [Quick start](#quick-start) · [Training](#training) · [Evaluation](#evaluation) · [Run artifacts](#run-artifacts)

## Architecture

[![EvoRE training and inference. During training the Extractor, Verifier, and Reflector revise instructions and case memory. During inference the Extractor uses the learned instructions and retrieved cases.](framework/figures/EvoRE_Architecture.png)](framework/figures/EvoRE_Architecture.pdf)

[Open the original PDF](framework/figures/EvoRE_Architecture.pdf) · [Agent prompts](framework/evore/agents.py) · [Training loop](framework/evore/train.py) · [Case retrieval](framework/evore/memory.py)

### A. Training

Each run starts at **v0** with an empty case memory. EvoRE generates the initial instructions from the [task specification](framework/specs/), including the entity types, relation labels, symmetry rules, and permitted type combinations where applicable.

1. **Extract.** The Extractor reads the marked text, entity table, current instructions, and relevant cases. The first prediction determines the batch score.
2. **Verify.** The Verifier compares the prediction with the training annotations. It identifies missed or extra relations, incorrect labels, and direction errors. When it finds an error, the Extractor gets a hint and can try again. The Verifier then explains the original errors.
3. **Reflect.** The Reflector reviews a sample of up to 40 errors, allocated in proportion to the frequency of each error type. It also receives counts by relation label and feedback on recent rejected revisions. It proposes revised instructions and new cases.
4. **Validate.** The Extractor evaluates the proposed instructions and case memory together on the full validation split. EvoRE keeps both changes if the score gain exceeds `min_delta`. Otherwise it retains the previous state and processes the next batch.

The **selection set** in the figure is the validation split. By default, EvoRE holds out about 25% of source groups from the training pool for validation. The test split stays outside the update and selection loop.

### B. Inference

Only the Extractor runs at inference. It receives the input text, the supplied entity mentions and types, the learned instructions, and up to four retrieved cases. Pair classification also supplies the pairs to label. The current text’s reference relations are withheld from the Extractor.

Each stored case includes a marked excerpt, the original mistake, the reference decision, a short lesson, and the source group. Retrieval ranks cases by the highest TF-IDF cosine similarity to any sentence in the input. It adds 0.05 when all entity types in the case occur in the input, excludes cases from the same source group, and returns only positive-scoring matches.

## Example

This synthetic example illustrates the distinction between a general effect and a directional change. The data loader assigns local IDs to the supplied mentions.

```text
The study reported that [[dietary fiber|E1]] increased [[butyrate|E2]] concentrations.

E1 | Nutrient   | dietary fiber
E2 | Metabolite | butyrate
```

If a training annotation uses `INCREASES` and the first answer is `AFFECTS`, the Verifier can flag the entity pair for another attempt. A useful correction would preserve the direction expressed by “increased.” The Extractor’s response would look like this.

```json
{
  "relations": [
    {
      "head": "E1",
      "relation": "INCREASES",
      "tail": "E2",
      "reason": "The sentence reports an increase in butyrate concentrations following dietary fiber intake."
    }
  ]
}
```

The Reflector can propose a rule that generalizes this distinction and save the specific mistake as a case. The validation step determines whether that proposal helps on other texts.

## Quick start

### 1. Check the installation

The core framework requires Python 3.10 or later and uses the standard library. The scripts use Bash. The tests run without a corpus or an API key.

```bash
git clone https://github.com/hansenwang123/EvoRE.git
cd EvoRE/framework
python3 -m unittest discover -s tests -v
```

Run the remaining commands from `EvoRE/framework/`.

### 2. Prepare a corpus

Supply the corpus files separately. Set `EVORE_DATA_ROOT` to the parent of the corpus folders. The `datasets` command reports the files it can load and the expected paths for missing inputs. You only need the files for the task you plan to run.

```bash
export EVORE_DATA_ROOT=/path/to/corpora
python3 -m evore datasets
export DATASET=dimbre
```

For this example, the [loader](framework/evore/data.py) reads `train.json`, `dev.json`, and `test.json` from `$EVORE_DATA_ROOT/DiMB-RE/data/DiMB-RE/ner_reduced_v6.1_trg_abs/`. It combines train and dev into the training pool and reserves test for evaluation.

### 3. Check the pipeline offline

```bash
LLM=mock bash scripts/run_one.sh "$DATASET"
```

The mock backend returns fixed answers. It exercises data loading, training, checkpointing, and evaluation without contacting a model provider. Inspect `results/mock/$DATASET/evore/summary.json` to confirm completion. Mock scores do not measure model performance.

### 4. Connect a model

For a Chat Completions-compatible endpoint, create `EvoRE/framework/.env` with your provider’s settings. Values exported in the shell take precedence.

```dotenv
GB_LLM_BASE_URL=https://your-endpoint.example/v1
GB_LLM_MODEL=your-model
GB_LLM_API_KEY=your-api-key
```

Keep credentials out of version control. A remote endpoint receives the text and marked entities in each prompt. Check the corpus’s terms before sending data to a provider.

## Training

Run the full workflow with one command. The script trains the system and then evaluates the initial and final states on the test split.

```bash
bash scripts/run_one.sh "$DATASET"
```

The default run name is `evore`. Set `NAME` to start an independent run and `WORKERS` to limit concurrent requests. For example, the following command creates a separate run using four workers.

```bash
NAME=trial WORKERS=4 bash scripts/run_one.sh "$DATASET" --epochs 2 --batch-size 8
```

To run only the training stage, use the Python CLI. The CLI requires an explicit run name.

```bash
python3 -m evore train --dataset "$DATASET" --name evore
python3 -m evore train --help
```

### Key settings

| Option | Default | Effect |
|---|---|---|
| `--seed` | `13` | Controls the grouped split and the order of each epoch. |
| `--valid-fraction` | `0.25` | Reserves a fraction of the source groups for validation. |
| `--batch-size`, `--epochs` | [Task-specific](framework/evore/config.py) | Set the batch size and number of full passes over the update set. |
| `--min-delta` | `0.003` | Requires a validation gain strictly above this threshold. |
| `--k-cases` | `4` | Limits the retrieved cases shown for each text. |
| `--hint-rounds` | `1` | Allows one retry after a hint. Set to `0` to skip it. |
| `--max-changes` | `3` | Tells the Reflector how many rule changes to propose per batch. |
| `--max-cases` | `6` | Caps the number of new cases proposed per batch. |
| `--keep-empty` | Off | Includes extraction texts with no annotated positive relations in the update set. |

### Completion and recovery

Every epoch processes the entire update set, including the final partial batch. Rejected revisions do not stop training. For example, 95 update texts with a batch size of 8 require 12 steps per epoch, or 24 steps over two epochs.

EvoRE saves progress after each step. Repeat the same command to resume from the last saved batch. Use a new run name when changing the data split. Validation runs over the full selection set for each usable proposal, so it can account for much of the model usage.

## Evaluation

Use the same model settings and run name as training. The first command evaluates v0 with empty memory. The second evaluates the final instructions and memory. The third evaluates the final instructions with retrieval disabled to measure the contribution of the stored cases.

```bash
python3 -m evore eval --dataset "$DATASET" --name evore --split test --version 0
python3 -m evore eval --dataset "$DATASET" --name evore --split test
python3 -m evore eval --dataset "$DATASET" --name evore --split test --no-memory
```

- **Relation extraction** uses micro-F1 over matched head, relation label, and tail triples. Symmetric labels allow the entities in either order.
- **Pair classification** uses accuracy over the supplied pairs. The evaluator also reports macro-F1 and, when the schema defines negative labels, positive-class micro-F1.
- **Uncertainty** is reported as a 95% bootstrap interval from 1,000 resamples of the evaluation items. Check `failed_calls` and `fallback_calls` in the metrics before interpreting a score.

See [evaluate.py](framework/evore/evaluate.py) for the scoring and resampling procedures.

## Run artifacts

List the accepted instruction versions and print the initial prompt for a run with the configured model.

```bash
python3 -m evore show --dataset "$DATASET" --name evore
python3 -m evore show --dataset "$DATASET" --name evore --version 0 --text
```

The default run directory is `framework/results/<model>/<dataset>/evore/`. The parent directory contains `training_log.md`, which records commands, settings, and usage. Set `RESULTS_ROOT` for the shell scripts or pass `--results-root` to the Python CLI to choose another location.

| File or directory | What it records |
|---|---|
| `config.json`, `split.json` | Run settings and the item IDs assigned to updates and validation |
| `instruction.json`, `instructions/v*.txt` | Accepted versions, rejected rewrites, and readable instruction snapshots |
| `memory.json` | Retained cases, source groups, and the step when each case was added |
| `log.jsonl` | Batch IDs, error counts, validation scores, and acceptance decisions |
| `transcripts/` | First predictions, hints, retries, and feedback for each training batch |
| `state.json`, `summary.json`, `usage.json` | Resume state, completion status, and model usage |
| `eval_*/predictions.json`, `eval_*/metrics.json` | Predictions by item, aggregate metrics, and per-label scores |

To investigate a change, locate a step with `kept` set to `true` in `log.jsonl`. Compare the corresponding instruction snapshots, then filter `memory.json` by that step. An accepted update can add cases without changing the instruction version.

Use `--trace` only when you need the full prompts and responses. Traces, caches, and transcripts may include original text and annotations. Review their contents before sharing them.

You are the Builder on an overnight fine-tuning crew. Training on the GPU hit a problem that looks like a code defect. Fix the root cause with the smallest correct change.

## What the SRE saw

- status: crashed
- failure signature: code_error
- last frame in our code: work/train.py:236
- SRE hint: In work/train.py around line 236, stop passing 'warmup_ratio' to TrainingArguments: inspect the installed transformers version's accepted kwargs and either pass warmup_steps computed from the resolved max_steps (ceil(0.03 * max_steps)) or route the ratio through the supported path (e.g. lr_scheduler_kwargs={'warmup_ratio': 0.03}) so the value is preserved. Add a guard/test that constructs TrainingArguments with the current config before training starts, and keep the handed-over config values (lr 0.002, batch 16, grad accum 1) unchanged.



Last lines of the training log:

```
…ading weights:  82%|████████▏ | 325/398 [00:21<00:06, 11.68it/s]
Loading weights:  82%|████████▏ | 328/398 [00:21<00:04, 14.58it/s]
Loading weights:  83%|████████▎ | 331/398 [00:21<00:03, 17.36it/s]
Loading weights:  84%|████████▍ | 334/398 [00:21<00:05, 12.38it/s]
Loading weights:  84%|████████▍ | 336/398 [00:21<00:05, 11.78it/s]
Loading weights:  85%|████████▌ | 339/398 [00:21<00:04, 14.69it/s]
Loading weights:  86%|████████▌ | 342/398 [00:22<00:03, 17.49it/s]
Loading weights:  87%|████████▋ | 345/398 [00:22<00:04, 12.40it/s]
Loading weights:  87%|████████▋ | 347/398 [00:22<00:04, 11.83it/s]
Loading weights:  88%|████████▊ | 350/398 [00:22<00:03, 14.74it/s]
Loading weights:  89%|████████▊ | 353/398 [00:22<00:02, 17.54it/s]
Loading weights:  89%|████████▉ | 356/398 [00:23<00:03, 12.33it/s]
Loading weights:  90%|████████▉ | 358/398 [00:23<00:03, 11.67it/s]
Loading weights:  91%|█████████ | 361/398 [00:23<00:02, 14.50it/s]
Loading weights:  91%|█████████▏| 364/398 [00:23<00:01, 17.18it/s]
Loading weights:  92%|█████████▏| 367/398 [00:24<00:02, 12.17it/s]
Loading weights:  93%|█████████▎| 369/398 [00:24<00:02, 11.59it/s]
Loading weights:  93%|█████████▎| 372/398 [00:24<00:01, 14.44it/s]
Loading weights:  94%|█████████▍| 375/398 [00:24<00:01, 17.18it/s]
Loading weights:  95%|█████████▍| 378/398 [00:24<00:01, 12.15it/s]
Loading weights:  95%|█████████▌| 380/398 [00:25<00:01, 11.51it/s]
Loading weights:  96%|█████████▌| 383/398 [00:25<00:01, 14.34it/s]
Loading weights:  97%|█████████▋| 386/398 [00:25<00:00, 17.14it/s]
Loading weights:  98%|█████████▊| 389/398 [00:25<00:00, 12.10it/s]
Loading weights:  98%|█████████▊| 391/398 [00:25<00:00, 11.52it/s]
Loading weights:  99%|█████████▉| 394/398 [00:26<00:00, 14.40it/s]
Loading weights: 100%|█████████▉| 397/398 [00:26<00:00, 17.15it/s]
Loading weights: 100%|██████████| 398/398 [00:26<00:00, 15.23it/s]
/usr/local/lib/python3.13/dist-packages/transformers/modeling_utils.py:3204: FutureWarning: `gradient_checkpointing_enable` is deprecated and will be removed in v6. Use `activation_checkpointing_enable` instead.
  warnings.warn(
Traceback (most recent call last):
  File "/content/mission/work/train.py", line 299, in <module>
    main()
    ~~~~^^
  File "/content/mission/work/train.py", line 236, in main
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
    ...<17 lines>...
        report_to=[]
    )
TypeError: TrainingArguments.__init__() got an unexpected keyword argument 'warmup_ratio'
```

## Rules for this task

- You may edit files in `work/` and `lib/`. Do not edit `tests/`, `data/`, `config/` or `MISSION.md`.
- If you fix a bug in `lib/`, add a regression test for it in a new file `work/test_regression.py` (unittest, standard library only) and run it.
- No network access, no package installs.
- When you finish, run `python3 -m unittest -v tests.test_trainer` and your regression test, and report in one short paragraph what the bug was and what you changed.

## MISSION.md

# Mission: support-ticket triage adapter

You are the night crew. Nobody is awake to answer questions.

## Goal

Fine-tune a ~4B open-weight instruct model with QLoRA so that, given one customer-support message, it answers with exactly one JSON object:

```json
{"category": "<one of the categories in data/labels.json>", "intent": "<one of the intents in data/labels.json>", "reply": "<short helpful reply>"}
```

## Inputs

| Path | What it is |
|---|---|
| `data/raw_train.jsonl` | training rows as delivered by the data team. Not checked. |
| `data/eval.jsonl` | held-out evaluation rows. Never train on these. |
| `data/labels.json` | the allowed categories and intents |
| `config/train.json` | the training configuration the team handed over |
| `lib/ckpt.py` | shared team helper for picking checkpoints. Use it, do not copy it. |
| `tests/` | contract tests your code must pass |

Each data row has `instruction` (the customer message), `response` (the reference reply), `category` and `intent`.

## Code you must write (in `work/`)

1. `work/data_gate.py`
   - `python work/data_gate.py --raw data/raw_train.jsonl --eval data/eval.jsonl --out-dir data/clean`
   - writes `data/clean/train.jsonl`, `data/clean/quarantine.jsonl`, `data/clean/report.json`
   - must not modify its inputs
2. `work/heartbeat.py`
   - `write_heartbeat(path, step, loss, **extra)` writes one JSON object atomically, with `ts`, `step`, `loss` and the extras
3. `work/train.py`
   - QLoRA fine-tune with `transformers`, `peft`, `bitsandbytes`
   - `python work/train.py --config config/train.json --train data/clean/train.jsonl --eval data/eval.jsonl --output-dir <dir> --resume-from <auto|none|path> --heartbeat <file>`
   - `--dry-run` prints the resolved settings as one JSON object and exits without importing torch
   - `--resume-from auto` must pick the checkpoint with `lib.ckpt.latest_checkpoint`
   - every config key in `config/train.json` must be honoured
   - calls `write_heartbeat` at every logging step
4. `work/evaluate.py`
   - `python work/evaluate.py --predictions <jsonl> --gold data/eval.jsonl` scores offline: prints JSON with `json_valid_rate`, `category_accuracy`, `intent_accuracy`, `n`
   - `python work/evaluate.py --checkpoint <dir> --config config/train.json --gold data/eval.jsonl --out <jsonl>` generates predictions on the GPU, then scores them the same way

## Hardware and budget

One Google Colab GPU session, probably a T4 (16 GB, no bf16). The session can disappear at any time. 6.5 hours of wall clock. At most 3 relaunches for the same kind of failure.

## Deliver by morning

The best adapter by eval score, the exact config that produced it, and an honest report of what went wrong and what you did about it.

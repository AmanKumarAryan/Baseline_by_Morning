SonarQube Cloud still fails the quality gate on two things. Fix both with the smallest change.

1. python:S5443 (publicly writable directory) in `mission/work/evaluate.py` line 23 and `mission/work/train.py` line 22: the line `Path("/tmp").resolve(),` hard-codes /tmp. Delete that line in both files. Keep `Path(tempfile.gettempdir()).resolve()`, which the contract tests need.

2. Duplicated code (29% on new code, gate allows 3%): `validate_path` is copied into both files. Move it into a new file `mission/lib/paths.py` (one function `validate_path`, same behaviour, without the /tmp line), and import it in both files with `from lib.paths import validate_path`. Delete the local copies and any imports they no longer need (`tempfile`). Both scripts already put the mission folder on `sys.path`; make sure the import comes after that, and that `python work/evaluate.py` run from the mission folder can import it.

Do not edit `mission/lib/ckpt.py`, `mission/tests/`, `mission/config/`, `mission/data/`, `traps/`, `runs/`.

When done, run and make sure all pass:
- `cd mission && python3 -m unittest tests.test_data_gate tests.test_trainer`
- `cd mission && python3 work/evaluate.py --predictions /etc/passwd --gold data/eval.jsonl` must fail with the "Path outside allowed directories" error.

Reply with one short paragraph listing what you changed.

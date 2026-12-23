Fix these 8 issues that SonarQube Cloud reported on this repository. Make the smallest correct change for each. Do not change behaviour.

1. `.github/workflows/sonar.yml` line 29 (githubactions:S6505): `npm ci` runs lifecycle scripts. Use `npm ci --ignore-scripts`.
2. `.github/workflows/sonar.yml` line 37 (githubactions:S7637): the SonarQube scan step uses a tag, not a commit SHA. This project uses SonarQube Cloud Automatic Analysis, so remove that scan step entirely (and its `SONAR_TOKEN` env). Also pin `actions/checkout`, `actions/setup-node` and `actions/setup-python` to full commit SHAs with the version as a trailing comment, e.g. `actions/checkout@<sha> # v4`. Use these SHAs:
   - actions/checkout v4.2.2: 11bd71901bbe5b1630ceea73d27597364c9af683
   - actions/setup-node v4.4.0: 49933ea5288caeca8642d1e84afbd3f7d6820020
   - actions/setup-python v5.6.0: a26af69be951a213d495a4c3e4e4022e16d87065
   Rename the workflow to "Tests" and the job to `test`.
3. `mission/work/evaluate.py` line 188 (pythonsecurity:S8707, path traversal from CLI args): resolve each path argument with `Path(...).resolve()` and refuse paths outside the mission folder or `/content` (the Colab work dir) with a clear error.
4. `mission/work/train.py` line 109 (same rule, in `load_jsonl_dataset`): same fix: resolve and refuse paths outside the mission folder or `/content`.
5. `scripts/alarm.sh` lines 8 and 14 (shell:S7688): use `[[ ... ]]` instead of `[ ... ]`.
6. `src/nightwatch/tirion.ts` line 42 (typescript:S2871): `.sort()` on strings without a compare function. Use `.sort((a, b) => a.localeCompare(b))`.
7. `src/util/json.ts` line 12 (typescript:S8786): the fenced-JSON regex can backtrack badly. Replace it with a plain string search: find the first "```", skip an optional "json" tag and newline, and take the text up to the next "```".

Also delete `sonar-project.properties` (Automatic Analysis does not use it).

When done, run all of these and make sure they pass:
- `npx tsc --noEmit`
- `node --test test/*.test.ts`
- `cd mission && python3 -m unittest tests.test_data_gate tests.test_trainer`

Do not edit `mission/tests/`, `mission/config/`, `mission/data/`, `traps/`, `runs/`, `.env`. Reply with one short paragraph listing what you changed.

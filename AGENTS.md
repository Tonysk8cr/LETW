# AGENTS.md

Rules for AI assistants working on LEALE, which trains a Keras LSTM to recognize LESCO signs from video.
`README.md` covers setup, the menu workflow, workspace configuration and the file layout.

## Language

- Code, comments, docstrings, tests and commit messages: English.
- Everything the app shows the user (menus, prompts, errors): Spanish.
- Replies to the contributor: the language they write in.

## Project rules

- **Sign videos are personal data.** Videos, `MP_Data/`, models, logs and `workspace/` stay on the contributor's machine. Keep them out of git, issues, PRs and external services, and never use `git add -f` on them.
- **Training and live detection see the same input.** A change to how frames or keypoints are read, oriented, normalized or ordered applies to both `DataExtraction.py` and `RealtimePrediction.py`. Frames are not mirrored anywhere; mirroring as augmentation belongs to issue 32, so leave it alone until that issue is being worked on.
- **A model and its `.labels.json` are a pair.** They are saved and loaded together. Live detection takes the signs, their order, the frame count and the keypoint size from that file, not from the sign list in `App.py`.
- **Every path comes from the workspace.** `App.py` resolves the paths and passes them down, so the app behaves the same from any start folder.
- **Keras stays backend-neutral.** Import from `keras`, never from `tensorflow`: the same code must run on TensorFlow, PyTorch and JAX.
- **Say when data or models become outdated.** If a change alters the keypoints, tell the contributor to extract again (option 3), then retrain and save (option 6). If it only alters the model or the training, retraining is enough.

## Workflow

1. **One issue, one branch, one PR.** Branch from an up-to-date `main` and open the PR against `main`. Before editing, check that the current branch belongs to the issue.
2. **Read the whole issue first**, including its acceptance criteria and any issue it refers to. Work that belongs to another issue stays there; mention it instead of doing it.
3. **Make the smallest change that meets the criteria.** Check every caller of what you change, and remove code your change leaves unused. Ask before adding a dependency, an option or a feature the issue does not request.
4. **Add the test and run the checks** as described in [Tests](#tests).
5. **Update both `README.md` and `README.es.md`** when usage, configuration or commands change. Give commands for Windows (PowerShell) and for macOS/Linux when they differ: `env VAR=value command` does not work on Windows.
6. **Report the result:** each acceptance criterion and whether it is met, the checks you ran, and what you did not test. Name the webcam, real videos and real training explicitly if they were not tried.
7. **Commit, push or open a PR only when the contributor asks for it, and only if every local check passes.** Being asked once covers that one time. If a check fails, show the failure and stop.

Mark a deliberate shortcut in the code with its limit and when to revisit it:

```python
# shortcut: <the limit>, <when to upgrade>
```

## Tests

Every issue, feature or bug fix includes at least one automated test. Only changes to documentation or comments are exempt.

1. **Write the test first**, in `tests/test_issue<number>.py`, or in the existing file that already covers that behavior. Use `unittest`.
2. **Run it and see it fail for the expected reason**: the bug or the missing feature, not an import error or a typo.
3. **Make the change** and see the test pass.
4. **Run the full suite.** It must end in `OK`:
   ```
   uv run python -m unittest discover -s tests
   ```
5. **Run the lint hooks on every file you changed**, and repeat until they pass, because they rewrite files. Rerun step 4 if they changed any code:
   ```
   uv run pre-commit run --files <changed files>
   ```
   Use this instead of `uv run ruff`: the hook pins a different Ruff version, with different results.

What a test must look like:

- It runs without a webcam, a window, real videos, a network connection or a MediaPipe model. Replace `cv2` and `MediapipeHolistic` with stubs through `patch.dict(sys.modules, ...)`, as `tests/test_data_extraction.py` does.
- It writes only inside a `tempfile.TemporaryDirectory()`, never in `workspace/`.
- It checks behavior the issue describes (files written, values returned, messages shown), including the failure cases.
- It loads real Keras at most once per process, because TensorFlow crashes when initialized twice. Prefer the stubs in `tests/test_issue20.py`.

When an existing test fails, fix the code. Change that test only if the issue changes the behavior it checks, and say so in the report. Never skip, delete or loosen a test to make the suite pass.

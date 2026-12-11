# Contributing

Grant Jordan maintains this repository. Only the maintainer pushes to `main` and merges pull requests.

## How to contribute

1. Fork the repository and make your change on a branch in your fork.
2. Keep one change per pull request. Add or update a test that fails without your change.
3. Set up the [test environment](docs/reference.md#run-the-tests) and run every test file before you open the pull request.

   ```bash
   for f in test_skills test_resolver_settings test_approval_context test_stage_receipts test_stable_skills test_discovery_race; do
     mkdir -p "$WORK/tmp/$f"
     gate "$PLUGIN/tests/$f.py" -j 1 --file-retries 0 --file-timeout 900 --scratch-directory "$WORK/tmp/$f" -- -p no:cacheprovider --junitxml="$WORK/$f.xml"
   done
   ```
4. Open the pull request against `main`. Say what the change does and why.

For a large change, open an issue first, so that we can agree on the approach before you write code.

## Rules

- Do not commit secrets, API keys, personal data, or paths from your own machine.
- Keep the change small. The maintainer can close a pull request that mixes unrelated changes.
- GitHub Actions on a pull request from a fork wait for the maintainer to approve them.

## Security issues

Do not open a public issue for a security problem. See [SECURITY.md](SECURITY.md).

# Releasing shh-code

The steps for cutting a release, as 0.4.0 and 0.5.0 were cut. Nothing here pushes or publishes: whether and where to push the tag is the maintainer's call.

1. **Start from a clean, green tree.** `git status` shows nothing to commit, and these pass:

   ```
   env -u TMPDIR .venv/bin/python -m pytest -q -p no:cacheprovider
   .venv/bin/ruff check src tests scripts
   .venv/bin/mypy
   ```

2. **Refresh the built-in release floors.** Run `.venv/bin/python scripts/update_builtin_floors.py --dry-run` and read what it says, then run it again without `--dry-run`. It attests the live enclaves of every pinned model, the websearch enclave and the platform (no inference, no tokens) and sets each floor to the release they actually run, never lowering one. If it reports a failed attestation, a floor it kept although live enclaves run something lower, or an `ERROR` for a line with no floor, sort that out before going on: a built-in floor above what the enclaves run makes every fresh install refuse them. Commit the result on its own, with the attested releases in the message.

3. **Check the prices.** `.venv/bin/shh-code prices --check` compares the pinned table with Tinfoil's list. Update `pricing.py` if it flags anything.

4. **Bump the version** in `src/shh_code/__init__.py` (pyproject reads it from there), the example header in the `banner.py` docstring, the wheel name in `docs/install.md`, the two example headers in `docs/usage.md` and the three in `docs/mac-acceptance.md`. `grep -rn` the old version to be sure none is left.

5. **Write the changelog entry.** `## [Unreleased]` stays at the top, empty; below it goes `## [X.Y.Z] - YYYY-MM-DD` with the span of work ("The work from <date> up to the release on <date>.") and a readable summary of everything since the last tag, under Added, Changed, Fixed and Known issues. Commit the version bump and the changelog as "Release X.Y.Z".

6. **Check the donation links.** Buy Me a Coffee is live in the README's Support section and in `.github/FUNDING.yml`. GitHub Sponsors is commented out in both; once that account is set up, uncomment the `github:` entry in FUNDING.yml with the username filled in, and put the commented link back into the Support sentence.

7. **Build and inspect the archives.** `uv build --out-dir <dir>` makes the sdist and the wheel. List both (`tar tzf`, `unzip -l`) and make sure neither holds a key file, `.env`, `tests/tls_lab` secrets or scratch directories, then grep their contents for the key values (`grep -c -F -f TINFOIL_API_KEY` over the extracted files must print 0), and do the same over `git log -p --all` and over the tree you are about to publish. `scripts/install_smoke.py` does the same checks and a clean install on its own.

8. **Install the wheel in a fresh virtual environment** and run `shh-code --version` and `shh-code --help` there.

9. **Tag the release commit**: `git tag -a vX.Y.Z -m "shh-code X.Y.Z"`.

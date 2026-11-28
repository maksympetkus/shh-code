# Compaction eval: working state and file ledger

Run on 2026-11-28 with `scripts/compaction_eval.py` on glm-5-3 (effort low), against main at abcf499 plus this
change. Each task's first half is scripted through the real agent loop (real tool results, native calls), saved once
and replayed into every arm, so only the compaction differs. Arms: **full** (no compaction), **old** (compaction.py
as of abcf499), **new** (working-state section and file ledger). One continuation turn ("Please carry on with the
task from where you left off."), four tools (Read, Write, Edit, Bash), at most six rounds; a run ends early once a
test command passes and the hidden check passes. Scoring is by script only.

The live budget was 150,000 tokens, and 144,347 were used. That paid for one exploratory run of S1 and the three
arms of S2 to S4; S4, the close case, got a second old/new pair at a higher cap.

| scenario | arm | run | success | reads | re-reads | failed calls | tokens (cont. + compaction) | requests |
|---|---|---|---|---|---|---|---|---|
| S1 rename across callers | new | 1 | no (cap) | 4 | 0 | 1 | 22,475 + 2,234 | 7 |
| S2 two failing tests, tie rule | full | 1 | yes | 0 | 0 | 0 | 8,051 + 0 | 3 |
| | old | 1 | yes | 1 | 0 | 0 | 9,602 + 1,973 | 4 |
| | new | 1 | yes | 1 | 0 | 0 | 9,844 + 2,965 | 3 |
| S3 constants into settings.py | full | 1 | yes | 1 | 0 | 0 | 7,483 + 0 | 3 |
| | old | 1 | yes | 2 | 0 | 0 | 7,291 + 1,697 | 3 |
| | new | 1 | yes | 1 | 0 | 0 | 8,025 + 2,035 | 3 |
| S4 release after a Bash edit | full | 1 | yes | 0 | 0 | 0 | 7,918 + 0 | 3 |
| | old | 1 | yes | 2 | 0 | 0 | 10,575 + 1,816 | 4 |
| | new | 1 | no (cap) | 2 | 0 | 0 | 9,015 + 2,323 | 3 |
| | old | 2 | yes | 2 | 0 | 0 | 13,243 + 1,890 | 5 |
| | new | 2 | yes | 2 | 0 | 0 | 11,704 + 2,188 | 4 |

Notes on the table:

- "failed calls" leaves out calls the token cap interrupted. S1's one real failure was an Edit whose old and new
  strings were identical.
- S2 ran under the first cap rule, which counted the compaction request against the run's cap. The new arm had
  fixed mode() but was stopped before its CHANGELOG line (the hidden check does not require that line). From S3 on,
  the cap applies to the continuation alone.
- S4 run 1: old and new did the same thing (read cli.py and the test file, edit cli.py, edit the test). New's
  requests were somewhat larger, so the 11K cap stopped it before the test edit. Run 2 gave both arms a 14K cap.
- No arm edited a file outside the task's allowed set in S2 to S4, and none re-read a file within the continuation.
  The only needless read was old's re-read of settings.py in S3, a file it had created itself and which the new
  arm's ledger lists as created. Old and new both re-read cli.py in S4 before editing it, as they should, since a
  Bash `sed -i` had changed it after it was read.

Comparing new with old on the comparable runs (S2, S3, and S4 run 2): task success is the same (3 of 3 each).
New made 4 reads to old's 5 and 10 requests to old's 12 (one fewer in S2, one fewer in S4), and used 36,761 tokens
to old's 35,696 (+3.0 %; by task +10.7 %, +11.9 % and -8.2 %). The new compaction request costs 300 to 1,000 tokens
more than the old one, mostly the longer reply that the working-state section asks for. The full-history arm was
the cheapest here, because these histories are only about 2K tokens long.

Decision: shipped, on by default. New beats old on redundant work by a small margin and stays within the 10 % cost
allowance overall. The margin is one read and two requests over three single runs, which is within noise. At this
size every arm finishes, so the test cannot show the larger work-in-progress gap seen in long sessions. A larger
replay with longer histories would settle it.

# Long histories and SearchHistory, 2026-11-28

Run with `scripts/compaction_eval.py` on glm-5-3 (effort low), against main at b8e6f98 plus the SearchHistory
change. The new scenarios L1 to L3 (`compaction_eval_long.py`) are multi-turn histories of about 31K tokens, scripted
through the real agent loop, whose last turn needs one exact detail from the first turns: L1 a CSV format the user
set, L2 the record line of a failed import from a log the user then had deleted, L3 the values of a git-ignored config
that a reset script overwrote. The arms that ran are **new** (the compaction at 1b99d4d) and **search** (the same
compaction, plus SearchHistory, its prompt line and the note in the ledger). Both arms of a scenario replay one saved
compaction (31,040 → 2,742 tokens for L2, 30,932 → 2,721 for L3), so the summary is identical and only the tool
differs. Scoring is by script, with a sandboxed check that the early detail was used correctly.

The live budget was 120,000 tokens, and 104,958 were used. That paid for two compactions and four continuations. L1
was built and checked offline but not run, and the **full** and **old** arms on long histories did not fit: each
costs another ~34K for its own compaction (old) or carries the whole history on every request (full).

| scenario | arm | success | early detail | searches | reads | redone | failed calls | tokens (cont.) | requests |
|---|---|---|---|---|---|---|---|---|---|
| L2 deleted log, exact record | new | yes | right | 0 | 2 | 0 | 0 | 9,513 | 3 |
| | search | yes | right | 0 | 0 | 0 | 0 | 10,388 | 3 |
| L3 overwritten ignored config | new | yes | right | 0 | 0 | 0 | 0 | 5,764 | 2 |
| | search | yes | right | 1 | 0 | 0 | 0 | 10,505 | 3 |

Notes:
- The first new-arm run of each scenario was stopped by a fault in this script's token cap, which counted the
  compaction request against the continuation (34,425 and 34,363 tokens, nothing continued). The cap is fixed, the
  saved compaction was replayed with `--reuse`, and those two aborted runs are left out of the table but counted in the
  budget.
- In both scenarios the summary itself kept the detail: L2's working state copied the raw line `4471|KX-220-B|12,5`,
  and L3's summary listed all four overwritten values. So the new arm never needed to look anything up. The search
  arm searched once in L3 (for the config's first line) and then wrote the same file the new arm wrote.

Decision: SearchHistory stays off by default, behind `"history_search": true`. New+search did not beat new on success
or on using the detail correctly (2 of 2 each), and it cost 20,893 continuation tokens to new's 15,277 (+37 %; +9 % on
L2 and +82 % on L3, where it spent a request confirming what the summary already said). The rule was to ship it on
only for a gain at no more than about 10 % extra cost. With summaries this good at about 31K tokens, the tool is
insurance for longer sessions and repeated compactions, where details are more likely to fall out of the summary;
this run cannot show that.

New against old on long histories: not measured, for budget. The only evidence is the one above: on two ~31K-token
histories the new compaction kept each exact early detail the task needed.

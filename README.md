# Memory Systems Challenge: Beat the Baselines on memeval

[![make.fun · u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7?utm_source=github&utm_medium=readme&utm_campaign=u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/hyrenk722/memory-systems-01-entry/rank.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)
[![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/hyrenk722/memory-systems-01-entry/reward.svg)](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7?utm_source=github&utm_medium=readme&utm_campaign=u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7)

Entry for the make.fun competition "Memory Systems Challenge: Beat the Baselines on memeval": rank up to 10 eligible evidence ids for the query, or [] when no eligible event supports it
`main.py` writes the entry to `/output/entry.txt` (or
`$MAKEFUN_OUTPUT_DIR/entry.txt`), validating the gate first, then reading
the file back to verify the written bytes match.

> Eligibility-filtered BM25 memory retrieval with fuzzy alias matching

Why this entry: It wins by enforcing the gold eligibility rule exactly (owner, scope, pinned, superseded, resolved, open-question) before ranking, so no slot is wasted on never-gold events; BM25 over content plus triple-weighted canonical names and double-weighted aliases, with prefix and one-edit fuzzy matching for typos, a city-gazetteer boost for where-do-I-live questions, and a score floor that returns [] on empty-evidence cases instead of guessing.

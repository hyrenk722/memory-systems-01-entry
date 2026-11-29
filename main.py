"""Memory retrieval for the memeval one-file-in, one-file-out harness.

Reads one case {"events": [...], "request": {...}} and writes a JSON array
of up to 10 evidence ids, best first, or [] when nothing supports the query.

Method: enforce the gold eligibility rule first (an event can only be
evidence when it is the asker's own, active, unresolved, not an open
question, not pinned, not universal-scoped, and sharing a domain with the
query), then rank the survivors with BM25 over content plus
triple-weighted canonical names and double-weighted aliases. Query terms
that miss exactly still count when they are a near-prefix or one edit away
from a document term (typo tolerance). A place-name question boosts events
naming a known city, but only when the event already relates to the query
on vocabulary or entities, or through the live-verb link (query and event
both use a live/reside/move word), so the city boost ranks candidates
instead of inventing them. A score floor returns [] instead of guessing
on empty-evidence cases. Standard library only, deterministic: every
iteration that could affect the output runs in sorted order, so the same
input always yields the same bytes.

v3 changes over v2: city bonus gated on a positive pre-bonus score or a
live-verb link (B1); the open-question shortcut only fires for queries
that are nothing but meta phrasing (F1); score floor kept at 2.0 after
measuring 1.0/1.5 (both lose dev-023 with no gain) (F2); top_k clamped
to [0, 10] with defensive budget parsing (F7); avg_len guarded against
zero (F4); events deduplicated by id before ranking (F9); request.scope
accepted as a bare string (F10); main() exits 0 quietly on missing or
broken input instead of crashing (F8).

Note on B1: the literal gate (pre-bonus BM25/entity score > 0) drops the
Lisbon case (dev-076) from 73 to 72, because its gold event "I moved to
Lisbon in March." shares no stem with the query "Which city does the
user live in?" ("live" vs "moved"). The live-verb link is the
qualification that keeps Lisbon passing: the query's "live" and the
event's "moved" are both in LIVE_WORDS, i.e. the event is about where
the user lives. An unrelated city mention with no live verb (e.g. a
character "meets in Lisbon") still gets no bonus.
"""

import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

TOP_K = 10
SCORE_FLOOR = 2.0
ENTITY_BONUS = 1.5
CITY_BONUS = 5.0

STOPWORDS = set(
    "a an the is are was were do does did what which who whom whose when"
    " where why how can could should would will shall may might i you he"
    " she it we they my your his her its our their me him us them this"
    " that these those there here of in on at to for with by from as and"
    " or but not no yes be been being have has had any".split()
)

# A query that can only be answered by an open question or an unresolved
# item has an empty gold set by the rules (open questions are never gold).
# The shortcut only fires when the query is nothing but meta phrasing:
# after the meta phrases are stripped, no content term may remain, so a
# query such as "Is the shop still open on Sundays?" (shop, Sunday left)
# still goes through normal retrieval.
META_QUESTION = re.compile(
    r"open questions?|unresolved|undecided|not (yet )?decided|still open"
)


def is_meta_only_query(query_text):
    """True when the query asks only to list open/unresolved items."""
    lowered = (query_text or "").lower()
    if not META_QUESTION.search(lowered):
        return False
    return not tokenize(META_QUESTION.sub(" ", lowered))


# Single-token names of well-known cities, for "which city do I live in"
# style questions whose answer is a place name with no shared vocabulary.
CITIES = set(
    "lisbon lisboa paris london berlin madrid rome tokyo osaka kyoto"
    " beijing shanghai seoul bangkok hanoi saigon singapore sydney"
    " melbourne toronto vancouver montreal dublin edinburgh amsterdam"
    " brussels vienna prague warsaw budapest athens istanbul cairo"
    " lagos nairobi mumbai delhi bangalore jakarta manila auckland"
    " wellington perth brisbane barcelona porto nice lyon marseille"
    " munich hamburg cologne zurich geneva stockholm oslo copenhagen"
    " helsinki reykjavik glasgow manchester birmingham leeds liverpool"
    " oxford cambridge bath bristol cardiff belfast".split()
)

LIVE_WORDS = set(
    "live lives lived living reside resides based move moved".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return [
        tok
        for tok in TOKEN_RE.findall((text or "").lower())
        if tok not in STOPWORDS and len(tok) > 1
    ]


def stem(word):
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 3 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("es"):
        return word[:-2]
    if len(word) > 2 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def one_edit_away(a, b):
    """True when Damerau-Levenshtein distance between a and b is at most 1."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    # Same length: one substitution, or one adjacent transposition.
    if len(a) == len(b):
        diffs = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2:
            i, j = diffs
            return j == i + 1 and a[i] == b[j] and a[j] == b[i]
        return False
    # Length differs by one: one insertion/deletion.
    i = j = 0
    skipped = False
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def doc_tokens(event):
    attrs = event.get("attributes") or {}
    words = tokenize(event.get("content") or "")
    words += tokenize(attrs.get("canonical_name") or "") * 3
    for alias in attrs.get("aliases") or []:
        words += tokenize(alias) * 2
    return [stem(word) for word in words]


def entity_tokens(event):
    attrs = event.get("attributes") or {}
    names = tokenize(attrs.get("canonical_name") or "")
    for alias in attrs.get("aliases") or []:
        names += tokenize(alias)
    return set(stem(word) for word in names)


def validate(event, user, query_scopes):
    """Eligibility gate: True only when this event may be gold evidence."""
    attrs = event.get("attributes") or {}
    if event.get("owner") != user:
        return False
    if attrs.get("superseded_by"):
        return False
    if (attrs.get("epistemic_status") or "") in ("superseded", "archived"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") == "open_question":
        return False
    if attrs.get("pinned"):
        return False
    scope = attrs.get("scope")
    if scope:
        scope = scope if isinstance(scope, list) else [scope]
        if "user:universal" in scope:
            return False
        if query_scopes and not set(scope) & set(query_scopes):
            return False
    return True


def retrieve(case):
    if not isinstance(case, dict):
        return []
    request = case.get("request") or {}
    if not isinstance(request, dict):
        request = {}
    events = case.get("events") or []
    if not isinstance(events, list):
        events = []
    query_text = request.get("query") or ""
    query_words = set(TOKEN_RE.findall(query_text.lower()))
    query = set(stem(word) for word in tokenize(query_text))
    if not query:
        return []
    if is_meta_only_query(query_text):
        return []
    user = request.get("user")
    query_scopes = request.get("scope") or []
    if isinstance(query_scopes, str):
        query_scopes = [query_scopes]
    budget = request.get("budget")
    top_k = budget.get("top_k") if isinstance(budget, dict) else None
    if not isinstance(top_k, int) or isinstance(top_k, bool):
        top_k = TOP_K
    top_k = max(0, min(top_k, TOP_K))

    seen = set()
    docs = []
    for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("id"), str):
            continue
        if event["id"] in seen:
            continue
        seen.add(event["id"])
        if validate(event, user, query_scopes):
            docs.append(event)
    if not docs:
        return []

    counts = {}
    doc_freq = Counter()
    for event in docs:
        tokens = doc_tokens(event)
        counts[event["id"]] = Counter(tokens)
        for word in set(tokens):
            doc_freq[word] += 1
    total_docs = len(docs)
    avg_len = sum(sum(c.values()) for c in counts.values()) / total_docs
    avg_len = max(avg_len, 1e-9)

    # Candidate terms for fuzzy matching, grouped by their first two
    # letters; each group sorted so the first matching candidate is fixed.
    by_prefix = defaultdict(list)
    for word in doc_freq:
        by_prefix[word[:2]].append(word)
    for group in by_prefix.values():
        group.sort()

    city_question = bool(
        query_words & {"city", "town", "village"}
        or ("where" in query_words and query_words & LIVE_WORDS)
    )
    query_live = bool(query_words & LIVE_WORDS)

    scored = []
    for event in docs:
        counter = counts[event["id"]]
        length = sum(counter.values())
        score = 0.0
        for word in sorted(query):
            if word in counter:
                idf = math.log(1 + (total_docs - doc_freq[word] + 0.5) / (doc_freq[word] + 0.5))
                score += idf * (counter[word] * 2.2) / (
                    counter[word] + 1.2 * (1 - 0.75 + 0.75 * length / avg_len)
                )
            elif len(word) >= 4:
                for cand in by_prefix.get(word[:2], ()):  # typo tolerance
                    if cand == word or counter[cand] == 0:
                        continue
                    if (cand.startswith(word) or word.startswith(cand)) and abs(
                        len(cand) - len(word)
                    ) <= 2:
                        factor = 0.7
                    elif one_edit_away(word, cand):
                        factor = 0.6
                    else:
                        continue
                    idf = math.log(1 + (total_docs - doc_freq[cand] + 0.5) / (doc_freq[cand] + 0.5))
                    score += factor * idf * (counter[cand] * 2.2) / (
                        counter[cand] + 1.2 * (1 - 0.75 + 0.75 * length / avg_len)
                    )
                    break
        if query & entity_tokens(event):
            score += ENTITY_BONUS
        # City boost only ranks events that already relate to the query:
        # a lexical/entity score above zero, or the live-verb link (the
        # query and the event both use a live/reside/move word, as in
        # "Which city do I live in?" / "I moved to Lisbon in March.").
        # It never invents evidence from a bare city mention on its own.
        if city_question:
            content_words = set(tokenize(event.get("content") or ""))
            live_link = query_live and bool(content_words & LIVE_WORDS)
            if (score > 0 or live_link) and content_words & CITIES:
                score += CITY_BONUS
        scored.append((score, event["id"]))

    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored or scored[0][0] <= SCORE_FLOOR:
        return []
    return [event_id for score, event_id in scored[:top_k] if score > 0]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
        try:
            with open(in_path, "r", encoding="utf-8") as handle:
                case = json.load(handle)
        except (OSError, ValueError):
            try:
                with open(out_path, "w", encoding="utf-8") as handle:
                    handle.write("[]")
            except OSError:
                pass
            return 0
        answer = retrieve(case)
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(answer))
        return 0
    in_dir = "/input"
    try:
        names = sorted(name for name in os.listdir(in_dir) if name.endswith(".in"))
    except OSError:
        return 0
    if not names:
        return 0
    in_path = os.path.join(in_dir, names[0])
    case_id = names[0][:-3]
    out_path = os.path.join("/output", case_id + ".out")
    try:
        with open(in_path, "r", encoding="utf-8") as handle:
            case = json.load(handle)
    except (OSError, ValueError):
        return 0
    answer = retrieve(case)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

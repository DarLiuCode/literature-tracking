# litpipe

A local literature-tracking pipeline on top of Zotero. Once a day it:

1. builds a profile of each research area from the papers already in the matching Zotero collection,
2. fetches new papers from **arXiv** and **OpenAlex** (OpenAlex is what catches RA-L, T-RO, ICRA… papers that never hit arXiv),
3. drops anything already in your library, in the trash, or surfaced before,
4. ranks the rest by similarity to the area profile using a local embedding model (no network calls for ranking),
5. writes the best candidates into `Inbox/<area>` collections in Zotero, tagged for triage.

Zotero is the single source of truth. Moving a paper from `Inbox/<area>` into the real collection makes it part of the profile on the next run, so ranking improves as you triage. The only extra state is one SQLite file (`state.db`).

---

## Quick start (clone → scheduled daily run)

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo> litpipe && cd litpipe
```

```bash
uv sync
```

The first `uv sync` downloads PyTorch, which is large. The embedding model (~130 MB) is downloaded on the first run and then cached by Hugging Face.

```bash
uv run litpipe init
```

This creates `config.yaml` and `.env` from templates. Fill in `.env` (see [Credentials](#credentials)), then run `uv run litpipe init` again. It checks the Zotero key and tells you whether it has write access.

```bash
uv run litpipe collections
```

Copy the exact collection names (or paths like `Robotics/NMPC`) into the `collection:` fields of `config.yaml`, and edit the areas.

```bash
uv run litpipe run --dry-run
```

This fetches and ranks, prints a table per area, and writes nothing. Rows below the threshold are dimmed. Set `ranking.threshold` from what you see (see [Tuning](#tuning-the-threshold)).

```bash
uv run litpipe run && uv run litpipe digest
```

The first real run. Then [schedule it](#scheduling).

## Credentials

All secrets live in `.env`, which is git-ignored. `.env.example` lists every variable.

| Variable | Required | What it is |
|---|---|---|
| `ZOTERO_LIBRARY_ID` | yes | Personal library: your **userID**, the number shown as "Your userID for use in API calls" at <https://www.zotero.org/settings/keys>. Group library: the number in the group's URL (`zotero.org/groups/<ID>/...`). |
| `ZOTERO_API_KEY` | yes | Create it at <https://www.zotero.org/settings/keys/new>. For a personal library, tick **Allow library access** *and* **Allow write access** (notes access is needed only if you enable LLM notes). For a group, set the group's permission to **Read/Write**. |
| `ZOTERO_LIBRARY_TYPE` | no | `user` (default) or `group`. |
| `OPENALEX_MAILTO` | recommended | Your e-mail address, sent as `mailto=` so OpenAlex can contact you about problems. |
| `OPENALEX_API_KEY` | recommended | A free key from <https://openalex.org/settings/api>. Without it OpenAlex shares a small daily budget per IP and **does not allow paging**, so each keyword query returns at most 200 results. |
| `ANTHROPIC_API_KEY` | only if `llm.enabled` | Used for the optional one-sentence relevance note. |

## Configuration (`config.yaml`)

`config.example.yaml` is the reference copy. Unknown keys are rejected, so typos fail loudly.

```yaml
zotero:
  inbox_collection: "Inbox"        # top-level; one subcollection per area is created automatically
embedding:
  model: "BAAI/bge-small-en-v1.5"
  recency_half_life_days: 365
  batch_size: 32
ranking:
  top_k: 5
  keyword_boost: 0.05
  keyword_boost_cap: 0.15
  threshold: 0.55
  max_per_area_per_run: 25
llm:
  enabled: false
  model: "claude-sonnet-5-5"
  max_tokens: 1024
sources:
  arxiv:    {enabled: true, max_results: 500}
  openalex: {enabled: true, max_results: 500}
state_path: "state.db"
digest_dir: "digests"
areas:
  - name: "Contact-aware NMPC"
    collection: "Contact-aware NMPC"
    description: ""
    arxiv_categories: [cs.RO, eess.SY, math.OC]
    keywords: ["nonlinear model predictive control", "contact-aware", "aerial manipulation"]
    must_have_any: ["manipulation", "contact", "NMPC"]
    seed_dois: []
    lookback_days: 7
    openalex_lookback_days: 30
```

### `zotero`
- **`inbox_collection`**: name of the top-level collection that receives new candidates. `Inbox/<area name>` is created on the first real run. Everything under it is excluded from area profiles.

### `embedding`
- **`model`**: any [sentence-transformers](https://www.sbert.net/) model name. Changing it re-embeds the library once, because the cache is keyed per model. Score ranges differ between models, so re-tune the threshold after switching.
- **`recency_half_life_days`**: library items are weighted by `0.5 ** (age / half_life)`, using the date you *added* them to Zotero. With 365, an item added a year ago counts half as much as one added today. Items with no date get weight 0.5.
- **`batch_size`**: embedding batch size. Lower it if you run out of GPU memory.

### `ranking`
- **`top_k`**: a candidate's similarity is the recency-weighted mean of its `top_k` highest cosine similarities to items in the area. Small values (3–5) reward being very close to a few papers; large values reward matching the area as a whole.
- **`keyword_boost`**: added to the score for each matched boost term. Boost terms are `must_have_any` if set, otherwise `keywords`. Matching is case-insensitive and whole-word, and treats spaces and hyphens as the same.
- **`keyword_boost_cap`**: upper bound on the total boost.
- **`threshold`**: minimum final score (similarity + boost) for a paper to be added.
- **`max_per_area_per_run`**: at most this many items are added per area per run (best first).

### `llm`
- **`enabled`**: if true and `ANTHROPIC_API_KEY` is set, each added item gets a child note with one sentence on why it is relevant. Off by default. Failures never break a run. Skip it for one run with `--no-llm`.
- **`model`**: Claude model ID.
- **`max_tokens`**: response cap per note.

### `sources`
- **`arxiv.enabled` / `openalex.enabled`**: turn a source off.
- **`*.max_results`**: cap on results per area per run (OpenAlex: per keyword query).

### Paths
- **`state_path`**: the SQLite state file.
- **`digest_dir`**: where `litpipe digest` writes `YYYY-MM-DD.md`.

### `areas[]`
- **`name`**: display name, also the name of the `Inbox/<name>` subcollection. Must be unique and must not contain `/`.
- **`collection`**: existing Zotero collection that defines the area. Give a name, or a full path `Parent/Child` if the name is ambiguous. Subcollections are included. The Inbox tree is always ignored, so an area whose name equals its collection name is fine.
- **`description`**: optional free text. Used in the LLM prompt and as the stand-in profile when the collection is empty.
- **`arxiv_categories`**: arXiv categories to search (`cs.RO`, `eess.SY`, …). The arXiv query is *(any category) AND (any keyword)*.
- **`keywords`**: phrases searched on arXiv (all fields) and in OpenAlex title+abstract. Multi-word keywords are searched as exact phrases. Short acronyms such as `INDI` match many unrelated works on OpenAlex. That only costs time, because ranking filters them out, but prefer specific phrases.
- **`must_have_any`**: optional hard filter. A candidate must contain at least one of these terms in its title or abstract.
- **`seed_dois`**: optional DOIs of key papers. New works citing any of them are fetched from OpenAlex.
- **`lookback_days`**: window for an area's first run. Later runs start from the last *fully successful* run, minus a 3-day overlap because arXiv announces papers after their submission date.
- **`openalex_lookback_days`** (default 30): OpenAlex is always searched at least this far back, because journal and conference records often appear in OpenAlex weeks after their publication date. Already-seen papers are filtered out, so the overlap costs nothing but time.

## Commands

| Command | What it does |
|---|---|
| `litpipe init` | Create `config.yaml` / `.env` from templates (never overwrites) and verify Zotero credentials and write access. |
| `litpipe collections` | Print your collection tree with full paths. |
| `litpipe run [--area NAME] [--dry-run] [--since YYYY-MM-DD] [--no-llm]` | Run the pipeline. `--dry-run` fetches and ranks, prints a table (score, title, source, year), and writes nothing to Zotero or to the run/seen state. It does warm the embedding cache. `--since` overrides the window for all sources. |
| `litpipe digest [--days N]` | Write `digests/YYYY-MM-DD.md`: items added in the last N days (default 1), grouped by area, with score, venue, link, a `zotero://` link, and the LLM note. |
| `litpipe status` | Last run per area (status, counts, errors), last successful run, total added, and the current ranking settings. |

Global flags: `-v` for debug logging, and `--config` / `--env-file` on each command to use other paths.

Exit codes: `run` exits 1 only if **every** area failed, or if Zotero or the config is unusable. A failing source or area is logged as a warning and shown as `partial` / `error` in `litpipe status`, and the rest of the run completes.

## What gets written to Zotero

For each selected candidate, in `Inbox/<area>`:

- an item of type `preprint` (arXiv-only papers), `journalArticle`, or `conferencePaper` (from OpenAlex metadata). When the same paper comes from both sources, the published version's metadata wins.
- title, authors, abstract, date, DOI, venue, URL, and `arXiv: …` / `OpenAlex: W…` lines in **Extra**
- tags: `auto`, `auto:score=0.71`, `auto:source=arxiv` and/or `auto:source=openalex`
- a child **linked-URL attachment** to the paper page (no PDFs in v1)
- a child **note** with the LLM sentence, if enabled

Writes are batched at 50 items per request, the Zotero maximum. An item is recorded in `state.db` only after Zotero confirmed it was created.

## Triage workflow

Go through `Inbox/<area>` in Zotero:

- **Keep**: drag the item into the real area collection (or any collection). It becomes part of that area's profile on the next run. You can then remove it from the Inbox collection.
- **Reject**: delete it, or tag it `rejected` and leave it. Either way it never comes back: `state.db` remembers every surfaced DOI, arXiv ID, OpenAlex ID, and normalized title. Papers in the trash or anywhere else in your library are also never re-suggested.

Runs are idempotent: running twice in a row adds nothing new.

## How ranking works

```
similarity = Σ w_i · cos(c, p_i) / Σ w_i   over the top_k library items p_i closest to candidate c
w_i        = 0.5 ** (days since p_i was added / recency_half_life_days)
score      = similarity + min(keyword_boost × #matched boost terms, keyword_boost_cap)
```

Candidates failing `must_have_any` are dropped. The rest are sorted by score, and those with `score ≥ threshold` are added, up to `max_per_area_per_run`. Library embeddings of `title + abstract` are cached in `state.db` by (item key, item version, model), so only new or edited items are re-embedded. If an area's collection is empty, its `description`, name, and keywords stand in as the profile until you add papers.

## Tuning the threshold

1. Run `uv run litpipe run --dry-run`. Each area's table shows the top candidates, with those below the threshold dimmed.
2. Find where the relevant papers stop. With `BAAI/bge-small-en-v1.5`, cosine similarities are compressed toward the high end. In testing against live arXiv/OpenAlex data, clearly unrelated papers (medicine, law) scored about **0.43–0.56**, loosely related robotics papers about **0.65–0.75**, and on-topic papers **0.75–0.9+**. A threshold around **0.70** is a sensible start for this model. The template's 0.55 lets almost everything through.
3. Set `ranking.threshold` just below the last paper you would want, and re-run the dry run.
4. If one area is noisier than the others, tighten its `must_have_any` or keywords rather than raising the global threshold.
5. Check `max_per_area_per_run`: if an area keeps hitting the cap, raise the threshold. If good papers sit just under it, lower the threshold slightly.
6. As you triage, profiles sharpen and scores separate better, so revisit after a few weeks.

Use `--since` to dry-run over a longer window (for example the last month) and get a bigger sample to tune on.

## Scheduling

Each example runs daily at 07:30. Replace `/path/to/litpipe` with the absolute path of the clone, and make sure `uv` is on the `PATH` of the job (find it with `which uv`). `digest` runs after `run` succeeds (`run` exits non-zero only if every area failed).

### cron (Linux/macOS)

`crontab -e`:

```cron
PATH=/home/YOU/.local/bin:/usr/local/bin:/usr/bin:/bin
30 7 * * * cd /path/to/litpipe && (uv run litpipe run && uv run litpipe digest) >> litpipe.log 2>&1
```

cron does not catch up on runs missed while the machine was off. Use launchd or systemd for that.

### macOS launchd

Save as `~/Library/LaunchAgents/com.litpipe.daily.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.litpipe.daily</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/zsh</string><string>-lc</string>
    <string>cd /path/to/litpipe &amp;&amp; uv run litpipe run &amp;&amp; uv run litpipe digest</string>
  </array>
  <key>StartCalendarInterval</key>
  <dict><key>Hour</key><integer>7</integer><key>Minute</key><integer>30</integer></dict>
  <key>StandardOutPath</key><string>/path/to/litpipe/litpipe.log</string>
  <key>StandardErrorPath</key><string>/path/to/litpipe/litpipe.log</string>
</dict>
</plist>
```

```bash
launchctl load ~/Library/LaunchAgents/com.litpipe.daily.plist
```

launchd runs a missed job when the Mac wakes up.

### Linux systemd (user timer)

`~/.config/systemd/user/litpipe.service`:

```ini
[Unit]
Description=litpipe daily literature run
Wants=network-online.target
After=network-online.target

[Service]
Type=oneshot
WorkingDirectory=/path/to/litpipe
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/bin/sh -c 'uv run litpipe run && uv run litpipe digest'
```

`~/.config/systemd/user/litpipe.timer`:

```ini
[Unit]
Description=Run litpipe daily

[Timer]
OnCalendar=*-*-* 07:30:00
Persistent=true

[Install]
WantedBy=timers.target
```

```bash
systemctl --user daemon-reload && systemctl --user enable --now litpipe.timer
```

`Persistent=true` catches up after the machine was off. Check it with `systemctl --user list-timers` and read logs with `journalctl --user -u litpipe`. To run while logged out, also run `loginctl enable-linger $USER`.

## State and maintenance

`state.db` (git-ignored) holds:

- `surfaced` / `seen_keys`: everything ever added, so it never resurfaces
- `embeddings`: the per-model embedding cache (pruned for deleted items)
- `runs`: run history per area

Deleting `state.db` is safe but has costs: the library is re-embedded, and papers you deleted from the Inbox can come back (papers still in the library or trash cannot). The digest reads only from `state.db`.

## Reliability

- Every HTTP call has a timeout and retries 408/429/5xx and network errors with exponential backoff (honouring `Retry-After`). Requests to arXiv are spaced at least 3 s apart.
- Zotero reads are retried. Zotero writes are retried only when the request certainly did not take effect (429, connection refused), to avoid duplicate items.
- A source failure marks the area `partial`. Its window is not advanced, so the next run covers the missed days again.
- One area failing (for example a collection name typo) does not stop the other areas.

## Development

```bash
uv run pytest
```

Tests run offline: a socket guard fails any network access. They use a fake pyzotero, a hashing stand-in for the embedding model, and recorded arXiv/OpenAlex responses in `tests/fixtures/`.

Layout:

```
src/litpipe/
  cli.py            typer commands
  config.py         pydantic config + .env loading
  models.py         Candidate, LibraryItem
  identity.py       DOI / arXiv / title normalization and identity keys
  dedupe.py         cross-source merge, known-paper filtering
  http.py           retrying, rate-limited HTTP client
  sources/          arxiv.py, openalex.py, base.py (Source protocol)
  embed.py          sentence-transformers embedder + cached library embeddings
  scoring.py        recency-weighted top-k similarity, keyword boost, filters
  zotero_client.py  pyzotero wrapper (collections, library snapshot, batched writes)
  writer.py         Zotero item payloads (types, tags, Extra, children)
  llm.py            optional Anthropic relevance note
  pipeline.py       per-area orchestration
  digest.py         markdown digest
  state.py          SQLite state
```

### Extension points (out of scope for v1)

- **Semantic Scholar recommendations**: add a class with `name` and `fetch(area, since) -> list[Candidate]` in `sources/` and register it in `pipeline.build_sources`.
- **PDF download**: add it to `writer.build_children` (Zotero file attachments via `pyzotero.attachment_simple`).
- **Rejected items as negative examples**: `LibraryItem.tags` already carries tags. Build a negative profile from items tagged `rejected` and subtract a similarity term in `scoring.score_candidates`.
- **E-mail delivery**: `digest.render_digest` returns the markdown string; send it from a wrapper.
- **Web UI**: everything a UI needs is in `state.db` and Zotero.

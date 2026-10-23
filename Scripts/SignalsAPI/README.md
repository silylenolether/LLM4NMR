# SignalsAPI: experiment retrieval for analysis

Use this package to bring experiment records into a reaction's analysis folder. Keep chemical interpretation in the reaction analysis; this package retrieves and renders source records.

## Environment and credentials

Run from the repository root using the shared environment and root `pyproject.toml`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest Scripts\SignalsAPI\tests -q
```

Import `SignalsAPI` after the editable install. There is no separate API environment or launcher. Credential precedence is:

1. Process environment variable `SIGNALS_API_KEY`.
2. `Scripts/SignalsAPI/.secrets/signals-api-key.dpapi`, decrypted under the owning Windows account.
3. `Scripts/SignalsAPI/.env` fallback (`SIGNALS_API_KEY` or legacy `signal_key`) when the encrypted-file route is unavailable.

An existing encrypted key that fails to decrypt raises an error; it does not silently select another key.
Preserve `.secrets/` and `.env` during code cleanup; they are ignored by version control. Use `protect_signals_key.ps1` when provisioning/replacing the encrypted key; it does not update `.env`.
Never copy key values into code, output manifests, command history or chat, and never log request headers.
The client restricts saved credentials to the Stanford API origin and blocks redirects.

## Select the smallest useful mode

| Mode | Retrieved content |
| --- | --- |
| `INSPECT` | Metadata, ordered section/attachment inventory and page layout; no content exports. |
| `NOTES` (default) | INSPECT plus native text, tables, drawings/figures, normalized stoichiometry, comments, `notes.md` and `record.pdf`; other attachments are indexed. |
| `FULL` | NOTES plus the experiment's original attachment files through bulk export. |

Both NOTES and FULL request a PDF with embedded attachment files disabled; FULL saves originals separately.
Use INSPECT for discovery, NOTES for reading the experiment, and FULL when original attachments are needed.

## Typical reaction workflow

Save experiment-specific records beside that reaction's analysis:

```python
from pathlib import Path
from SignalsAPI import SignalsClient, NOTES, retrieve_experiment, load_snapshot

client = SignalsClient()
found = client.find_experiments("CL-26-034", owner="me")
record = client.get_experiment("CL-26-034", owner="me")

snapshot = retrieve_experiment(
    record["eid"],
    output_root=Path("Analysis/CL-034/notes/signals"),
    mode=NOTES,
    owner="me",
    refresh=True,  # Explicit request for a fresh copy; earlier snapshots remain.
    client=client,
)
print(snapshot.folder)
print(snapshot.manifest["status"], snapshot.manifest["attachments"])
print(snapshot.notes_path, snapshot.pdf_path)

# Later, reopen this exact folder without credentials or network access.
saved = load_snapshot(snapshot.folder)
section_eid = saved.manifest["items"][0]["eid"]
section_files = saved.files_for(section_eid)
```

Check returned identity, owner, `truncated`, failures and omissions before using a record.
A name must resolve uniquely; ambiguous matches raise `AmbiguousExperimentError`. Use the returned `experiment:...` EID to choose explicitly between same-name records.

## Public API

| Call | Return/use |
| --- | --- |
| `client.profile()` | Current API user's JSON:API profile; cached within the client. |
| `client.find_experiments(name=None, *, eid=None, owner=None, modified_since=None, modified_until=None, limit=100)` | `{experiments, total, truncated}`; experiment summaries include EID, name, owner, dates and source URL. |
| `client.get_experiment(name_or_eid, *, owner=None)` | One experiment summary plus raw `metadata`; accepts a full EID or bare experiment UUID. |
| `client.inspect_experiment(name_or_eid, *, owner=None, max_items=200)` | Ordered `items`, metadata/layout, experiment identity, `truncated` and `failures`; no binary downloads. |
| `client.get_content(eid, destination, *, format=None)` | One section/attachment export; returns `{path, bytes, content_type}`. |
| `retrieve_experiment(name_or_eid, output_root, *, mode=NOTES, owner=None, refresh=False, client=None, max_items=200, include_history=False)` | A `Snapshot`; `output_root` is required. |
| `load_snapshot(folder)` | Offline `Snapshot` from its folder or `manifest.json`. |

`owner` accepts `"me"` or a user ID, such as `"123"`; it is not a name search.
Date filters use ISO timestamps on search `modifiedAt`; direct `eid=` lookup bypasses date filters.
`limit=None` follows available search pages; large result sets may remain truncated at the server offset boundary.
For individual text, use `format="html"` or `"txt"`; drawings support `"svg"`, `"cdxml"`, `"smiles"`, etc.
Omit `format` for original attachments. Pass a child EID to `get_content`, not an experiment EID.

`Snapshot.folder` is a `Path`; `.manifest` is the status/source dictionary; `.reused` reports cache reuse.
`.notes_path` and `.pdf_path` are `Path` objects when saved, otherwise `None`; `.files_for(eid)` returns `{kind: Path}` for a known inventory item.

## Refresh and completeness

`refresh=False` may reuse the latest matching EID/mode/options snapshot, including a stale or partial one.
It still resolves the experiment online; use `load_snapshot` for entirely offline access.
Use `refresh=True` when the user requests a current record or a retry; it creates a new timestamped folder.
Earlier snapshots remain available. Reuse does not compare every source revision or retry missing files.

Inspect `manifest.status`, `inventory_complete`, `failures`, `omitted` and `render_warnings`.
A `complete` NOTES snapshot can intentionally omit attachment binaries: completeness is scoped to the selected mode.
`max_items` bounds the inventory; increase it and refresh when the saved inventory is truncated.
Sizes are often unavailable in API metadata; `size_bytes=None` means unknown, not zero bytes.

Attachment states are explicit:

| `manifest.attachments.state` | Meaning |
| --- | --- |
| `none` | Complete inventory contains no attachments. |
| `not_requested` | Attachments were indexed; this mode did not request their files. |
| `retrieved` | All indexed original attachment files were saved. |
| `partial` | Some requested attachment files were saved. |
| `failed` | Requested attachments exist but none were saved. |
| `unknown` | The inventory is incomplete, so attachment absence/completeness is unresolved. |

## Snapshot contents and rendering

Each snapshot uses relative manifest paths, so its folder can move as one unit:

```text
manifest.json, metadata.json, inventory.json, layout.json
notes.md, record.pdf              # NOTES/FULL, when successfully generated
sources/                         # Original/local HTML, tables, stoichiometry, comments
assets/                          # SVG drawings and localized notebook images
attachments/<eid>/<filename>      # FULL originals
bulk/                            # FULL job records, TOC and remaining decoded parts
```

Text rendering preserves tables, lists, links, images, superscripts/subscripts and comment mentions.
Stoichiometry retains stored numerical values/units alongside display values; raw JSON retains the source fields.
Unsupported generic table structures keep a source link and add a rendering warning.
External or unresolved image references remain explicit retrieval failures/partial content; external hosts receive no key.
Optional `include_history=True` saves only the first 100 history entries and records any truncation; INSPECT omits history.
FULL downloads stream to disk, but MIME decoding uses memory proportional to the complete multipart package.
Successful FULL exports retain decoded originals/TOC; the raw MIME is kept when retrieval reports failures.

## Validation and tenant-specific behavior

The full local research workspace keeps checks, artifacts, and remaining coverage
gaps in `Scripts/SignalsAPI/validation/REPORT.md`. That report and its retrieved
records are excluded from the code-only Git repository.
Tenant tests verified JSON `Accept: application/vnd.api+json`, with search bodies using `Content-Type: application/json`.
Keyword name search avoids broad token matches for hyphenated experiment names. Owner search is explicit and checked: `GET /entities?includeOptions=mine` returned other owners during testing.
Related owner metadata remains usable when the user-directory endpoints return 403.
The full local workspace also keeps downloaded API definitions in
`Scripts/SignalsAPI/reference/`; those reference downloads are excluded from Git.

## Common errors

Catch `SignalsError`; its `.status` contains an HTTP status when available, otherwise `None`.

- **401:** Check key validity and which credential source takes precedence; never print the key.
- **403:** Check permissions for the operation and the record's sharing. A forbidden user-directory request can coexist with access to shared experiments.
- **404:** Check the exact experiment name or full EID and record access. A PDF-only 404 can be a temporary export failure even when the notes are readable; inspect the partial snapshot and use `refresh=True` to retry.
- **Ambiguous name:** Inspect `AmbiguousExperimentError.matches`, then supply the chosen EID or an owner filter.
- **Timeout/interrupted download:** Successful files and partial-download records remain saved. Inspect the manifest, then retry with `refresh=True` when requested; the new snapshot preserves the previous folder.

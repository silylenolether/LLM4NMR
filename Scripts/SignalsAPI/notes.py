"""Render a local Signals snapshot as readable notes; never contact the server."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
import re
from urllib.parse import quote

from bs4 import BeautifulSoup
from markdownify import MarkdownConverter


_INTERNAL_FIELDS = {"_cdxml", "checksum", "hash"}


def _text(value):
    text = str(value)
    if re.search(r"</?[A-Za-z][^>]*>", text):
        text = BeautifulSoup(text, "html.parser").get_text()
    return html.unescape(text).replace("\xa0", " ").strip()


def _escape(value):
    return re.sub(r"([\\`*_\[\]|])", r"\\\1", _text(value))


def _value(value):
    """Keep the stored numerical value and units, including full float precision."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, dict):
        if "value" in value:
            canonical = _value(value["value"])
            units = _text(value.get("units") or "")
            canonical = " ".join(part for part in (canonical, units) if part)
            display = _text(value.get("display") or "")
            if canonical and display and display != canonical:
                return f"{canonical} (display: {display})"
            return canonical or display
        return "; ".join(f"{key}: {_value(item)}" for key, item in value.items()
                         if key not in _INTERNAL_FIELDS and _value(item) != "")
    if isinstance(value, list):
        return "; ".join(_value(item) for item in value)
    return _text(value)


def _table(headers, rows):
    def cell(value):
        return _escape(_value(value)).replace("\r\n", "\n").replace("\n", "<br>")
    lines = ["| " + " | ".join(cell(v) for v in headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in rows)
    return "\n".join(lines)


def _link(label, relative):
    target = quote(str(relative).replace("\\", "/"), safe="/._-~:")
    return f"[{_escape(label)}]({target})"


def _local(folder, relative):
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Source path is outside the snapshot folder")
    return path


def _warning(manifest, eid, operation, reason):
    warning = {"eid": eid, "operation": operation, "reason": reason}
    warnings = manifest.setdefault("render_warnings", [])
    if warning not in warnings:
        warnings.append(warning)


class _NotebookMarkdown(MarkdownConverter):
    def convert_td(self, el, text, parent_tags):
        return super().convert_td(el, text.replace("|", r"\|"), parent_tags)

    convert_th = convert_td

    def convert_table(self, el, text, parent_tags):
        # Markdown cannot encode merged cells or nested tables faithfully.
        if el.select("table") or any(str(cell.get(attr, "1")) != "1"
                                     for cell in el.select("td, th")
                                     for attr in ("rowspan", "colspan")):
            return "\n\n" + str(el) + "\n\n"
        return super().convert_table(el, text, parent_tags)


def _html_notes(source):
    soup = BeautifulSoup(source, "html.parser")
    for tag in soup.select("script, style, iframe"):
        tag.decompose()
    for heading in soup.find_all(re.compile(r"^h[1-6]$")):
        heading.name = "h" + str(min(int(heading.name[1]) + 2, 6))
    return _NotebookMarkdown(heading_style="ATX", bullets="-", table_infer_header=True,
                             keep_inline_images_in=["td", "th"], sub_symbol="<sub>",
                             sup_symbol="<sup>", wrap=False).convert_soup(soup).strip()


def _field_table(fields):
    rows = [(key, value) for key, value in fields.items()
            if key not in _INTERNAL_FIELDS and _value(value) != ""]
    return _table(["Field", "Value"], rows) if rows else ""


def _stoichiometry(attributes):
    blocks = []
    for grid in ("reactants", "products", "solvents", "conditions"):
        rows = attributes.get(grid, [])
        if not rows:
            continue
        blocks.append("### " + grid.capitalize())
        if isinstance(rows, dict):
            rows = [rows]
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict):
                blocks.append(_escape(_value(row)))
                continue
            name = _value(row.get("name") or row.get("solvent"))
            label = _value(row.get("rxnid"))
            title = " — ".join(part for part in (label, name) if part) or f"Entry {index}"
            blocks.extend(["**" + _escape(title) + "**", _field_table(row)])
    summary = attributes.get("summary")
    if isinstance(summary, dict) and _field_table(summary):
        blocks.extend(["### Stoichiometry summary", _field_table(summary)])
    other = {k: v for k, v in attributes.items()
             if k not in {"reactants", "products", "solvents", "conditions", "summary"}}
    if _field_table(other):
        blocks.extend(["### Other stoichiometry fields", _field_table(other)])
    return "\n\n".join(block for block in blocks if block)


def _json_table(data):
    """Handle common row-oriented exports; return None for unfamiliar structures."""
    if isinstance(data, dict):
        for wrapper in ("data", "attributes"):
            if wrapper in data and isinstance(data[wrapper], (dict, list)):
                return _json_table(data[wrapper])
        if isinstance(data.get("rows"), list):
            rows = data["rows"]
            columns = data.get("columns", [])
            if rows and all(isinstance(row, list) for row in rows) and columns:
                headers = [column.get("name", column.get("label", column.get("id", "")))
                           if isinstance(column, dict) else column for column in columns]
                if all(len(row) == len(headers) for row in rows):
                    return _table(headers, rows)
                return None
            return _json_table(rows)
        if all(not isinstance(v, (dict, list)) or isinstance(v, dict) and "value" in v
               for v in data.values()):
            return _field_table(data) or "The exported table is empty."
        return None
    if not isinstance(data, list):
        return None
    if not data:
        return "The exported table is empty."
    if all(isinstance(row, dict) for row in data):
        rows = []
        for row in data:
            if isinstance(row.get("attributes"), dict):
                row = {"id": row.get("id", ""), **row["attributes"]}
            if isinstance(row.get("fields"), dict):
                row = {**{k: v for k, v in row.items() if k != "fields"}, **row["fields"]}
            rows.append({k: v for k, v in row.items() if k not in _INTERNAL_FIELDS})
        headers = list(dict.fromkeys(k for row in rows for k in row))
        if len(headers) <= 8:
            return _table(headers, [[row.get(k, "") for k in headers] for row in rows])
        return "\n\n".join(f"**Row {i}**\n\n{_field_table(row)}" for i, row in enumerate(rows, 1))
    if all(not isinstance(row, (list, dict)) for row in data):
        return _table(["Value"], [[row] for row in data])
    return None


def _table_file(path):
    if path.suffix.lower() in (".csv", ".tsv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ","))
        if not rows:
            return "The exported table is empty."
        width = max(map(len, rows))
        headers = rows[0] + [f"Column {i + 1}" for i in range(len(rows[0]), width)]
        return _table(headers, [row + [""] * (width - len(row)) for row in rows[1:]])
    return _json_table(json.loads(path.read_text(encoding="utf-8-sig")))


def _render_item(folder, item, manifest, stoichiometry):
    eid, files = item.get("eid", ""), item.get("files", {})
    name = item.get("name") or eid or "Untitled section"
    blocks = ["## " + _escape(name)]
    details = [f"Entity: {_escape(eid)}", f"Type: {_escape(item.get('type', ''))}"]
    if item.get("page"):
        details.append("Page: " + _escape(item["page"]))
    blocks.append(" · ".join(details))
    if item.get("status") != "retrieved":
        blocks.append("Retrieval: " + _escape(item.get("status", "unknown").replace("_", " ")) + ".")
    if files:
        blocks.append("Sources: " + " · ".join(_link(label, path) for label, path in files.items() if path))
    if files.get("html"):
        try:
            blocks.append(_html_notes(_local(folder, files["html"]).read_text(encoding="utf-8-sig"))
                          or "The exported text section is empty.")
        except (OSError, ValueError, UnicodeError) as exc:
            _warning(manifest, eid, "render_html", str(exc))
    image = files.get("svg") or files.get("image")
    if not image and item.get("role") == "figure":
        original = files.get("original", "")
        if Path(original).suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}:
            image = original
    if image:
        blocks.append("!" + _link(name, image))
    if files.get("table"):
        try:
            table = _table_file(_local(folder, files["table"]))
            if table is None:
                _warning(manifest, eid, "render_table", "Table structure is not supported by the Markdown renderer; use the linked source.")
            else:
                blocks.append(table)
        except (OSError, ValueError, UnicodeError, csv.Error) as exc:
            _warning(manifest, eid, "render_table", str(exc))
    if eid in stoichiometry:
        blocks.append(_stoichiometry(stoichiometry.pop(eid)))
    return "\n\n".join(block for block in blocks if block)


def _comments(folder, relative, manifest):
    eid = manifest.get("experiment", {}).get("eid", "")
    try:
        source = json.loads(_local(folder, relative).read_text(encoding="utf-8-sig"))
        if not isinstance(source, dict) or not isinstance(source.get("data"), list):
            raise ValueError("Comments source must contain a data list")
        included = source.get("included", [])
        if not isinstance(included, list):
            raise ValueError("Comments source must contain an included list")
    except (OSError, ValueError, UnicodeError) as exc:
        _warning(manifest, eid, "render_comments", str(exc))
        return ""
    users = {}
    for user in included:
        if isinstance(user, dict) and user.get("type") == "user":
            attrs = user.get("attributes") or {}
            if isinstance(attrs, dict):
                name = " ".join(str(attrs.get(key) or "") for key in ("firstName", "lastName")).strip()
                users[str(user.get("id", ""))] = name or attrs.get("name") or attrs.get("userName")
    rows, blocks = source["data"], []
    total = source.get("total")
    if source.get("truncated") or isinstance(total, int) and len(rows) < total:
        _warning(manifest, eid, "render_comments", "The saved comments contain a partial result set.")
    for row in rows:
        try:
            attrs = row["attributes"]
            comment = attrs["comment"]
            if not isinstance(comment, str):
                raise ValueError("Comment text must be a string")
            author_id = str(row.get("relationships", {}).get("createdBy", {}).get("data", {}).get("id", ""))
            author = users.get(author_id) or author_id or "Unknown author"
            details = ["**" + _escape(author) + "**"]
            if attrs.get("createdAt"):
                details.append("Created: " + _escape(attrs["createdAt"]))
            if attrs.get("modifiedAt") and attrs.get("modifiedAt") != attrs.get("createdAt"):
                details.append("Modified: " + _escape(attrs["modifiedAt"]))
            if attrs.get("eid"):
                details.append("Entity: " + _escape(attrs["eid"]))
            blocks.extend([" · ".join(details), _html_notes(comment)])
        except (KeyError, TypeError, AttributeError, ValueError):
            _warning(manifest, eid, "render_comments", "A malformed comment record could not be rendered; see the source JSON.")
    return "\n\n".join(["## Comments", *blocks]) if blocks else ""


def write_notes(folder: Path, manifest: dict) -> Path:
    """Write notes.md and append any rendering gaps to manifest['render_warnings']."""
    folder = Path(folder)
    experiment, files = manifest.get("experiment", {}), manifest.get("files", {})
    eid = experiment.get("eid", "")
    blocks = ["# " + _escape(experiment.get("name") or eid or "Experiment notes")]
    owner = experiment.get("owner") or {}
    details = [("Entity", eid), ("Owner", owner.get("name") or owner.get("id", "")),
               ("Entity edited", experiment.get("edited_at")), ("Modified", experiment.get("modified_at")),
               ("Retrieved", manifest.get("retrieved_at")), ("Retrieval mode", manifest.get("mode"))]
    blocks.append("\n".join(f"- **{label}:** {_escape(value)}" for label, value in details if value))
    source_links = []
    if experiment.get("source_url"):
        source_links.append(_link("Open in Signals Notebook", experiment["source_url"]))
    source_links.extend(_link(label, path) for label, path in files.items() if path and label != "notes")
    if source_links:
        blocks.append("Sources: " + " · ".join(source_links))
    if experiment.get("description"):
        blocks.append(_html_notes(experiment["description"]))
    stoichiometry = {}
    if files.get("stoichiometry"):
        try:
            data = json.loads(_local(folder, files["stoichiometry"]).read_text(encoding="utf-8-sig"))
            rows = data.get("data", []) if isinstance(data, dict) else data
            rows = [rows] if isinstance(rows, dict) else rows
            stoichiometry = {row["id"]: row["attributes"] for row in rows}
        except (OSError, ValueError, UnicodeError, TypeError, KeyError) as exc:
            _warning(manifest, eid, "render_stoichiometry", str(exc))
    for item in manifest.get("items", []):
        if item.get("role") != "attachment":
            blocks.append(_render_item(folder, item, manifest, stoichiometry))
    for drawing, attributes in stoichiometry.items():
        blocks.extend(["## Stoichiometry: " + _escape(drawing), _stoichiometry(attributes)])
    if files.get("comments"):
        blocks.append(_comments(folder, files["comments"], manifest))
    attachments = manifest.get("attachments", {})
    attachment_items = [item for item in manifest.get("items", []) if item.get("role") == "attachment"]
    state = attachments.get("state", "unknown")
    count = attachments.get("count", len(attachment_items))
    blocks.extend(["## Attachments", f"Inventory: {count} · Status: {_escape(state.replace('_', ' '))}."])
    if attachment_items:
        blocks.append("| Attachment | Entity | Status | Files |\n| --- | --- | --- | --- |\n" + "\n".join(
            "| " + " | ".join([_escape(item.get("name", "")), _escape(item.get("eid", "")),
                                 _escape(item.get("status", "unknown").replace("_", " ")),
                                 " · ".join(_link(label, path) for label, path in item.get("files", {}).items() if path)]) + " |"
            for item in attachment_items))
    elif state == "none":
        blocks.append("No attachments were listed for this experiment.")
    for key, title in (("failures", "Retrieval failures"), ("omitted", "Omitted content"),
                       ("render_warnings", "Rendering notes")):
        if manifest.get(key):
            blocks.append("## " + title)
            blocks.append("\n".join("- " + " · ".join(_escape(entry.get(field, ""))
                                for field in ("eid", "operation", "reason") if entry.get(field))
                                    for entry in manifest[key]))
    output = folder / "notes.md"
    output.write_text("\n\n".join(block for block in blocks if block).rstrip() + "\n", encoding="utf-8")
    return output

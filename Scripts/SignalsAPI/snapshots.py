"""Analysis-ready local snapshots; all manifest paths are relative to their folder."""
from __future__ import annotations

import base64
import copy
import json
import mimetypes
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote, unquote_to_bytes, urlsplit

from bs4 import BeautifulSoup

from .client import FIGURE_TYPES, NOTE_TYPES, SignalsClient, SignalsError, safe_name, save_json
from .notes import write_notes

INSPECT, NOTES, FULL = "INSPECT", "NOTES", "FULL"


@dataclass
class Snapshot:
    folder: Path
    manifest: dict
    reused: bool = False

    @property
    def notes_path(self):
        value = self.manifest.get("files", {}).get("notes")
        return self.folder / value if value else None

    @property
    def pdf_path(self):
        value = self.manifest.get("files", {}).get("pdf")
        return self.folder / value if value else None

    def files_for(self, eid):
        """Return {kind: Path} for a section/attachment's saved files."""
        item = next(item for item in self.manifest["items"] if item["eid"] == eid)
        return {kind: self.folder / path for kind, path in item["files"].items()}


def load_snapshot(folder):
    """Load a snapshot without network access or credentials."""
    folder = Path(folder).resolve()
    if folder.name == "manifest.json":
        folder = folder.parent
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("This is not a version-1 Signals snapshot.")
    return Snapshot(folder, manifest)


def _attachment_state(manifest):
    attachments = [item for item in manifest["items"] if item["role"] == "attachment"]
    if not manifest["inventory_complete"]:
        state = "unknown"
    elif not attachments:
        state = "none"
    elif manifest["mode"] != FULL:
        state = "not_requested"
    else:
        downloaded = sum("original" in item["files"] for item in attachments)
        state = "retrieved" if downloaded == len(attachments) else "partial" if downloaded else "failed"
    return {"state": state, "count": len(attachments),
            "requested": manifest["mode"] == FULL,
            "downloaded": sum("original" in item["files"] for item in attachments)}


def _bulk_nodes(root):
    yield root
    for child in root.get("children", []):
        yield from _bulk_nodes(child)


def _part_references(value):
    if isinstance(value, dict):
        if "part" in value:
            yield value["part"]
        for child in value.values():
            yield from _part_references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _part_references(child)


def _extension(content_type, fallback=".bin"):
    kind = content_type.split(";")[0].strip().lower()
    return {"image/svg+xml": ".svg", "image/jpeg": ".jpg", "chemical/x-cdxml": ".cdxml",
            "text/html": ".html", "application/json": ".json"}.get(kind) or mimetypes.guess_extension(kind) or fallback


def _same_revision(saved, current):
    """Reuse requires a known modification time and matching optional revisions."""
    modified = current.get("modified_at")
    return (isinstance(saved, dict) and isinstance(modified, str) and bool(modified.strip())
            and saved.get("modified_at") == modified
            and all(saved.get(key) == current.get(key) for key in ("digest", "edited_at")))


def retrieve_experiment(name_or_eid, output_root, *, mode=NOTES, owner=None,
                        refresh=False, client=None, max_items=200, include_history=False):
    """Retrieve or reuse an explicit snapshot. refresh=True always creates a new folder.

    INSPECT retrieves only metadata/layout/inventory. NOTES adds readable narrative,
    figures, numerical tables and a PDF without embedded attachments. FULL also
    retrieves every original attachment through the bulk-export package.
    """
    mode = str(mode).upper()
    if mode not in {INSPECT, NOTES, FULL}:
        raise ValueError("mode must be INSPECT, NOTES, or FULL")
    if max_items < 1:
        raise ValueError("max_items must be positive")
    client = client or SignalsClient()
    experiment = client.get_experiment(name_or_eid, owner=owner)
    output_root = Path(output_root).resolve()
    options = {"max_items": max_items, "include_history": include_history, "include_comments": mode != INSPECT}
    if not refresh and output_root.exists():
        for candidate in sorted(output_root.glob("*/manifest.json"), reverse=True):
            try:
                saved = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # An unreadable cache entry must not prevent a live retrieval.
            if (isinstance(saved, dict) and saved.get("schema_version") == 1
                    and saved.get("status") == "complete"
                    and _same_revision(saved.get("experiment"), experiment)
                    and saved["experiment"].get("eid") == experiment["eid"]
                    and saved.get("mode") == mode and saved.get("options") == options):
                return Snapshot(candidate.parent, saved, reused=True)
    inventory = client._inspect_resolved_experiment(experiment, max_items=max_items)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = output_root / f"{safe_name(experiment['name'])}_{experiment['eid'].split(':')[-1][:8]}_{timestamp}"
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1, "experiment": inventory["experiment"], "mode": mode,
        "retrieved_at": datetime.now(timezone.utc).isoformat(), "status": "retrieving", "options": options,
        "inventory_complete": not inventory["truncated"] and not any(f["operation"] == "inventory" for f in inventory["failures"]),
        "items": [{key: copy.deepcopy(item.get(key)) for key in
                   ("eid", "name", "type", "role", "page", "order", "parent_eid", "size_bytes", "edited_at", "status", "files")}
                  for item in inventory["items"]], "files": {},
        "failures": list(inventory["failures"]), "omitted": [],
    }
    files = manifest["files"]
    for key, value in (("metadata", inventory["metadata"]),
                       ("inventory", {"items": inventory["items"], "raw": inventory["raw_inventory"], "truncated": inventory["truncated"]}),
                       ("layout", inventory["layout"])):
        if value is not None:
            save_json(folder / (key + ".json"), value)
            files[key] = key + ".json"
    if inventory["truncated"]:
        manifest["omitted"].append({"operation": "inventory", "reason": f"Inventory limit {max_items} reached; increase max_items and refresh."})

    def persist():
        manifest["attachments"] = _attachment_state(manifest)
        save_json(folder / "manifest.json", manifest)

    def attempt(eid, operation, function):
        try:
            return function()
        except (SignalsError, OSError, ValueError) as exc:
            manifest["failures"].append({"eid": eid, "operation": operation, "reason": str(exc)})
            persist()
            return None

    def record(item, kind, result):
        if result is not None:
            item["files"][kind] = Path(result["path"]).relative_to(folder).as_posix()
            item.setdefault("downloads", {})[kind] = {k: v for k, v in result.items() if k != "path"}
        return result

    persist()
    if mode == INSPECT:
        for item in manifest["items"]:
            manifest["omitted"].append({"eid": item["eid"], "reason": "Content not requested in INSPECT."})
        if include_history:
            manifest["omitted"].append({"operation": "history", "reason": "INSPECT retrieves inventory only."})
        manifest["status"] = "complete" if not manifest["failures"] and manifest["inventory_complete"] else "partial"
        persist()
        return Snapshot(folder, manifest)

    comments = attempt(experiment["eid"], "comments", lambda: client._pages(
        "/entities/" + quote(experiment["eid"], safe=":") + "/comments", params={"depth": 100}, limit=None))
    if comments is not None:
        save_json(folder / "sources/comments.json", comments)
        files["comments"] = "sources/comments.json"

    # FULL gets original content once from the bulk package; NOTES never calls bulk.
    bulk = None
    if mode == FULL:
        bulk = attempt(experiment["eid"], "bulk", lambda: client._bulk_export(experiment["eid"], folder / "bulk"))
        if bulk:
            save_json(folder / "bulk/table_of_contents.json", bulk["toc"])
            files["bulk_table_of_contents"] = "bulk/table_of_contents.json"
            missing = sorted(set(_part_references(bulk["toc"])) - bulk["parts"].keys())
            for part in missing:
                manifest["failures"].append({"operation": "bulk_part", "reason": f"Referenced part missing: {part}"})
            known = {item["eid"] for item in manifest["items"]}
            for node in _bulk_nodes(bulk["toc"].get("root", {})):
                eid = node.get("eid")
                if eid and eid != experiment["eid"] and eid not in known:
                    kind = eid.split(":")[0]
                    manifest["items"].append({"eid": eid, "name": node.get("name", eid), "type": kind,
                        "role": "figure" if kind in FIGURE_TYPES else "section" if kind in NOTE_TYPES else "attachment",
                        "page": None, "order": len(manifest["items"]), "size_bytes": None,
                        "status": "metadata_only", "files": {}})
                    known.add(eid)
            bulk_nodes = {node["eid"]: node for node in _bulk_nodes(bulk["toc"].get("root", {})) if "eid" in node}
        else:
            bulk_nodes = {}
    else:
        bulk_nodes = {}

    def original(item, destination, *, format=None):
        node = bulk_nodes.get(item["eid"], {})
        part = bulk["parts"].get(node.get("content", {}).get("part")) if bulk else None
        if part and Path(part["path"]).exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(part["path"]), str(destination))
            part["path"] = destination
            return {"path": destination, "bytes": part["bytes"], "content_type": part["content_type"]}
        return client.get_content(item["eid"], destination, format=format)

    # One normalized stoichiometry request covers all drawings in the experiment.
    if any(item["type"] == "chemicalDrawing" for item in manifest["items"]):
        table = attempt(experiment["eid"], "stoichiometry", lambda: client._json(
            "/stoichiometry/" + quote(experiment["eid"], safe=":"), params={"value": "normalized"}))
        if table is not None:
            save_json(folder / "sources/stoichiometry.json", table)
            files["stoichiometry"] = "sources/stoichiometry.json"

    for item in manifest["items"]:
        eid, kind, role = item["eid"], item["type"], item["role"]
        stem = safe_name(eid.replace(":", "_"))
        before = len(manifest["failures"])
        if role == "attachment":
            if mode != FULL:
                item["status"] = "not_requested"
                manifest["omitted"].append({"eid": eid, "reason": "Additional attachment not requested in NOTES."})
            else:
                destination = folder / "attachments" / safe_name(eid.split(":")[-1]) / safe_name(item["name"])
                record(item, "original", attempt(eid, "attachment", lambda: original(item, destination)))
        elif kind == "text":
            record(item, "original", attempt(eid, "text", lambda: original(item, folder / "sources" / (stem + ".html"), format="html")))
        elif kind == "chemicalDrawing":
            record(item, "original", attempt(eid, "drawing_original", lambda: original(item, folder / "sources" / (stem + ".cdxml"), format="cdxml")))
            record(item, "svg", attempt(eid, "drawing_svg", lambda: client.get_content(eid, folder / "assets" / (stem + ".svg"), format="svg")))
        elif role == "figure":
            result = attempt(eid, "figure", lambda: original(item, folder / "assets" / (stem + ".image")))
            if result:
                renamed = result["path"].with_suffix(_extension(result["content_type"], Path(item["name"]).suffix or ".bin"))
                result["path"].rename(renamed)
                result["path"] = renamed
                if bulk:
                    part = bulk["parts"].get(bulk_nodes.get(eid, {}).get("content", {}).get("part"))
                    if part:
                        part["path"] = renamed
                record(item, "image", result)
        elif kind in {"materialsTable", "samplesContainer", "paragrid", "table", "list"}:
            result = attempt(eid, "table", lambda: client._download("/entities/" + quote(eid, safe=":") + "/export",
                    folder / "sources" / (stem + ".csv"), accept="text/csv"))
            record(item, "table", result)
        else:
            endpoint = {"grid": "/adt/", "hierarchicalGrid": "/hierarchicalTables/",
                        "variationsGrid": "/variationsTables/", "worksheet": "/worksheet/"}.get(kind)
            if endpoint:
                result = attempt(eid, "table", lambda: client._json(endpoint + quote(eid, safe=":"),
                                 params={"value": "normalized"} if kind == "grid" else None))
                if result is not None:
                    path = save_json(folder / "sources" / (stem + ".json"), result)
                    item["files"]["table"] = path.relative_to(folder).as_posix()
            else:
                manifest["failures"].append({"eid": eid, "operation": "section", "reason": f"Unsupported note section type: {kind}"})
        if item["status"] != "not_requested":
            item["status"] = "failed" if len(manifest["failures"]) > before else "retrieved"
        persist()

    # Localize figures used inside HTML; retain the untouched HTML export as source.
    image_cache = {item["eid"]: item["files"]["image"] for item in manifest["items"] if "image" in item["files"]}
    def localize_html(item):
        html_path = folder / item["files"]["original"]
        content_type = item.get("downloads", {}).get("original", {}).get("content_type", "")
        charset = re.search(r"charset=([^;\s]+)", content_type, re.I)
        encoding = charset.group(1).strip("\"'") if charset else "utf-8-sig"
        try:
            source_html = html_path.read_text(encoding=encoding)
        except LookupError:
            raise SignalsError("Text export declared an unknown character encoding.") from None
        soup = BeautifulSoup(source_html, "html.parser")
        for number, tag in enumerate(soup.find_all(["img", "svg"]), 1):
            source = tag.get("src", "") if tag.name == "img" else "inline SVG"
            def save_image():
                stem = safe_name(item["eid"].replace(":", "_") + f"_{number}")
                asset = folder / "assets" / stem
                asset.parent.mkdir(exist_ok=True)
                if tag.name == "svg":
                    asset = asset.with_suffix(".svg")
                    asset.write_text(str(tag), encoding="utf-8")
                elif source.startswith("data:image/"):
                    header, payload = source.split(",", 1)
                    asset = asset.with_suffix(_extension(header[5:].split(";")[0]))
                    asset.write_bytes(base64.b64decode(payload, validate=True) if ";base64" in header else unquote_to_bytes(payload))
                elif source.startswith("cid:") and bulk:
                    name = source[4:].strip("<>")
                    part = bulk["parts"].get(name)
                    if not part:
                        raise SignalsError("Embedded image CID is absent from the bulk package.")
                    asset = asset.with_suffix(_extension(part["content_type"]))
                    shutil.copyfile(part["path"], asset)
                else:
                    decoded = unquote(source)
                    parsed = urlsplit(decoded)
                    if parsed.netloc and f"{parsed.scheme}://{parsed.netloc}" != client.origin:
                        raise SignalsError("External image retained as a link; credentials were not sent to its host.")
                    match = re.search(r"(?:imageResource|uploadedResource):[0-9a-fA-F-]{36}", decoded)
                    if not match:
                        raise SignalsError("Embedded image reference could not be resolved to a notebook image EID.")
                    image_eid = match.group(0)
                    if image_eid in image_cache:
                        return image_cache[image_eid]
                    result = client.get_content(image_eid, asset.with_suffix(".image"))
                    asset = result["path"].with_suffix(_extension(result["content_type"]))
                    result["path"].rename(asset)
                    relative = asset.relative_to(folder).as_posix()
                    image_cache[image_eid] = relative
                    existing = next((entry for entry in manifest["items"] if entry["eid"] == image_eid), None)
                    if existing:
                        existing.update(role="figure", status="retrieved", referenced_by=item["eid"])
                        existing["files"]["image"] = relative
                        manifest["omitted"] = [entry for entry in manifest["omitted"] if entry.get("eid") != image_eid]
                    else:
                        manifest["items"].append({"eid": image_eid, "name": image_eid, "type": image_eid.split(":")[0],
                            "role": "figure", "page": item.get("page"), "order": item["order"],
                            "referenced_by": item["eid"], "status": "retrieved", "files": {"image": relative}})
                return asset.relative_to(folder).as_posix()
            relative = attempt(item["eid"], "embedded_figure", save_image)
            if relative:
                item["files"][f"embedded_{number}"] = relative
                replacement = soup.new_tag("img", src=relative, alt=tag.get("alt", "Notebook figure"))
                tag.replace_with(replacement)
        local = html_path.with_name(html_path.stem + ".local.html")
        # Markdown uses root-relative asset paths; base makes this source HTML viewable too.
        local.write_text('<base href="../">\n' + str(soup), encoding="utf-8")
        item["files"]["html"] = local.relative_to(folder).as_posix()

    for item in list(manifest["items"]):
        if item["type"] != "text" or "original" not in item["files"]:
            continue
        before = len(manifest["failures"])
        attempt(item["eid"], "text_localization", lambda: localize_html(item))
        if len(manifest["failures"]) > before:
            item["status"] = "partial"
        persist()

    pdf = attempt(experiment["eid"], "pdf", lambda: client._download(
        "/entities/" + quote(experiment["eid"], safe=":") + "/pdf", folder / "record.pdf",
        params={"attachments": "false", "comments": "true", "history": "false", "links": "false"}, kind="pdf"))
    if pdf:
        files["pdf"] = "record.pdf"
    if include_history:
        history = attempt(experiment["eid"], "history", lambda: client._pages(
            "/entities/" + quote(experiment["eid"], safe=":") + "/history", params={"depth": -1}, limit=100))
        if history:
            save_json(folder / "sources/history.json", history)
            files["history"] = "sources/history.json"
            if history["truncated"]:
                manifest["omitted"].append({"operation": "history", "reason": "Saved the first 100 history entries; history is not exhaustive."})
    if bulk:
        save_json(folder / "bulk/parts.json", {name: {**info, "path": str(Path(info["path"]).relative_to(folder).as_posix())}
                                               for name, info in bulk["parts"].items()})
        files["bulk_parts"] = "bulk/parts.json"
        # The extracted originals and TOC are the source exports. Keep raw MIME only on failure.
        if not manifest["failures"]:
            (folder / "bulk/export.mime").unlink(missing_ok=True)
            (folder / "bulk/response.json").unlink(missing_ok=True)
    manifest["attachments"] = _attachment_state(manifest)
    notes = attempt(experiment["eid"], "notes_render", lambda: write_notes(folder, manifest))
    if notes:
        files["notes"] = Path(notes).relative_to(folder).as_posix()
    manifest["status"] = "partial" if (manifest["failures"] or manifest.get("render_warnings") or not manifest["inventory_complete"]) else "complete"
    manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    persist()
    return Snapshot(folder, manifest)

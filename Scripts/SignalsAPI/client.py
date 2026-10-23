"""Small read-only client for the project's Signals Notebook tenant."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

API_DIR = Path(__file__).resolve().parent
API_BASE = "https://stanfordsite.signalsresearch2.revvitycloud.com/api/rest/v1.0"
NOTE_TYPES = {"text", "chemicalDrawing", "grid", "table", "list", "materialsTable",
              "samplesContainer", "paragrid", "hierarchicalGrid", "variationsGrid", "worksheet"}
FIGURE_TYPES = {"imageResource"}


class SignalsError(RuntimeError):
    def __init__(self, message, *, status=None):
        super().__init__(message)
        self.status = status


class AmbiguousExperimentError(SignalsError):
    def __init__(self, name, matches):
        self.matches = matches
        super().__init__(f"More than one experiment matches {name!r}; supply an owner ID or EID.")


def load_key():
    """Environment override, then Windows-encrypted key, then local .env fallback."""
    key = os.environ.get("SIGNALS_API_KEY", "").strip()
    if key:
        return key
    encrypted = API_DIR / ".secrets" / "signals-api-key.dpapi"
    if os.name == "nt" and encrypted.exists():
        command = ("$ErrorActionPreference='Stop'; "
                   "$s=Get-Content -LiteralPath $env:SIGNALS_KEY_FILE -Raw | ConvertTo-SecureString; "
                   "[Console]::Write([Net.NetworkCredential]::new('', $s).Password)")
        result = subprocess.run(
            [shutil.which("pwsh.exe") or "powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            env={**os.environ, "SIGNALS_KEY_FILE": str(encrypted)}, capture_output=True,
            text=True, timeout=20, creationflags=0x08000000)
        if result.returncode or not result.stdout.strip():
            raise SignalsError("Cannot decrypt the saved key under this Windows account; set SIGNALS_API_KEY.")
        return result.stdout.strip()
    dotenv = API_DIR / ".env"
    if dotenv.exists():
        for line in dotenv.read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip() in {"SIGNALS_API_KEY", "signal_key"}:
                key = value.strip().strip("\"'")
                if key:
                    return key
    raise SignalsError("Set SIGNALS_API_KEY or provision a key with protect_signals_key.ps1.")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def safe_name(value):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value))[:120].strip(" .") or "item"
    if re.match(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", name, re.I):
        name = "_" + name
    return name


def entity_summary(row, *, origin, included=()):
    attrs = row.get("attributes", {})
    eid = attrs.get("eid") or row["id"]
    owner = attrs.get("owner") or row.get("relationships", {}).get("owner", {}).get("data", {}).get("id")
    if isinstance(owner, dict):
        owner = owner.get("id")
    owner_name = None
    for user in included:
        if user.get("type") == "user" and str(user.get("id")) == str(owner):
            u = user.get("attributes", {})
            owner_name = " ".join(filter(None, (u.get("firstName"), u.get("lastName")))) or u.get("name")
    size = next((attrs[k] for k in ("size", "fileSize", "contentLength")
                 if isinstance(attrs.get(k), int)), None)
    return {"eid": eid, "name": attrs.get("name", eid), "type": attrs.get("type", eid.split(":")[0]),
            "owner": {"id": str(owner) if owner is not None else None, "name": owner_name},
            "description": attrs.get("description") or attrs.get("fields", {}).get("Description", {}).get("value", ""),
            "source_url": origin + "/elements/entity/" + quote(eid, safe=":"),
            "created_at": attrs.get("createdAt"), "edited_at": attrs.get("editedAt"),
            "modified_at": attrs.get("modifiedAt"), "digest": attrs.get("digest"),
            "size_bytes": size}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class SignalsClient:
    def __init__(self, key=None, *, base=API_BASE, timeout=60):
        parsed = urlsplit(base)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise SignalsError("Use an HTTPS API base without credentials or query parameters.")
        if key is None and base.rstrip("/") != API_BASE:
            raise SignalsError("Stored credentials belong to the configured Stanford tenant.")
        self.base = base.rstrip("/")
        self.origin = f"{parsed.scheme}://{parsed.netloc}"
        self._key = load_key() if key is None else key
        if not self._key or any(char.isspace() for char in self._key):
            raise SignalsError("The API key is empty or contains whitespace.")
        self.timeout = timeout
        self._opener = build_opener(_NoRedirect())
        self._profile = None

    def _open(self, path, *, params=None, payload=None, accept="application/vnd.api+json", method=None):
        decoded = unquote(path)
        if not decoded.startswith("/") or decoded.startswith("//") or any(c in decoded for c in ("..", "\\", "\r", "\n", "?", "#", "%")):
            raise SignalsError("Expected an API-relative path; pass query options separately.")
        method = method or ("POST" if payload is not None else "GET")
        if method == "GET" and payload is not None:
            raise SignalsError("GET requests cannot contain a payload.")
        if method != "GET" and not (method == "POST" and path in {"/entities/search", "/entities/export/bulk"}):
            raise SignalsError("This client only reads, searches, and creates export jobs.")
        headers = {"x-api-key": self._key, "Accept": accept}
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode()
        url = self.base + path + ("?" + urlencode(params, doseq=True) if params else "")
        for attempt in range(3):
            try:
                return self._opener.open(Request(url, data=body, headers=headers, method=method), timeout=self.timeout)
            except HTTPError as exc:
                if exc.code in {429, 502, 503, 504} and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                hint = {400: "Check the query or ID.", 401: "Check the API key.",
                        403: "This account cannot access this operation or record.",
                        404: "Record or endpoint not found.", 406: "Unsupported response format."}.get(exc.code, "Request failed.")
                if 300 <= exc.code < 400:
                    hint = "Redirect stopped; credentials were not forwarded."
                raise SignalsError(f"HTTP {exc.code} at {path}. {hint}", status=exc.code) from None
            except (URLError, TimeoutError):
                raise SignalsError(f"Connection failed or timed out at {path}.") from None

    def _json(self, path, *, params=None, payload=None, method=None):
        try:
            with self._open(path, params=params, payload=payload, method=method) as response:
                return json.loads(response.read())
        except (HTTPException, OSError, ValueError):
            raise SignalsError(f"Incomplete or invalid JSON response at {path}.") from None

    def _pages(self, path, *, params=None, payload=None, limit=100):
        rows, users, seen = [], {}, set()
        total, offset, more = None, 0, True
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive or None")
        while more and (limit is None or len(rows) < limit):
            take = min(100, limit - len(rows)) if limit else 100
            page = self._json(path, params={**(params or {}), "page[offset]": offset, "page[limit]": take}, payload=payload)
            meta = page.get("meta", {})
            if meta.get("query-reached-limit") or meta.get("query-timed-out"):
                raise SignalsError("Search was cut short by the server; narrow its name/owner/date range.")
            current = page.get("data", [])
            if not isinstance(current, list):
                raise SignalsError("Expected a list in the paginated response.")
            ids = [r["id"] for r in current]
            if any(eid in seen for eid in ids):
                raise SignalsError("Records changed across pages; narrow the date range and retry.")
            seen.update(ids)
            rows.extend(current)
            for row in page.get("included") or []:
                users[(row["type"], row["id"])] = row
            total = meta.get("total", total)
            more = bool(page.get("links", {}).get("next")) or (len(rows) < total if isinstance(total, int) else len(current) == take)
            if not current:
                if more:
                    raise SignalsError("Empty page before the reported end of results.")
                break
            offset += len(current)
            if path == "/entities/search" and offset > 5000:
                break
        return {"data": rows, "included": list(users.values()), "total": total, "truncated": more}

    def profile(self):
        if self._profile is None:
            self._profile = self._json("/profiles/me")
        return self._profile

    def find_experiments(self, name=None, *, eid=None, owner=None, modified_since=None, modified_until=None, limit=100):
        """Return {experiments: [summary dicts], total, truncated}; owner may be 'me' or an ID."""
        owner = str(self.profile()["data"]["id"]) if owner == "me" else str(owner) if owner is not None else None
        if eid is not None:
            record = self.get_experiment(eid)
            rows = [record] if owner is None or record["owner"]["id"] == owner else []
            return {"experiments": rows, "total": len(rows), "truncated": False}
        clauses = [{"$match": {"field": "type", "value": "experiment", "mode": "keyword"}},
                   {"$match": {"field": "isTemplate", "value": False}}]
        for field, value in (("name", name), ("owner", owner)):
            if value is not None:
                clauses.append({"$match": {"field": field, "value": value, "mode": "keyword"}})
        if modified_since or modified_until:
            clauses.append({"$range": {"field": "modifiedAt", "as": "date",
                                       "from": modified_since or "1970-01-01T00:00:00Z",
                                       "to": modified_until or datetime.now(timezone.utc).isoformat()}})
        result = self._pages("/entities/search", payload={"query": {"$and": clauses},
                             "options": {"sort": {"modifiedAt": "desc"}}}, limit=limit)
        records = [entity_summary(r, origin=self.origin, included=result["included"]) for r in result["data"]]
        if owner is not None and any(r["owner"]["id"] != owner for r in records):
            raise SignalsError("Owner search returned another owner's record; narrow the query.")
        return {"experiments": records, "total": result["total"], "truncated": result["truncated"]}

    def get_experiment(self, name_or_eid, *, owner=None):
        """Resolve a unique experiment and return its summary plus raw 'metadata'."""
        value = str(name_or_eid)
        if re.fullmatch(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value):
            value = "experiment:" + value
        if not value.startswith("experiment:"):
            found = self.find_experiments(value, owner=owner, limit=2)
            if not found["experiments"]:
                raise SignalsError(f"No accessible experiment named {value!r}.", status=404)
            if len(found["experiments"]) > 1 or found["truncated"]:
                raise AmbiguousExperimentError(value, found["experiments"])
            value = found["experiments"][0]["eid"]
        raw = self._json("/entities/" + quote(value, safe=":"))
        result = entity_summary(raw["data"], origin=self.origin, included=raw.get("included", []))
        expected = str(self.profile()["data"]["id"]) if owner == "me" else str(owner) if owner is not None else None
        if result["eid"] != value or (expected is not None and result["owner"]["id"] != expected):
            raise SignalsError("Experiment identity or owner did not match the request.")
        result["metadata"] = raw
        return result

    def inspect_experiment(self, name_or_eid, *, owner=None, max_items=200):
        """Metadata and ordered inventory only. No content exports or PDF downloads."""
        experiment = self.get_experiment(name_or_eid, owner=owner)
        metadata = experiment.pop("metadata")
        items, failures, raw_children = [], [], []
        queue, seen, truncated = [(experiment["eid"], None)], set(), False
        while queue:
            parent, parent_page = queue.pop(0)
            if len(items) >= max_items:
                truncated = True
                break
            try:
                result = self._pages("/entities/" + quote(parent, safe=":") + "/children",
                                     params={"order": "layout"}, limit=max_items - len(items))
            except SignalsError as exc:
                failures.append({"eid": parent, "operation": "inventory", "reason": str(exc)})
                continue
            truncated |= result["truncated"]
            raw_children.extend(result["data"])
            for row in result["data"]:
                if row["id"] in seen:
                    continue
                seen.add(row["id"])
                item = entity_summary(row, origin=self.origin, included=result["included"])
                kind = item["type"]
                role = "figure" if kind in FIGURE_TYPES else "section" if kind in NOTE_TYPES else "attachment"
                child_relation = row.get("relationships", {}).get("children", {})
                if child_relation and kind not in {"uploadedResource", "pdf", "excel", "presentation"}:
                    queue.append((item["eid"], parent_page))
                item.update(role=role, parent_eid=parent, page=parent_page, order=len(items), status="metadata_only", files={})
                items.append(item)
        layout = None
        try:
            layout = self._json("/entities/" + quote(experiment["eid"], safe=":") + "/layout/pages")
            placement = {}
            for page in sorted(layout.get("data", []), key=lambda p: p.get("attributes", {}).get("index", 0)):
                attrs = page.get("attributes", {})
                for entity in sorted(attrs.get("entities", []), key=lambda x: x.get("index", 0)):
                    placement[entity["entityEid"]] = (len(placement), attrs.get("name"))
            for item in items:
                if item["eid"] in placement:
                    item["order"], item["page"] = placement[item["eid"]]
                else:
                    item["order"] += len(placement)
            items.sort(key=lambda item: item["order"])
        except SignalsError as exc:
            failures.append({"eid": experiment["eid"], "operation": "layout", "reason": str(exc)})
        return {"experiment": experiment, "items": items, "metadata": metadata,
                "layout": layout, "raw_inventory": raw_children, "truncated": truncated, "failures": failures}

    def _download(self, path, destination, *, params=None, accept="*/*", kind=None):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        if destination.exists() or partial.exists():
            raise SignalsError(f"Output exists: {destination.name}; choose a new destination.")
        count, prefix = 0, b""
        try:
            with self._open(path, params=params, accept=accept) as response:
                content_type = response.headers.get("Content-Type", "application/octet-stream")
                length = response.headers.get("Content-Length")
                with partial.open("xb") as handle:
                    while chunk := response.read(1024 * 1024):
                        if not count:
                            prefix = chunk[:8]
                        handle.write(chunk)
                        count += len(chunk)
        except (HTTPException, OSError):
            raise SignalsError(f"Download interrupted at {path}; partial file retained.") from None
        if length and length.isdigit() and count != int(length):
            raise SignalsError(f"Incomplete download at {path}; partial file retained.")
        if kind == "pdf" and not prefix.startswith(b"%PDF-"):
            raise SignalsError("PDF export returned a different format; partial file retained.")
        partial.rename(destination)
        return {"path": destination, "bytes": count, "content_type": content_type}

    def get_content(self, eid, destination, *, format=None):
        """Export a specific section or original attachment; returns a Path and transfer metadata."""
        if eid.startswith(("experiment:", "journal:")):
            raise ValueError("Use retrieve_experiment for an experiment; get_content takes a section/attachment EID.")
        return self._download("/entities/" + quote(eid, safe=":") + "/export", destination,
                              params={"format": format} if format else None)

    def _bulk_export(self, eid, folder, *, wait_seconds=180):
        folder = Path(folder)
        job = self._json("/entities/export/bulk", params={"eid": eid, "depth": -1, "stoichiometry": "true"}, method="POST")
        save_json(folder / "job.json", job)
        job_id = job.get("data", {}).get("attributes", {}).get("jobId")
        if not job_id:
            raise SignalsError("Bulk export did not return a job ID.")
        path = "/entities/export/bulk/" + quote(job_id, safe="")
        deadline = time.monotonic() + wait_seconds
        while True:
            job = self._json(path)
            save_json(folder / "job.json", job)
            status = job.get("data", {}).get("attributes", {}).get("status")
            if status == "COMPLETED":
                info = self._download(path + "/contents", folder / "export.mime")
                save_json(folder / "response.json", {**info, "path": info["path"].name})
                return unpack_bulk(info["path"], info["content_type"], folder / "parts")
            if status == "FAILED":
                raise SignalsError("Bulk export failed; saved job.json contains its status.")
            if status != "IN_PROGRESS" or time.monotonic() >= deadline:
                raise SignalsError("Bulk export did not finish; job.json retained. Refresh to retry.")
            time.sleep(3)


def unpack_bulk(path, content_type, destination):
    """Read the server table of contents and map named MIME parts to local Paths."""
    message = BytesParser(policy=policy.default).parsebytes(
        ("Content-Type: " + content_type + "\r\n\r\n").encode("ascii") + Path(path).read_bytes())
    if not message.is_multipart():
        raise SignalsError("Bulk export is not a multipart package; original retained.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    parts, toc = {}, None
    extensions = {"application/json": ".json", "text/html": ".html", "text/plain": ".txt",
                  "chemical/x-cdxml": ".cdxml", "image/png": ".png", "image/jpeg": ".jpg"}
    for part in message.walk():
        if part.is_multipart():
            if part.defects:
                raise SignalsError("Incomplete bulk package; original retained.")
            continue
        payload = part.get_payload(decode=True)
        if payload is None or part.defects:
            raise SignalsError("Cannot decode a bulk part; original retained.")
        name = part.get_param("name", header="Content-Disposition") or part.get("Content-ID")
        if not name or name in parts:
            raise SignalsError("Missing or repeated bulk part ID; original retained.")
        filename = part.get_filename() or name + extensions.get(part.get_content_type(), ".bin")
        target = destination / f"{len(parts):04d}_{safe_name(filename)}"
        target.write_bytes(payload)
        parts[name] = {"path": target, "bytes": len(payload), "content_type": part.get_content_type()}
        if name == "table of content":
            toc = json.loads(payload)
    if toc is None:
        raise SignalsError("Bulk export has no table of contents; original retained.")
    return {"toc": toc, "parts": parts}

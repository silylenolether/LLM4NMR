"""Small offline checks for the reusable retrieval workflow. No credentials/network.

Run from the project root:
  .venv/Scripts/python.exe -m pytest Scripts/SignalsAPI/tests -q
"""
from __future__ import annotations

import copy
import base64
import io
import json
from pathlib import Path
import shutil
import sys
import unittest
import uuid
from unittest.mock import Mock, patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from SignalsAPI import (AmbiguousExperimentError, FULL, INSPECT, NOTES, SignalsClient,
                        SignalsError, load_snapshot, retrieve_experiment)
from SignalsAPI.client import unpack_bulk

EID = "experiment:00000000-0000-0000-0000-000000000001"
TEXT, DRAWING, ATTACHMENT = "text:procedure", "chemicalDrawing:reaction", "uploadedResource:nmr"
HTML = ('<h2>Procedure</h2><p>Heat at 25 °C. H<sub>2</sub>O.</p>'
        '<table><tr><th>Reagent</th><th>Amount</th></tr><tr><td>A | B</td><td>1.25 mmol</td></tr></table>'
        '<table><tr><td colspan="2">Merged observation</td></tr><tr><td>A</td><td>B</td></tr></table>')
ORIGINALS = {TEXT: (HTML.encode(), "text/html"), DRAWING: (b"<CDXML/>", "chemical/x-cdxml"),
             ATTACHMENT: (b"MNOVA\x00\xfforiginal", "application/octet-stream")}


def api_row(eid=EID, owner="674"):
    return {"id": eid, "type": "entity", "attributes": {
        "name": "CL-26-034", "type": "experiment", "owner": owner,
        "modifiedAt": "2026-10-20T12:00:00Z"}}


class Response(io.BytesIO):
    def __init__(self, value):
        super().__init__(json.dumps(value).encode())
        self.headers, self.status = {}, 200


class FakeNotebook:
    """One note, one reaction drawing, one binary original; records costly calls."""
    origin = "https://notebook.example"

    def __init__(self, *, fail_text=False, missing_part=False, truncated=False):
        self.calls, self.fail_text, self.missing_part = [], fail_text, missing_part
        self.originals = copy.deepcopy(ORIGINALS)
        self.comments = {"data": [], "included": [], "total": 0, "truncated": False}
        self.experiment = {"eid": EID, "name": "CL-26-034", "owner": {"id": "674", "name": "Chemist"},
                           "modified_at": "2026-10-20T12:00:00Z",
                           "source_url": self.origin + "/elements/entity/" + EID}
        items = [{"eid": eid, "name": name, "type": eid.split(":")[0], "role": role,
                  "order": i, "page": "Main", "status": "metadata_only", "files": {}}
                 for i, (eid, name, role) in enumerate([
                     (TEXT, "Procedure", "section"), (DRAWING, "Reaction", "section"),
                     (ATTACHMENT, "spectrum.mnova", "attachment")])]
        self.inventory = {"experiment": self.experiment, "items": items, "metadata": {"data": api_row()},
                          "layout": {"data": []}, "raw_inventory": [], "truncated": truncated, "failures": []}

    def get_experiment(self, value, **kwargs):
        self.calls.append(("metadata", value))
        return copy.deepcopy({**self.experiment, "metadata": self.inventory["metadata"]})

    def _inspect_resolved_experiment(self, experiment, **kwargs):
        self.calls.append(("inspect", experiment["eid"]))
        return copy.deepcopy(self.inventory)

    def get_content(self, eid, destination, *, format=None):
        self.calls.append(("content", eid, format))
        if eid == TEXT and self.fail_text:
            raise SignalsError("Text section unavailable", status=403)
        body, content_type = (b'<svg xmlns="http://www.w3.org/2000/svg"/>', "image/svg+xml") if format == "svg" else self.originals[eid]
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        return {"path": path, "bytes": len(body), "content_type": content_type}

    def _json(self, path, **kwargs):
        self.calls.append(("json", path))
        return {"data": [{"id": DRAWING, "attributes": {"reactants": [{
            "name": "Reagent A", "amount": {"value": 0.00123456789, "units": "mol", "display": "1.23 mmol"}}]}}]}

    def _pages(self, path, **kwargs):
        self.calls.append(("comments", path, kwargs))
        return copy.deepcopy(self.comments)

    def _download(self, path, destination, **kwargs):
        self.calls.append(("pdf", kwargs.get("params")))
        Path(destination).write_bytes(b"%PDF-1.7\nfixture\n%%EOF")
        return {"path": Path(destination), "content_type": "application/pdf"}

    def _bulk_export(self, eid, folder):
        self.calls.append(("bulk", eid))
        folder = Path(folder)
        folder.mkdir(parents=True)
        toc = {"root": {"eid": EID, "children": [
            {"eid": item, "content": {"part": "part_" + item, "type": values[1]}}
            for item, values in self.originals.items()]}}
        entries = [("table of content", json.dumps(toc).encode(), "application/json")]
        entries += [("part_" + item, body, kind) for item, (body, kind) in self.originals.items()
                    if not (self.missing_part and item == ATTACHMENT)]
        raw = b"".join(b'--boundary\r\nContent-Disposition: form-data; name="' + name.encode()
                       + b'"\r\nContent-Type: ' + kind.encode() + b"\r\n\r\n" + body + b"\r\n"
                       for name, body, kind in entries) + b"--boundary--\r\n"
        source = folder / "export.mime"
        source.write_bytes(raw)
        return unpack_bulk(source, 'multipart/mixed; boundary="boundary"', folder / "parts")


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        # Ordinary folders inherit usable workspace ACLs on sandboxed Windows.
        self.root = Path(__file__).resolve().parent / "tmp"
        self.folder = self.root / uuid.uuid4().hex
        self.folder.mkdir(parents=True)
        self.addCleanup(self.cleanup)

    def cleanup(self):
        if not self.folder.resolve().is_relative_to(self.root.resolve()):
            raise AssertionError("Test cleanup escaped its output root")
        shutil.rmtree(self.folder)

    def test_name_resolution_rejects_ambiguity_and_checks_eid_owner(self):
        client = SignalsClient(key="offline-only")
        client._json = Mock(return_value={"data": api_row()})
        client.find_experiments = Mock(return_value={"experiments": [{"eid": EID}, {"eid": "experiment:other"}], "truncated": False})
        with self.assertRaises(AmbiguousExperimentError) as caught:
            client.get_experiment("CL-26-034")
        self.assertEqual(len(caught.exception.matches), 2)
        client._json.assert_not_called()
        self.assertEqual(client.get_experiment(EID.split(":")[1], owner="674")["eid"], EID)
        with self.assertRaises(SignalsError):
            client.get_experiment(EID, owner="123")

    def test_search_headers_exact_name_owner_and_all_pages(self):
        client = SignalsClient(key="offline-only")
        client._opener = Mock()
        client._opener.open.side_effect = [Response({"data": [api_row()], "meta": {"total": 2}}),
                                          Response({"data": [api_row("experiment:second")], "meta": {"total": 2}})]
        found = client.find_experiments("CL-26-034", owner="674", limit=None)
        self.assertEqual(len(found["experiments"]), 2)
        self.assertFalse(found["truncated"])
        requests = [call.args[0] for call in client._opener.open.call_args_list]
        self.assertEqual(requests[0].get_header("Accept"), "application/vnd.api+json")
        self.assertEqual(requests[0].get_header("Content-type"), "application/json")
        clauses = json.loads(requests[0].data)["query"]["$and"]
        for field, value in (("name", "CL-26-034"), ("owner", "674")):
            self.assertIn({"$match": {"field": field, "value": value, "mode": "keyword"}}, clauses)
        self.assertIn("page%5Boffset%5D=1", requests[1].full_url)

    def test_search_exposes_limits_and_rejects_server_or_owner_mismatch(self):
        client = SignalsClient(key="offline-only")
        client._json = Mock(return_value={"data": [api_row()], "meta": {"total": 2}})
        self.assertTrue(client.find_experiments(limit=1)["truncated"])
        for response in ({"data": [], "meta": {"query-timed-out": True}},
                         {"data": [], "meta": {"total": 2}},
                         {"data": [api_row(owner="123")], "meta": {"total": 1}}):
            with self.subTest(response=response):
                client._json = Mock(return_value=response)
                with self.assertRaises(SignalsError):
                    client.find_experiments(owner="674")

    def test_request_guards_do_not_send_writes_or_echo_keys(self):
        client = SignalsClient(key="offline-secret")
        client._opener = Mock()
        for path, options in (("//foreign.example/", {}), ("/%2e%2e/other", {}),
                              ("/entities", {"method": "DELETE"}),
                              ("/entities", {"method": "GET", "payload": {}})):
            with self.subTest(path=path, options=options), self.assertRaises(SignalsError):
                client._open(path, **options)
        client._opener.open.assert_not_called()
        client._opener.open.side_effect = HTTPError("https://example.test", 401, "offline-secret", {}, io.BytesIO(b"offline-secret"))
        with self.assertRaises(SignalsError) as caught:
            client.profile()
        self.assertNotIn("offline-secret", str(caught.exception))

    def test_inspect_downloads_no_content_and_distinguishes_unknown_inventory(self):
        for truncated in (False, True):
            client = FakeNotebook(truncated=truncated)
            snapshot = retrieve_experiment(EID, self.folder, mode=INSPECT, client=client, refresh=True)
            self.assertEqual({call[0] for call in client.calls}, {"metadata", "inspect"})
            self.assertTrue((snapshot.folder / "manifest.json").is_file())
            self.assertEqual(snapshot.manifest["status"], "partial" if truncated else "complete")
            self.assertEqual(snapshot.manifest["attachments"]["state"], "unknown" if truncated else "not_requested")

    def test_snapshot_metadata_is_requested_once_for_fresh_reuse_and_refresh(self):
        client = SignalsClient(key="offline-only")
        metadata_url = client.base + "/entities/" + EID
        responses = {
            metadata_url: {"data": api_row()},
            metadata_url + "/children": {"data": [], "meta": {"total": 0}},
            metadata_url + "/layout/pages": {"data": []},
        }
        client._opener = Mock()
        client._opener.open.side_effect = lambda request, **kwargs: Response(
            responses[request.full_url.split("?", 1)[0]])
        first = None
        for refresh, reused in ((False, False), (False, True), (True, False)):
            with self.subTest(refresh=refresh, reused=reused):
                client._opener.open.reset_mock()
                snapshot = retrieve_experiment(EID, self.folder, mode=INSPECT, owner="674",
                                               client=client, refresh=refresh)
                urls = [call.args[0].full_url.split("?", 1)[0]
                        for call in client._opener.open.call_args_list]
                self.assertEqual(urls.count(metadata_url), 1)
                self.assertEqual(len(urls), 1 if reused else 3)
                self.assertEqual(snapshot.reused, reused)
                self.assertEqual(snapshot.manifest["status"], "complete")
                self.assertNotIn("metadata", snapshot.manifest["experiment"])
                self.assertEqual(json.loads((snapshot.folder / "metadata.json").read_text()),
                                 responses[metadata_url])
                if first is None:
                    first = snapshot.folder
                else:
                    self.assertEqual(snapshot.folder == first, reused)

    def test_public_inspection_validates_identity_and_keeps_resolved_record(self):
        client = SignalsClient(key="offline-only")
        metadata = {"data": api_row()}
        client._json = Mock(side_effect=lambda path, **kwargs:
                            {"data": []} if path.endswith("/layout/pages") else metadata)
        client._pages = Mock(return_value={"data": [], "included": [], "truncated": False})
        inventory = client.inspect_experiment(EID, owner="674", max_items=7)
        metadata_path = "/entities/" + EID
        self.assertEqual(sum(call.args[0] == metadata_path for call in client._json.call_args_list), 1)
        self.assertEqual(inventory["metadata"], metadata)
        self.assertNotIn("metadata", inventory["experiment"])
        client._pages.assert_called_once_with(metadata_path + "/children",
                                              params={"order": "layout"}, limit=7)
        resolved = client.get_experiment(EID, owner="674")
        before = copy.deepcopy(resolved)
        client._json.reset_mock()
        self.assertEqual(client._inspect_resolved_experiment(resolved, max_items=7), inventory)
        self.assertEqual(resolved, before)
        self.assertFalse(any(call.args[0] == metadata_path for call in client._json.call_args_list))
        for row in (api_row(owner="123"), api_row(eid="experiment:other")):
            with self.subTest(row=row):
                metadata["data"] = row
                client._pages.reset_mock()
                with self.assertRaises(SignalsError):
                    client.inspect_experiment(EID, owner="674")
                client._pages.assert_not_called()

    def test_notes_omits_original_attachments_and_pdf_embeds_none(self):
        client = FakeNotebook()
        snapshot = retrieve_experiment(EID, self.folder, mode=NOTES, client=client)
        self.assertEqual(snapshot.manifest["status"], "complete")
        self.assertFalse(any(call[0] == "bulk" or call[:2] == ("content", ATTACHMENT) for call in client.calls))
        self.assertEqual(next(call[1] for call in client.calls if call[0] == "pdf")["attachments"], "false")
        self.assertEqual(snapshot.manifest["attachments"]["state"], "not_requested")
        self.assertEqual(snapshot.files_for(ATTACHMENT), {})
        self.assertTrue(snapshot.notes_path.is_file())

    def test_readable_notes_preserve_tables_structure_and_canonical_quantities(self):
        snapshot = retrieve_experiment(EID, self.folder, client=FakeNotebook())
        notes = snapshot.notes_path.read_text(encoding="utf-8")
        for expected in ("1.25 mmol", r"A \| B", 'colspan="2"', "0.00123456789 mol", "1.23 mmol", "sources/"):
            self.assertIn(expected, notes)
        self.assertEqual(snapshot.files_for(TEXT)["original"].read_text(encoding="utf-8"), HTML)
        self.assertEqual(snapshot.manifest.get("render_warnings", []), [])

    def test_embedded_figures_map_local_files_promote_existing_item_and_report_unresolved(self):
        client = FakeNotebook()
        image_eid = "uploadedResource:00000000-0000-0000-0000-000000000007"
        encoded = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jLeYAAAAASUVORK5CYII="
        png = base64.b64decode(encoded)
        html = (f'<p>Observed sample</p><img src="data:image/png;base64,{encoded}" alt="Inline figure">'
                f'<img src="/image/{image_eid}" alt="Resource figure"><img src="missing.png" alt="Unresolved figure">')
        client.originals[TEXT] = (html.encode(), "text/html")
        client.originals[image_eid] = (png, "image/png")
        client.inventory["items"].append({"eid": image_eid, "name": "sample.png", "type": "uploadedResource",
            "role": "attachment", "order": 3, "page": "Main", "status": "metadata_only", "files": {}})
        snapshot = retrieve_experiment(EID, self.folder, client=client)
        mapped = snapshot.files_for(TEXT)
        self.assertEqual(mapped["embedded_1"].read_bytes(), png)
        self.assertEqual(mapped["embedded_2"].read_bytes(), png)
        self.assertNotIn("embedded_3", mapped)
        self.assertEqual(snapshot.files_for(image_eid)["image"], mapped["embedded_2"])
        entries = [item for item in snapshot.manifest["items"] if item["eid"] == image_eid]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["role"], "figure")
        self.assertFalse(any(item.get("eid") == image_eid for item in snapshot.manifest["omitted"]))
        self.assertEqual(snapshot.manifest["status"], "partial")
        self.assertIn("embedded_figure", [failure["operation"] for failure in snapshot.manifest["failures"]])
        self.assertEqual(mapped["original"].read_text(encoding="utf-8"), html)
        self.assertIn("assets/", mapped["html"].read_text(encoding="utf-8"))

    def test_comments_preserve_author_text_timestamp_and_source(self):
        client = FakeNotebook()
        client.comments = {"data": [{"id": "comment:1", "type": "comment", "attributes": {
            "comment": '<p>Repeat the NMR after <strong>30 min</strong>; ask @Example Chemist.</p>',
            "eid": TEXT, "createdAt": "2026-10-20T12:34:00Z", "modifiedAt": "2026-10-20T12:35:00Z"},
            "relationships": {"createdBy": {"data": {"id": "123", "type": "user"}}}}],
            "included": [{"id": "123", "type": "user", "attributes": {"firstName": "Example", "lastName": "Chemist"}}],
            "total": 1, "truncated": False}
        snapshot = retrieve_experiment(EID, self.folder, client=client)
        notes = snapshot.notes_path.read_text(encoding="utf-8")
        for expected in ("Example Chemist", "Repeat the NMR", "30 min", "@Example Chemist", "2026-10-20T12:34:00Z"):
            self.assertIn(expected, notes)
        source = snapshot.folder / snapshot.manifest["files"]["comments"]
        self.assertEqual(json.loads(source.read_text(encoding="utf-8")), client.comments)
        call = next(call for call in client.calls if call[0] == "comments")
        self.assertEqual(call[1], f"/entities/{EID}/comments")
        self.assertEqual(call[2], {"params": {"depth": 100}, "limit": None})

    def test_full_maps_bulk_parts_to_original_files_without_duplicate_download(self):
        client = FakeNotebook()
        image_eid = "imageResource:00000000-0000-0000-0000-000000000008"
        client.originals[image_eid] = (b"\x89PNG\r\n\x1a\nfixture", "image/png")
        client.originals[TEXT] = (f'<p>Figure</p><img src="cid:part_{image_eid}"/>'.encode(), "text/html")
        client.inventory["items"].append({"eid": image_eid, "name": "sample.png", "type": "imageResource",
            "role": "figure", "order": 3, "page": "Main", "status": "metadata_only", "files": {}})
        snapshot = retrieve_experiment(EID, self.folder, mode=FULL, client=client)
        self.assertEqual(snapshot.manifest["status"], "complete")
        self.assertEqual(snapshot.files_for(ATTACHMENT)["original"].read_bytes(), ORIGINALS[ATTACHMENT][0])
        self.assertFalse(any(call[:2] == ("content", ATTACHMENT) for call in client.calls))
        self.assertEqual(snapshot.manifest["attachments"]["state"], "retrieved")
        parts = json.loads((snapshot.folder / snapshot.manifest["files"]["bulk_parts"]).read_text())
        self.assertEqual(snapshot.folder / parts["part_" + ATTACHMENT]["path"], snapshot.files_for(ATTACHMENT)["original"])
        self.assertEqual(snapshot.folder / parts["part_" + image_eid]["path"], snapshot.files_for(image_eid)["image"])
        self.assertEqual(snapshot.files_for(TEXT)["embedded_1"].read_bytes(), client.originals[image_eid][0])

    def test_missing_bulk_part_is_partial_and_preserves_package_for_diagnosis(self):
        snapshot = retrieve_experiment(EID, self.folder, mode=FULL, client=FakeNotebook(missing_part=True))
        self.assertEqual(snapshot.manifest["status"], "partial")
        self.assertIn("bulk_part", [failure["operation"] for failure in snapshot.manifest["failures"]])
        self.assertTrue((snapshot.folder / "bulk/export.mime").is_file())
        self.assertEqual(snapshot.files_for(ATTACHMENT)["original"].read_bytes(), ORIGINALS[ATTACHMENT][0])

    def test_section_failure_preserves_successful_files_and_readable_failure(self):
        for case in ("unavailable", "invalid_encoding", "declared_charset"):
            with self.subTest(case=case):
                client = FakeNotebook(fail_text=case == "unavailable")
                if case != "unavailable":
                    content_type = "text/html; charset=windows-1252" if case == "declared_charset" else "text/html"
                    client.originals[TEXT] = (b"<p>Heat at 25 \xb0C.</p>", content_type)
                snapshot = retrieve_experiment(EID, self.folder / case, client=client)
                self.assertEqual(snapshot.manifest["status"], "complete" if case == "declared_charset" else "partial")
                self.assertTrue(snapshot.files_for(DRAWING)["original"].is_file())
                self.assertTrue(snapshot.pdf_path.is_file())
                notes = snapshot.notes_path.read_text(encoding="utf-8")
                if case == "unavailable":
                    self.assertIn("Text section unavailable", notes)
                elif case == "declared_charset":
                    self.assertIn("25 °C", notes)
                else:
                    self.assertTrue(snapshot.manifest["failures"])
                    self.assertEqual(snapshot.files_for(TEXT)["original"].read_bytes(), client.originals[TEXT][0])
                self.assertEqual(json.loads((snapshot.folder / "manifest.json").read_text()), snapshot.manifest)

    def test_reuse_avoids_content_calls_and_refresh_creates_another_snapshot(self):
        client = FakeNotebook()
        client.experiment.update(digest="unchanged-digest", edited_at="2026-10-20T11:00:00Z")
        first = retrieve_experiment(EID, self.folder, client=client)
        original_manifest = (first.folder / "manifest.json").read_bytes()
        client.calls.clear()
        reused = retrieve_experiment(EID, self.folder, client=client)
        self.assertTrue(reused.reused)
        self.assertEqual(reused.folder, first.folder)
        self.assertEqual(client.calls, [("metadata", EID)])
        refreshed = retrieve_experiment(EID, self.folder, client=client, refresh=True)
        self.assertNotEqual(refreshed.folder, first.folder)
        self.assertFalse(refreshed.reused)
        self.assertEqual((first.folder / "manifest.json").read_bytes(), original_manifest)
        unfinished = retrieve_experiment(EID, self.folder / "interrupted", client=client)
        unfinished.manifest["status"] = "retrieving"
        (unfinished.folder / "manifest.json").write_text(json.dumps(unfinished.manifest), encoding="utf-8")
        client.calls.clear()
        retried = retrieve_experiment(EID, self.folder / "interrupted", client=client)
        self.assertFalse(retried.reused)
        self.assertNotEqual(retried.folder, unfinished.folder)
        self.assertIn(("inspect", EID), client.calls)

    def test_changed_revision_retrieves_updated_content_and_preserves_old_snapshot(self):
        for field, before, after in (("modified_at", "2026-10-20T12:00:00Z", "2026-10-21T12:00:00Z"),
                                     ("digest", "digest-before", "digest-after"),
                                     ("edited_at", "2026-10-20T11:00:00Z", "2026-10-20T11:30:00Z")):
            with self.subTest(field=field):
                client = FakeNotebook()
                client.experiment[field] = before
                folder = self.folder / field
                first = retrieve_experiment(EID, folder, client=client)
                client.experiment[field] = after
                client.originals[TEXT] = (b"<p>Updated experimental notes</p>", "text/html")
                client.calls.clear()
                updated = retrieve_experiment(EID, folder, client=client)
                self.assertFalse(updated.reused)
                self.assertNotEqual(updated.folder, first.folder)
                self.assertEqual(updated.manifest["experiment"][field], after)
                self.assertIn("Updated experimental notes", updated.notes_path.read_text(encoding="utf-8"))
                self.assertEqual(first.files_for(TEXT)["original"].read_text(encoding="utf-8"), HTML)
                self.assertIn(("inspect", EID), client.calls)

    def test_partial_snapshot_is_retried_without_explicit_refresh(self):
        client = FakeNotebook(fail_text=True)
        first = retrieve_experiment(EID, self.folder, client=client)
        self.assertEqual(first.manifest["status"], "partial")
        client.fail_text = False
        client.calls.clear()
        retried = retrieve_experiment(EID, self.folder, client=client)
        self.assertFalse(retried.reused)
        self.assertNotEqual(retried.folder, first.folder)
        self.assertEqual(retried.manifest["status"], "complete")
        self.assertEqual(retried.files_for(TEXT)["original"].read_text(encoding="utf-8"), HTML)
        self.assertIn(("content", TEXT, "html"), client.calls)

    def test_missing_or_empty_modification_time_never_reuses_snapshot(self):
        for index, value in enumerate((None, "", "   ")):
            with self.subTest(value=value):
                client = FakeNotebook()
                client.experiment["modified_at"] = value
                folder = self.folder / str(index)
                first = retrieve_experiment(EID, folder, client=client)
                client.calls.clear()
                second = retrieve_experiment(EID, folder, client=client)
                self.assertFalse(second.reused)
                self.assertNotEqual(second.folder, first.folder)
                self.assertIn(("inspect", EID), client.calls)

    def test_revision_present_on_only_one_side_prevents_reuse(self):
        for field in ("modified_at", "digest", "edited_at"):
            for missing_side in ("saved", "live"):
                with self.subTest(field=field, missing_side=missing_side):
                    client = FakeNotebook()
                    client.experiment[field] = "2026-10-20T12:00:00Z" if field != "digest" else "digest"
                    value = client.experiment[field]
                    if missing_side == "saved":
                        del client.experiment[field]
                    folder = self.folder / (field + missing_side)
                    first = retrieve_experiment(EID, folder, client=client)
                    if missing_side == "saved":
                        client.experiment[field] = value
                    else:
                        del client.experiment[field]
                    second = retrieve_experiment(EID, folder, client=client)
                    self.assertFalse(second.reused)
                    self.assertNotEqual(second.folder, first.folder)

    def test_malformed_cache_entries_do_not_block_live_retrieval(self):
        for index, malformed in enumerate(("{", "[]", '{"schema_version":1,"status":"complete","experiment":null}')):
            with self.subTest(malformed=malformed):
                client = FakeNotebook()
                folder = self.folder / str(index)
                first = retrieve_experiment(EID, folder, client=client)
                (first.folder / "manifest.json").write_text(malformed, encoding="utf-8")
                second = retrieve_experiment(EID, folder, client=client)
                self.assertFalse(second.reused)
                self.assertNotEqual(second.folder, first.folder)
                self.assertEqual(second.manifest["status"], "complete")

    def test_relocated_snapshot_loads_without_credentials_and_resolves_all_paths(self):
        original = retrieve_experiment(EID, self.folder / "first", mode=FULL, client=FakeNotebook())
        relocated = self.folder / "relocated"
        shutil.copytree(original.folder, relocated)
        with patch("SignalsAPI.snapshots.SignalsClient", side_effect=AssertionError("No client needed")):
            snapshot = load_snapshot(relocated / "manifest.json")
        self.assertEqual(snapshot.folder, relocated.resolve())
        paths = list(snapshot.manifest["files"].values()) + [path for item in snapshot.manifest["items"] for path in item["files"].values()]
        for relative in paths:
            self.assertFalse(Path(relative).is_absolute())
            self.assertTrue((relocated / relative).is_file(), relative)
        self.assertEqual(snapshot.files_for(ATTACHMENT)["original"].read_bytes(), ORIGINALS[ATTACHMENT][0])


if __name__ == "__main__":
    unittest.main()

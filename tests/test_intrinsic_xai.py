"""
Tests for the dashboard's BCPNN intrinsic XAI proxy (dashboard/intrinsic_xai.py).

A stub bxai server returns the real response shapes, so no model volume is needed.
Run inside the dashboard image:
    docker compose run --rm --no-deps -v $PWD/tests:/tests dashboard python -m pytest -q /tests/test_intrinsic_xai.py
or with plain unittest:  python /tests/test_intrinsic_xai.py
"""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

KEY = "a" * 64
CALLS = []


class StubBxai(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        CALLS.append(("GET", self.path, self.headers.get("X-API-Key")))
        p = self.path
        if p == "/health":
            return self._send(200, {"status": "ok", "version": "0.1.0", "volume_version": "2026-11-15.1"})
        if p == "/v1/models":
            return self._send(200, [{"id": "uc1", "title": "UC1", "enabled": True, "methods": ["class_evidence"]},
                                    {"id": "uc2", "title": "uc2", "enabled": False, "methods": ["explain_window"]}])
        if p.startswith("/v1/models/uc1/methods"):
            return self._send(200, [{"id": "class_evidence", "params_schema": {"properties": {}}}])
        if p.startswith("/v1/models/uc1/inputs/patch/5/png"):
            return self._send(200, b"\x89PNG-fake", "image/png")
        if p.startswith("/v1/models/uc1/inputs"):
            return self._send(200, {"total": 1, "items": [{"id": 0}], "query": p})
        if p == f"/v1/explanations/{KEY}":
            return self._send(200, self._expl())
        if p == f"/v1/explanations/{KEY}/figures/explanation.png":
            return self._send(200, b"\x89PNG-fig", "image/png")
        return self._send(404, {"error": {"code": "not_found", "message": p}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        CALLS.append(("POST", self.path, body))
        if self.path == "/v1/explain/uc2/explain_window":
            return self._send(202, {"key": KEY, "poll": f"/v1/explanations/{KEY}"})
        if self.path == "/v1/explain/uc1/class_evidence":
            return self._send(200, self._expl())
        return self._send(422, {"error": {"code": "invalid_input", "message": "bad"}})

    @staticmethod
    def _expl():
        return {"key": KEY, "model": "uc1", "method": "class_evidence", "source": "precomputed",
                "summary": {"pred": "concrete"},
                "figures": {"explanation": f"/v1/explanations/{KEY}/figures/explanation.png"},
                "arrays": {"contrib": {"dtype": "float32", "shape": [5], "url": f"/v1/explanations/{KEY}/arrays/contrib.npy"}}}


class IntrinsicProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), StubBxai)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        os.environ["BXAI_API_URL"] = f"http://127.0.0.1:{cls.srv.server_port}"
        os.environ["BXAI_API_KEY"] = "test-key"
        os.environ.setdefault("AUTH_MODE", "legacy")
        sys.path.insert(0, os.environ.get("DASHBOARD_DIR", "/app"))
        import app as dashboard  # noqa: E402
        cls.app = dashboard.app
        cls.app.config["TESTING"] = True

    def client(self, logged_in=True):
        c = self.app.test_client()
        if logged_in:
            with c.session_transaction() as s:
                s["user_id"] = "admin"
                s["username"] = "admin"
                s["roles"] = ["admin"]
        return c

    def test_requires_login(self):
        r = self.client(logged_in=False).get("/api/xai/intrinsic/status")
        self.assertEqual(r.status_code, 401)

    def test_status_lists_models(self):
        r = self.client().get("/api/xai/intrinsic/status")
        d = r.get_json()
        self.assertTrue(d["available"])
        self.assertEqual([m["id"] for m in d["models"]], ["uc1", "uc2"])
        self.assertEqual(d["volume_version"], "2026-11-15.1")

    def test_api_key_forwarded(self):
        self.client().get("/api/xai/intrinsic/uc1/methods")
        self.assertIn(("GET", "/v1/models/uc1/methods", "test-key"), CALLS)

    def test_inputs_filters_query(self):
        d = self.client().get("/api/xai/intrinsic/uc1/inputs?kind=patch&limit=3&evil=1").get_json()
        self.assertIn("kind=patch", d["query"])
        self.assertNotIn("evil", d["query"])

    def test_explain_rewrites_links(self):
        r = self.client().post("/api/xai/intrinsic/uc1/class_evidence", json={"input": {"patch": 5}, "params": {"head": "terrain"}})
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(d["figures"]["explanation"], f"/api/xai/intrinsic/explanations/{KEY}/figures/explanation.png")
        self.assertNotIn("url", d["arrays"]["contrib"])
        sent = [c for c in CALLS if c[0] == "POST"][-1][2]
        self.assertEqual(sent["input"], {"patch": 5})
        self.assertIn("wait_s", sent)

    def test_explain_202_poll_and_figure(self):
        c = self.client()
        r = c.post("/api/xai/intrinsic/uc2/explain_window", json={"input": {"ticker": "AAPL", "end": "2020-03-31"}})
        self.assertEqual(r.status_code, 202)
        poll = r.get_json()["poll"]
        self.assertEqual(poll, f"/api/xai/intrinsic/explanations/{KEY}")
        self.assertEqual(c.get(poll).status_code, 200)
        fig = c.get(f"/api/xai/intrinsic/explanations/{KEY}/figures/explanation.png")
        self.assertEqual(fig.mimetype, "image/png")
        self.assertEqual(fig.data, b"\x89PNG-fig")

    def test_input_png(self):
        r = self.client().get("/api/xai/intrinsic/uc1/inputs/patch/5/png")
        self.assertEqual(r.mimetype, "image/png")

    def test_rejects_bad_names(self):
        c = self.client()
        self.assertEqual(c.get("/api/xai/intrinsic/explanations/not-a-key").status_code, 404)
        self.assertEqual(c.post("/api/xai/intrinsic/UC1/../x", json={}).status_code, 404)
        self.assertEqual(c.get("/api/xai/intrinsic/uc1/inputs/patch/abc/png").status_code, 404)

    def test_error_shape_passthrough(self):
        r = self.client().post("/api/xai/intrinsic/uc1/whole_image", json={})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(r.get_json()["error"]["code"], "invalid_input")

    def test_dashboard_page_renders(self):
        r = self.client().get("/")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn('id="panelBCPNN"', html)
        # One use case per dataset: no tab row; BCPNN mounts inside UC1 / UC2
        self.assertIn('id="ucContext"', html)
        self.assertIn('id="uc1IntrinsicSlot"', html)
        self.assertIn('id="uc2IntrinsicSlot"', html)
        self.assertNotIn('id="tabBCPNN"', html)
        self.assertIn("js/per-sample.js?v=", html)
        js = self.client().get("/static/js/per-sample.js")
        self.assertEqual(js.status_code, 200)
        src = js.get_data(as_text=True)
        self.assertIn("function bxInit()", src)
        self.assertIn("function applyUseCaseView()", src)
        js.close()

    def test_listed_file_with_leading_underscore_resolves(self):
        import app as dashboard_app
        name = "_test_underscore.csv"
        path = os.path.join(dashboard_app.UPLOAD_FOLDER, name)
        with open(path, "w") as fh:
            fh.write("text\nhello\n")
        try:
            self.assertEqual(dashboard_app._resolve_dataset_path(name), path)
            self.assertNotIn("..", dashboard_app._resolve_dataset_path("../etc/passwd"))
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)

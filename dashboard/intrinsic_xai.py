"""
BCPNN intrinsic XAI (NERION methods, served by bxai-backend) for the dashboard.

The browser only talks to these routes; the dashboard forwards to the bxai
service (extra-brain-intrinsic) with the API key, so bxai is never exposed and
the dashboard's login applies. Explanation figure URLs are rewritten to the
proxy below.

Routes (all under /api/xai/intrinsic, all @login_required):
  GET  /status                                   service + model availability
  GET  /<model>/methods                          methods with params/input schemas
  GET  /<model>/inputs?kind=&offset=&limit=      dataset inputs that can be explained
  GET  /<model>/inputs/<kind>/<id>/png           input preview image
  GET  /<model>/showcase                         precomputed cases (D5.5, writeups)
  POST /<model>/<method>                         {input, params} -> explanation (200) or {key, poll} (202)
  GET  /explanations/<key>                       poll a pending explanation
  GET  /explanations/<key>/figures/<name>.png    figure PNG
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, Tuple

import requests
from flask import Blueprint, Response, jsonify, request

from auth import login_required

logger = logging.getLogger(__name__)

BXAI_API_URL = os.environ.get("BXAI_API_URL", "").strip().rstrip("/")
BXAI_API_KEY = os.environ.get("BXAI_API_KEY", "").strip()
# How long one POST waits for a live computation before returning 202 (bxai caps at 60).
BXAI_WAIT_S = float(os.environ.get("BXAI_WAIT_S", "20"))
BXAI_TIMEOUT = float(os.environ.get("BXAI_TIMEOUT", "90"))

PREFIX = "/api/xai/intrinsic"
_NAME = re.compile(r"^[a-z0-9_]{1,40}$")
_KEY = re.compile(r"^[0-9a-f]{16,128}$")

bp = Blueprint("intrinsic_xai", __name__, url_prefix=PREFIX)


def _headers() -> Dict[str, str]:
    h = {"Accept": "application/json"}
    if BXAI_API_KEY:
        h["X-API-Key"] = BXAI_API_KEY
    return h


def _not_configured():
    return jsonify({"error": {"code": "not_configured",
                              "message": "BCPNN intrinsic XAI is not configured (set BXAI_API_URL)."}}), 503


def _valid(*names: str) -> bool:
    return all(_NAME.match(n or "") for n in names)


def _rewrite(expl: Any) -> Any:
    """Point figure links at this dashboard; hide bxai's own array URLs."""
    if not isinstance(expl, dict):
        return expl
    key = expl.get("key")
    figs = expl.get("figures")
    if key and isinstance(figs, dict):
        expl = dict(expl)
        expl["figures"] = {name: f"{PREFIX}/explanations/{key}/figures/{name}.png" for name in figs}
    if isinstance(expl.get("arrays"), dict):
        expl["arrays"] = {name: {k: v for k, v in meta.items() if k != "url"}
                          for name, meta in expl["arrays"].items() if isinstance(meta, dict)}
    return expl


def _forward(method: str, path: str, *, json_body: Dict = None, params: Dict = None,
             timeout: float = None) -> Tuple[Any, int]:
    """Call bxai and return (json-or-text, status) without raising."""
    url = f"{BXAI_API_URL}{path}"
    try:
        resp = requests.request(method, url, json=json_body, params=params, headers=_headers(),
                                timeout=timeout or BXAI_TIMEOUT)
    except requests.RequestException as e:
        logger.warning("bxai %s %s failed: %s", method, path, e)
        return {"error": {"code": "unavailable", "message": "BCPNN intrinsic XAI service is not reachable."}}, 503
    try:
        body = resp.json()
    except ValueError:
        body = {"error": {"code": "bad_response", "message": resp.text[:300]}}
    return body, resp.status_code


def _stream_png(path: str):
    if not BXAI_API_URL:
        return _not_configured()
    try:
        resp = requests.get(f"{BXAI_API_URL}{path}", headers=_headers(), timeout=BXAI_TIMEOUT)
    except requests.RequestException:
        return jsonify({"error": {"code": "unavailable", "message": "service not reachable"}}), 503
    if resp.status_code != 200:
        return Response(resp.content, status=resp.status_code, mimetype="application/json")
    return Response(resp.content, mimetype="image/png", headers={"Cache-Control": "private, max-age=86400"})


@bp.route("/status")
@login_required
def status():
    if not BXAI_API_URL:
        return jsonify({"configured": False, "available": False, "models": []})
    health, code = _forward("GET", "/health", timeout=5)
    if code != 200:
        return jsonify({"configured": True, "available": False, "models": [], "error": health})
    models, mcode = _forward("GET", "/v1/models", timeout=10)
    return jsonify({
        "configured": True,
        "available": True,
        "version": health.get("version"),
        "volume_version": health.get("volume_version"),
        "models": models if mcode == 200 else [],
    })


@bp.route("/<model>/methods")
@login_required
def methods(model):
    if not BXAI_API_URL:
        return _not_configured()
    if not _valid(model):
        return jsonify({"error": {"code": "not_found", "message": "unknown model"}}), 404
    body, code = _forward("GET", f"/v1/models/{model}/methods")
    return jsonify(body), code


@bp.route("/<model>/inputs")
@login_required
def inputs(model):
    if not BXAI_API_URL:
        return _not_configured()
    if not _valid(model):
        return jsonify({"error": {"code": "not_found", "message": "unknown model"}}), 404
    allowed = ("kind", "offset", "limit", "label", "pred", "correct", "image", "split",
               "terrain", "foothold", "scenario")
    params = {k: request.args[k] for k in allowed if k in request.args}
    body, code = _forward("GET", f"/v1/models/{model}/inputs", params=params)
    return jsonify(body), code


@bp.route("/<model>/inputs/<kind>/<input_id>/png")
@login_required
def input_png(model, kind, input_id):
    if not _valid(model, kind) or not re.match(r"^[0-9]{1,7}$", input_id):
        return jsonify({"error": {"code": "not_found", "message": "unknown input"}}), 404
    return _stream_png(f"/v1/models/{model}/inputs/{kind}/{input_id}/png")


@bp.route("/<model>/showcase")
@login_required
def showcase(model):
    if not BXAI_API_URL:
        return _not_configured()
    if not _valid(model):
        return jsonify({"error": {"code": "not_found", "message": "unknown model"}}), 404
    body, code = _forward("GET", f"/v1/models/{model}/showcase")
    return jsonify(body), code


@bp.route("/<model>/<method>", methods=["POST"])
@login_required
def explain(model, method):
    if not BXAI_API_URL:
        return _not_configured()
    if not _valid(model, method):
        return jsonify({"error": {"code": "not_found", "message": "unknown model or method"}}), 404
    data = request.get_json(silent=True) or {}
    payload: Dict[str, Any] = {"params": data.get("params") or {}}
    if data.get("input") is not None:
        payload["input"] = data["input"]
    payload["wait_s"] = max(0.0, min(BXAI_WAIT_S, 60.0))
    body, code = _forward("POST", f"/v1/explain/{model}/{method}", json_body=payload,
                          timeout=payload["wait_s"] + 30)
    if code == 202 and isinstance(body, dict) and body.get("key"):
        body = {"key": body["key"], "poll": f"{PREFIX}/explanations/{body['key']}"}
    return jsonify(_rewrite(body)), code


@bp.route("/explanations/<key>")
@login_required
def explanation(key):
    if not BXAI_API_URL:
        return _not_configured()
    if not _KEY.match(key):
        return jsonify({"error": {"code": "not_found", "message": "unknown key"}}), 404
    body, code = _forward("GET", f"/v1/explanations/{key}")
    return jsonify(_rewrite(body)), code


@bp.route("/explanations/<key>/figures/<name>.png")
@login_required
def figure(key, name):
    if not _KEY.match(key) or not _valid(name):
        return jsonify({"error": {"code": "not_found", "message": "unknown figure"}}), 404
    return _stream_png(f"/v1/explanations/{key}/figures/{name}.png")

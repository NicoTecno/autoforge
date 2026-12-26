"""AutoForge: servidor web local. Escucha SOLO en 127.0.0.1."""
from __future__ import annotations

import difflib

from flask import Flask, abort, jsonify, render_template, request

from config import PROJECTS_DIR, load_settings, save_settings
from llm import LLMError, clip, list_models
from pipeline import JOBS, BusyError, validate_plan
from store import Project

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


def _project(slug: str) -> Project:
    if not Project.exists(slug):
        abort(404, description="Proyecto inexistente")
    return Project(slug)


def _state(p: Project) -> dict:
    d = p.data
    return {"slug": p.slug, "name": d["name"], "idea": d["idea"], "plan": d["plan"], "agents": d["agents"],
            "status": d["status"], "stage_status": d.get("stage_status", {}), "job": JOBS.info(p.slug)}


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(409)
def _err(e):
    return jsonify({"error": getattr(e, "description", str(e))}), e.code


@app.after_request
def _headers(resp):
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@app.get("/")
def index():
    return render_template("index.html")


# -- ajustes ------------------------------------------------------------------------------
@app.get("/api/settings")
def get_settings():
    return jsonify(load_settings())


@app.put("/api/settings")
def put_settings():
    try:
        return jsonify(save_settings(request.get_json(force=True)))
    except (TypeError, ValueError) as exc:
        abort(400, description=f"Ajuste inválido: {exc}")


@app.post("/api/settings/test")
def test_settings():
    try:
        return jsonify({"ok": True, "models": list_models(load_settings())})
    except LLMError as exc:
        return jsonify({"ok": False, "error": str(exc)})


# -- proyectos ----------------------------------------------------------------------------
@app.get("/api/projects")
def projects():
    return jsonify(Project.list_all())


@app.post("/api/projects")
def new_project():
    name = str((request.get_json(force=True) or {}).get("name", "")).strip()
    if not name:
        abort(400, description="Poné un nombre para el proyecto.")
    return jsonify(_state(Project.create(name)))


@app.get("/api/projects/<slug>")
def project_state(slug):
    return jsonify(_state(_project(slug)))


@app.put("/api/projects/<slug>/idea")
def put_idea(slug):
    p = _project(slug)
    new = str((request.get_json(force=True) or {}).get("idea", ""))
    old = p.data["idea"]
    if new != old:
        p.set(idea=new)
        diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "antes", "ahora"))
        p.emit("idea", "Usuario: idea editada", {"diff": clip(diff, 20000), "idea": new}, actor="usuario")
    return jsonify(_state(p))


@app.put("/api/projects/<slug>/plan")
def put_plan(slug):
    p = _project(slug)
    try:
        plan = validate_plan((request.get_json(force=True) or {}).get("plan"))
    except ValueError as exc:
        abort(400, description=f"Plan inválido: {exc}")
    p.set(plan=plan, stage_status={})
    p.emit("plan", "Usuario: plan editado", {"plan": plan}, actor="usuario")
    return jsonify(_state(p))


@app.put("/api/projects/<slug>/agents/<role>")
def put_agent(slug, role):
    p = _project(slug)
    if role not in {a["role"] for a in p.data["agents"]}:
        abort(404, description="Agente inexistente")
    p.set_agent_prompt(role, str((request.get_json(force=True) or {}).get("prompt", "")), actor="usuario")
    return jsonify(_state(p))


@app.get("/api/projects/<slug>/files")
def files(slug):
    return jsonify(_project(slug).list_files())


@app.get("/api/projects/<slug>/file")
def get_file(slug):
    try:
        return jsonify({"path": request.args.get("path", ""), "content": _project(slug).read_file(request.args.get("path", ""))})
    except (ValueError, OSError) as exc:
        abort(404, description=str(exc))


@app.put("/api/projects/<slug>/file")
def put_file(slug):
    body = request.get_json(force=True) or {}
    try:
        _project(slug).write_file(str(body.get("path", "")), str(body.get("content", "")), "usuario", "edición manual")
    except ValueError as exc:
        abort(400, description=str(exc))
    return jsonify({"ok": True})


# -- ejecución ----------------------------------------------------------------------------
def _start(slug, kind):
    p = _project(slug)
    try:
        JOBS.start(p, kind, load_settings())
    except BusyError as exc:
        abort(409, description=str(exc))
    return jsonify(_state(p))


@app.post("/api/projects/<slug>/process")
def process(slug):
    return _start(slug, "process")


@app.post("/api/projects/<slug>/build")
def build(slug):
    return _start(slug, "build")


@app.post("/api/projects/<slug>/stop")
def stop(slug):
    _project(slug)
    return jsonify({"stopping": JOBS.stop(slug)})


@app.get("/api/projects/<slug>/log")
def get_log(slug):
    text, offset = _project(slug).read_log(int(request.args.get("offset", -1)))
    return jsonify({"text": text, "offset": offset})


@app.get("/api/projects/<slug>/history")
def history(slug):
    return jsonify(_project(slug).events(int(request.args.get("since", 0))))


@app.get("/api/projects/<slug>/llm/<int:n>")
def llm_call(slug, n):
    call = _project(slug).read_llm(n)
    if call is None:
        abort(404, description="Llamada inexistente")
    return jsonify(call)


if __name__ == "__main__":
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    print("AutoForge en http://127.0.0.1:5001  (Ctrl+C para detener)")
    app.run(host="127.0.0.1", port=5001, debug=False, threaded=True)

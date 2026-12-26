"""Pipeline de AutoForge: idea -> plan -> agentes -> tests -> construir y reparar en bucle."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from edits import apply_patch, extract_cause, parse_edits, single_code_block
from llm import LLMAborted, LLMBadRequest, LLMEmpty, LLMError, LLMLoop, LLMStall, chat, clip, parse_json
from logan import analyze_log
from prompts import AGENT_DEFS, FORMAT_EDITS, FORMAT_FILES, PLAN_SCHEMA
from store import Project


class Stopped(Exception):
    pass


class BusyError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------
# Contexto de ejecución
# ---------------------------------------------------------------------------------------
ATTEMPTS = (
    {"label": "configuración normal", "settings": {}, "extra": {}},
    {"label": "sin thinking y con penalización por repetición", "settings": {"no_think": True},
     "extra": {"frequency_penalty": 0.3}},
    {"label": "otra temperatura y penalización mayor", "settings": {"no_think": True},
     "extra": {"frequency_penalty": 0.6}, "temperature": 0.6},
)


class Ctx:
    def __init__(self, project: Project, settings: dict, stop_event: threading.Event, info: dict | None = None):
        self.project, self.settings, self.stop_event = project, settings, stop_event
        self.info = info if info is not None else {}

    def check_stop(self) -> None:
        if self.stop_event.is_set():
            raise Stopped()

    def log(self, msg: str) -> None:
        self.project.log(msg)

    def budget(self) -> int:
        """Caracteres disponibles para el prompt (≈3 caracteres por token)."""
        return max(3000, (self.settings["context_tokens"] - self.settings["max_tokens"] - 700) * 3)

    def system_prompt(self, role: str) -> str:
        try:
            return self.project.agent_prompt(role)
        except RuntimeError:
            return next(base for r, _, base in AGENT_DEFS if r == role)

    def sleep(self, seconds: int) -> None:
        for _ in range(seconds):
            self.check_stop()
            time.sleep(1)

    def call(self, role: str, user: str, *, temperature=None, max_tokens=None):
        """Una llamada al modelo con escalera de reintentos: normal -> sin thinking + penalización por
        repetición -> otra temperatura. Si el prompt no entra, se recorta; si LM Studio no responde, espera."""
        self.check_stop()
        user = clip(user, self.budget())
        system = self.system_prompt(role)
        last_exc: Exception | None = None
        conn_tries, i = 0, 0
        while i < len(ATTEMPTS):
            att = ATTEMPTS[i]
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            self.log(f"→ [{role}] consultando al modelo ({len(user)} caracteres)"
                     + ("" if i == 0 else f" — intento {i + 1}/{len(ATTEMPTS)}: {att['label']}") + "...")
            t0 = time.time()
            try:
                text = chat(messages, {**self.settings, **att["settings"]},
                            temperature=att.get("temperature", temperature), max_tokens=max_tokens,
                            should_stop=self.stop_event.is_set, extra=att["extra"])
                break
            except LLMAborted:
                raise Stopped() from None
            except (LLMEmpty, LLMStall, LLMLoop) as exc:
                last_exc = exc
                self.log(f"  ⚠ {exc}")
                i += 1
                cool = int(self.settings.get("abort_cooldown", 0))
                if cool and i < len(ATTEMPTS):
                    self.log(f"  espero {cool}s para que LM Studio termine de cancelar la generación...")
                    self.sleep(cool)
            except LLMBadRequest as exc:
                last_exc = exc
                user = clip(user, int(len(user) * 0.6))
                self.log(f"  ⚠ {exc}; recorto el prompt a {len(user)} caracteres y reintento")
                i += 1
            except LLMError as exc:          # LM Studio caído, ocupado o reiniciándose
                conn_tries += 1
                if conn_tries > 3:
                    raise
                wait = 5 * 2 ** (conn_tries - 1)
                self.log(f"  ⚠ {exc}; espero {wait}s y reintento ({conn_tries}/3)")
                self.sleep(wait)
        else:
            raise LLMError(f"{last_exc}. Probá en LM Studio: Max Concurrent Predictions = 1, Unified KV Cache "
                           "apagado, revisá que la VRAM no se desborde (Administrador de tareas) o desactivá "
                           "el razonamiento del modelo.") from last_exc
        dt = time.time() - t0
        n = self.project.record_llm(role, messages, text, dt)
        self.log(f"← [{role}] {dt:.0f}s, {len(text)} caracteres (llamada #{n})")
        self.project.emit("llm", f"{role}: llamada #{n} ({dt:.0f}s)", {"call": n, "role": role}, actor=role)
        return text, n

    def json_call(self, role: str, user: str, validate=None, tries: int = 3):
        feedback = ""
        for i in range(tries):
            text, _ = self.call(role, user + feedback)
            try:
                obj = parse_json(text)
                return validate(obj) if validate else obj
            except ValueError as exc:
                self.log(f"  respuesta inválida ({exc}); reintento {i + 1}/{tries}")
                feedback = (f"\n\nTU RESPUESTA ANTERIOR NO FUE VÁLIDA: {exc}.\n"
                            "Respondé SOLO con el JSON corregido.")
        raise RuntimeError(f"El rol '{role}' no devolvió un JSON válido tras {tries} intentos.")

    def progress(self, **kw) -> None:
        self.info.update(kw)


# ---------------------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------------------
def _clean_path(p) -> str:
    p = re.sub(r"^(\./)+", "", str(p or "").replace("\\", "/").strip())
    if not p or p.startswith("/") or ".." in p.split("/") or re.match(r"^[A-Za-z]:", p):
        raise ValueError(f"ruta inválida en el plan: {p!r}")
    return p


def validate_plan(obj) -> dict:
    if not isinstance(obj, dict):
        raise ValueError("el plan debe ser un objeto JSON")

    def norm(items, name):
        if not isinstance(items, list) or not items:
            raise ValueError(f"falta la lista '{name}'")
        out = []
        for it in items:
            it = {"path": it} if isinstance(it, str) else dict(it)
            it["path"] = _clean_path(it.get("path"))
            out.append(it)
        return out

    files, tests = norm(obj.get("files"), "files"), norm(obj.get("tests"), "tests (hace falta al menos un test)")
    for t in tests:
        if "/" in t["path"] or not Path(t["path"]).name.startswith("test_") or not t["path"].endswith(".py"):
            raise ValueError(f"el test '{t['path']}' debe estar en la raíz y llamarse test_*.py")
    fpaths, tpaths = {f["path"] for f in files}, {t["path"] for t in tests}
    stages = []
    for st in obj.get("stages") or []:
        sf = [_clean_path(x) for x in st.get("files", [])]
        stt = [_clean_path(x) for x in st.get("tests", [])]
        unknown = [x for x in sf if x not in fpaths] + [x for x in stt if x not in tpaths]
        if unknown:
            raise ValueError(f"la etapa '{st.get('name')}' menciona archivos que no están en files/tests: {unknown}")
        if sf and stt:
            stages.append({"name": str(st.get("name") or f"etapa{len(stages) + 1}"), "files": sf, "tests": stt})
    if not stages:
        stages = [{"name": "principal", "files": sorted(fpaths), "tests": sorted(tpaths)}]
    return {"summary": str(obj.get("summary", "")),
            "requirements": [str(r) for r in (obj.get("requirements") or [])],
            "files": files, "tests": tests, "stages": stages, "notes": str(obj.get("notes", "")),
            "blueprints": obj["blueprints"] if isinstance(obj.get("blueprints"), dict) else {}}


def api_overview(plan: dict) -> str:
    lines = []
    for f in plan["files"]:
        lines.append(f"- {f['path']}: {f.get('purpose', '')}")
        for a in f.get("api") or []:
            lines.append(f"    {a}")
    return "\n".join(lines)


def _rules_validator(obj):
    if not isinstance(obj, dict):
        raise ValueError("debe ser un objeto JSON con una clave por rol")
    return obj


def process_idea(ctx: Ctx) -> None:
    p = ctx.project
    idea = p.data["idea"].strip()
    if not idea:
        raise RuntimeError("Escribí la idea primero.")
    ctx.log("══ Paso 1/3: el arquitecto arma el plan ══")
    plan = ctx.json_call("architect", f"IDEA DEL USUARIO:\n{idea}\n\n{PLAN_SCHEMA}", validate_plan)
    p.set(plan=plan, stage_status={})
    p.emit("plan", f"Plan generado: {len(plan['files'])} archivos, {len(plan['stages'])} etapas",
           {"plan": plan}, actor="architect")

    ctx.log("══ Paso 2/3: se preparan los agentes con reglas específicas ══")
    plan_json = json.dumps(plan, ensure_ascii=False, indent=1)
    try:
        rules = ctx.json_call(
            "architect",
            f"PLAN:\n{plan_json}\n\nEscribí reglas ESPECÍFICAS de este proyecto (5 a 8 por rol: APIs exactas, "
            "casos borde, trampas probables, convenciones) para los roles tester, developer, diagnostician "
            "y repairer. Las reglas NO pueden contradecir las reglas base de cada rol ni pedir verificar "
            "algo que el plan no define (por ejemplo, un mensaje de error que no figura en la 'api'). "
            'Respondé SOLO JSON: {"tester": "- regla\\n- regla", "developer": "...", '
            '"diagnostician": "...", "repairer": "..."}', _rules_validator, tries=2)
    except RuntimeError:
        rules = {}
        ctx.log("  no pude generar reglas específicas; uso los prompts base")
    for role, name, base in AGENT_DEFS:
        extra = rules.get(role, "")
        if isinstance(extra, list):
            extra = "\n".join(f"- {x}" for x in extra)
        extra = str(extra).strip()
        prompt = base + (f"\n\nREGLAS ESPECÍFICAS DEL PROYECTO:\n{extra}" if extra and role != "architect" else "")
        p.set_agent_prompt(role, prompt, actor="architect", name=name)

    ctx.log("══ Paso 3/3: el tester escribe los tests (TDD) ══")
    for t in plan["tests"]:
        write_tests(ctx, plan, plan_json, t)
    p.set(status="listo_para_construir")
    ctx.log("✔ Listo. Revisá plan, agentes y tests; después tocá 'Construir y corregir'.")


# ---------------------------------------------------------------------------------------
# Contrato: la API del plan manda. Se verifica sin LLM que tests y código la respeten.
# ---------------------------------------------------------------------------------------
def parse_api(plan: dict) -> dict:
    """nombre de función -> firma del plan (parámetros posicionales, obligatorios, etc.)."""
    out = {}
    for f in plan["files"]:
        for line in f.get("api") or []:
            line = str(line)
            if not re.match(r"(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(", line) or re.search(r"\(\s*self\b", line):
                continue
            src = line.split("#")[0].strip().rstrip(":")
            try:
                fn = ast.parse(src + ":\n    pass").body[0]
            except SyntaxError:
                continue
            a = fn.args
            pos = [x.arg for x in a.posonlyargs + a.args]
            out[fn.name] = {"file": f["path"], "sig": src, "pos": pos, "kwonly": [x.arg for x in a.kwonlyargs],
                            "required": len(pos) - len(a.defaults), "varargs": bool(a.vararg),
                            "varkw": bool(a.kwarg)}
    return out


def check_tests_contract(plan: dict, test_src: str) -> list[str]:
    """Llamadas en los tests que no respetan la firma de la API del plan (cantidad o nombre de argumentos)."""
    api = parse_api(plan)
    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        return []
    modules = {Path(f["path"]).stem for f in plan["files"]}
    local = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name):
            name = fn.id
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in modules:
            name = fn.attr
        else:
            continue
        spec = api.get(name)
        if not spec or (isinstance(fn, ast.Name) and name in local):
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            continue
        given, kws = len(node.args), [k.arg for k in node.keywords]
        known = spec["pos"] + spec["kwonly"]
        why = None
        if given > len(spec["pos"]) and not spec["varargs"]:
            why = f"le pasa {given} argumentos posicionales y la firma solo acepta {len(spec['pos'])}"
        elif [k for k in kws if k not in known] and not spec["varkw"]:
            why = f"usa argumentos con nombre inexistentes: {[k for k in kws if k not in known]}"
        elif not spec["varargs"] and not spec["varkw"] and \
                spec["required"] - given - len([k for k in kws if k in spec["pos"][given:]]) > 0:
            why = "le faltan argumentos obligatorios"
        if why:
            problems.append(f"línea {node.lineno}: {name}(...) {why}. Firma del plan: {spec['sig']}")
    return problems


def check_api_conformance(plan: dict, rel: str, code: str) -> list[str]:
    """Funciones de `rel` cuyos parámetros difieren de la firma del plan."""
    api = parse_api(plan)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    problems = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spec = api.get(node.name)
            if spec and spec["file"] == rel:
                have = [x.arg for x in node.args.posonlyargs + node.args.args]
                if have != spec["pos"]:
                    problems.append(f"{node.name} tiene los parámetros ({', '.join(have)}) pero el plan define "
                                    f"({', '.join(spec['pos'])}); la firma del plan no se cambia: {spec['sig']}")
    return problems



def write_tests(ctx: Ctx, plan: dict, plan_json: str, t: dict, current: str = "", problems: list | None = None) -> None:
    """Escribe (o corrige, si se pasa `current` + `problems`) un archivo de tests, verificando el contrato."""
    user = (f"PLAN:\n{plan_json}\n\nEscribí el archivo de tests '{t['path']}'. "
            f"Cubre: {t.get('covers', '')}\n\n{FORMAT_FILES}")
    if current:
        user += (f"\n\nARCHIVO ACTUAL (tiene errores):\n```python\n{current}\n```\n"
                 "ERRORES A CORREGIR (las firmas del plan son la ley; no debilites ni borres tests, corregí las llamadas):\n"
                 + "\n".join(f"- {x}" for x in problems or []))
    feedback = ""
    for attempt in range(3):
        text, _n = ctx.call("tester", user + feedback)
        edits = parse_edits(text)
        pick = next((e for e in edits if e["path"] == t["path"] and e["kind"] == "full"), None)
        if pick is None and len(edits) == 1 and edits[0]["kind"] == "full":
            pick = edits[0]
        content = pick["content"] if pick else single_code_block(text)
        try:
            if not content:
                raise ValueError("no encontré un bloque de código con el archivo")
            compile(content, t["path"], "exec")
        except (SyntaxError, ValueError) as exc:
            msg = exc.msg if isinstance(exc, SyntaxError) else str(exc)
            ctx.log(f"  tests inválidos ({msg}); reintento")
            feedback = f"\n\nTU ARCHIVO ANTERIOR TENÍA UN ERROR: {msg}. Devolvelo completo y corregido."
            continue
        bad = check_tests_contract(plan, content)
        if bad and attempt < 2:
            ctx.log(f"  los tests no respetan el contrato del plan ({len(bad)} llamadas); reintento")
            feedback = ("\n\nTU ARCHIVO ANTERIOR NO RESPETA LAS FIRMAS DEL PLAN:\n" + "\n".join(f"- {x}" for x in bad)
                        + "\nDevolvelo completo y corregido.")
            continue
        if bad:
            ctx.log("  ⚠ los tests siguen sin respetar el contrato; los dejo y se corregirán al construir")
        ctx.project.write_file(t["path"], content, "tester", "corrección de tests" if current else "tests iniciales (TDD)")
        return
    raise RuntimeError(f"El tester no pudo producir {t['path']} como Python válido.")


def fix_tests_if_needed(ctx: Ctx, stage: dict) -> bool:
    """Si algún test viola la API del plan, lo corrige con el tester. Devuelve True si cambió algo."""
    p, plan = ctx.project, ctx.project.data["plan"]
    plan_json = json.dumps({k: v for k, v in plan.items() if k != "blueprints"}, ensure_ascii=False, indent=1)
    changed = False
    for t in stage["tests"]:
        if not (p.workspace / t).exists():
            continue
        current = p.read_file(t)
        bad = check_tests_contract(plan, current)
        if not bad:
            continue
        ctx.log(f"  ⚠ {t} contradice la API del plan: {len(bad)} llamadas; lo corrijo con el tester")
        spec = next((x for x in plan["tests"] if x["path"] == t), {"path": t})
        write_tests(ctx, plan, plan_json, spec, current=current, problems=bad)
        p.emit("reparacion", f"Tests corregidos: {t}", {"problems": bad, "applied": [t], "rewrite": False,
                                                          "tests": True}, actor="tester")
        changed = True
    return changed


# ---------------------------------------------------------------------------------------
# Entorno y ejecución de tests
# ---------------------------------------------------------------------------------------
def python_exe(ctx: Ctx):
    if not ctx.settings["use_venv"]:
        return Path(sys.executable)
    return ctx.project.dir / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure_env(ctx: Ctx) -> None:
    p = ctx.project
    py = python_exe(ctx)
    if ctx.settings["use_venv"] and not py.exists():
        ctx.log("Creando entorno virtual del proyecto (solo la primera vez)...")
        done = subprocess.run([sys.executable, "-m", "venv", str(p.dir / ".venv")],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError("No pude crear el entorno virtual: " + (done.stdout + done.stderr)[-500:])
    reqs = p.data["plan"]["requirements"]
    if not reqs:
        return
    text = "\n".join(reqs) + "\n"
    p.write_file("requirements.txt", text, "sistema", "dependencias del plan")
    digest = hashlib.sha1(text.encode()).hexdigest()
    if digest == p.data.get("env_hash"):
        return
    if not ctx.settings["use_venv"]:
        ctx.log("⚠ use_venv está apagado: no instalo dependencias; asegurate de tenerlas: " + ", ".join(reqs))
        return
    ctx.log("Instalando dependencias: " + ", ".join(reqs))
    done = subprocess.run([str(py), "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                          cwd=p.workspace, capture_output=True, text=True, timeout=900)
    if done.returncode != 0:
        raise RuntimeError("pip install falló:\n" + (done.stdout + done.stderr)[-1200:])
    p.set(env_hash=digest)


def syntax_error_log(rel: str, exc: SyntaxError) -> str:
    return (f'Traceback (most recent call last):\n  File "{rel}", line {exc.lineno or 0}, in <module>\n'
            f"SyntaxError: {exc.msg}\n")


def run_stage_tests(ctx: Ctx, stage: dict) -> tuple[bool, str]:
    p = ctx.project
    rels = stage["files"] + stage["tests"]
    missing = [r for r in rels if not (p.workspace / r).exists()]
    if missing:
        return False, f"FileNotFoundError: faltan archivos: {missing}\n"
    for rel in rels:
        if rel.endswith(".py"):
            try:
                compile((p.workspace / rel).read_text("utf-8"), rel, "exec")
            except SyntaxError as exc:
                return False, syntax_error_log(rel, exc)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    cmd = [str(python_exe(ctx)), "-m", "unittest", "-f", *[Path(t).stem for t in stage["tests"]]]
    try:
        done = subprocess.run(cmd, cwd=p.workspace, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=300, env=env)
    except subprocess.TimeoutExpired:
        return False, "TimeoutError: los tests tardaron más de 300 s (¿bucle infinito?)\n"
    out = done.stdout + done.stderr
    if done.returncode == 0 and re.search(r"Ran 0 tests|NO TESTS RAN", out):
        return False, "Error: no se ejecutó ningún test\n" + out
    return done.returncode == 0, out[-60000:]


# ---------------------------------------------------------------------------------------
# Construcción y reparación
# ---------------------------------------------------------------------------------------
def _section(title: str, body: str) -> str:
    return f"### {title}\n```\n{body}\n```"


def generate_file_whole(ctx: Ctx, stage: dict, rel: str) -> None:
    p, plan = ctx.project, ctx.project.data["plan"]
    spec = next((f for f in plan["files"] if f["path"] == rel), {"path": rel})
    share = ctx.budget() // 3
    tests = "\n\n".join(_section(t, clip(p.read_file(t), share)) for t in stage["tests"] if (p.workspace / t).exists())
    done = "\n\n".join(_section(f, clip(p.read_file(f), share)) for f in stage["files"]
                       if f != rel and (p.workspace / f).exists())
    user = (f"PLAN (archivos y APIs):\n{api_overview(plan)}\n\nTESTS que debe pasar tu código:\n{tests}\n\n"
            f"ARCHIVOS YA ESCRITOS:\n{done or '(ninguno)'}\n\n"
            f"Escribí SOLO el archivo '{rel}'. Propósito: {spec.get('purpose', '')}\n"
            f"API obligatoria: {json.dumps(spec.get('api', []), ensure_ascii=False)}\n\n{FORMAT_FILES}")
    text, _ = ctx.call("developer", user)
    edits = parse_edits(text)
    pick = next((e for e in edits if e["path"] == rel and e["kind"] == "full"), None)
    if pick is None and len(edits) == 1 and edits[0]["kind"] == "full":
        pick = edits[0]
    content = pick["content"] if pick else single_code_block(text)
    if not content:
        raise RuntimeError(f"El desarrollador no devolvió código para {rel}.")
    p.write_file(rel, content, "developer", f"primera versión de {rel}")


# ---------------------------------------------------------------------------------------
# Generación por unidades: el arquitecto parte cada archivo en funciones con un mapa de
# dependencias; el developer escribe UNA por llamada (prompts chicos, respuestas cortas).
# ---------------------------------------------------------------------------------------
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

BLUEPRINT_PROMPT = (
    "Descomponé el archivo «{rel}» en UNIDADES pequeñas: funciones, clases o constantes de nivel superior, "
    "cada una de menos de 40 líneas. Reglas:\n"
    "- Cada función/clase pública de la API del plan es una unidad con EXACTAMENTE ese nombre.\n"
    "- Partí la lógica en helpers privados (_nombre) chicos y con una sola tarea.\n"
    "- depends_on: nombres de unidades de ESTE archivo que esa unidad llama o necesita al definirse. Sin ciclos.\n"
    "- imports: líneas de import completas que necesita el archivo (stdlib o dependencias del plan).\n"
    "- signature: la firma exacta (def nombre(args) -> tipo), o NOMBRE = valor para constantes.\n"
    'Respondé SOLO este JSON: {{"imports": ["import re"], "units": [{{"name": "...", "kind": '
    '"function|class|constant", "signature": "...", "does": "qué hace, en una frase", "depends_on": ["otra"]}}]}}'
)


def validate_blueprint(obj, spec: dict) -> dict:
    if not isinstance(obj, dict):
        raise ValueError("el mapa debe ser un objeto JSON con 'imports' y 'units'")
    imports = []
    for line in obj.get("imports") or []:
        line = str(line).strip()
        try:
            tree = ast.parse(line)
        except SyntaxError:
            continue
        if tree.body and all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in tree.body):
            imports.append(line)
    units, seen = [], set()
    for u in obj.get("units") or []:
        if not isinstance(u, dict):
            continue
        name = str(u.get("name", "")).strip()
        if not IDENT.match(name) or name in seen:
            continue
        seen.add(name)
        units.append({"name": name, "kind": str(u.get("kind") or "function"),
                      "signature": str(u.get("signature") or name), "does": str(u.get("does") or ""),
                      "depends_on": [d for d in (u.get("depends_on") or []) if isinstance(d, str)]})
    for line in spec.get("api") or []:      # toda la API pública del plan tiene que estar en el mapa
        line = str(line)
        m = re.match(r"(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", line)
        if m and not re.search(r"\(\s*self\b", line) and m.group(1) not in seen:
            seen.add(m.group(1))
            units.append({"name": m.group(1), "kind": "class" if line.startswith("class") else "function",
                          "signature": line.split("#")[0].strip(), "does": spec.get("purpose", ""), "depends_on": []})
    if not units:
        raise ValueError("el mapa no tiene unidades válidas")
    for u in units:
        u["depends_on"] = [d for d in dict.fromkeys(u["depends_on"]) if d in seen and d != u["name"]]
    return {"imports": imports, "units": units}


def order_units(units: list[dict]) -> list[dict]:
    """Orden topológico estable (las dependencias primero). Si hay un ciclo, el resto sigue en orden original."""
    done, out, pending = set(), [], list(units)
    while pending:
        ready = next((u for u in pending if all(d in done for d in u["depends_on"])), None)
        if ready is None:
            out.extend(pending)
            break
        out.append(ready)
        done.add(ready["name"])
        pending.remove(ready)
    return out


def _defined_names(tree: ast.Module) -> set[str]:
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def split_unit_code(code: str, expected: str, others: set[str], dropped: list | None = None) -> tuple[list[str], str]:
    """Separa los imports del cuerpo y valida que la unidad defina lo esperado. Si el modelo copió además
    otras unidades (típico: repite la dependencia que le mostramos), esas copias se descartan."""
    tree = ast.parse(code)
    lines = code.splitlines()
    imports, drop = [], set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(" ".join(l.strip() for l in lines[node.lineno - 1:node.end_lineno]))
            drop.update(range(node.lineno - 1, node.end_lineno))
    if expected not in _defined_names(tree):
        raise ValueError(f"no definiste «{expected}» al nivel superior del bloque")
    for node in tree.body:
        names = _defined_names(ast.Module(body=[node], type_ignores=[]))
        if names and expected not in names and names & others:
            first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            drop.update(range(first - 1, node.end_lineno))
            if dropped is not None:
                dropped.extend(sorted(names & others))
    body = "\n".join(l for i, l in enumerate(lines) if i not in drop).strip("\n")
    return imports, body


def _units_file(p: Project) -> Path:
    return p.dir / "units.json"


def _load_units(p: Project) -> dict:
    try:
        data = json.loads(_units_file(p).read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_units(p: Project, data: dict) -> None:
    _units_file(p).write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def ensure_blueprint(ctx: Ctx, stage: dict, rel: str) -> dict:
    p, plan = ctx.project, ctx.project.data["plan"]
    spec = next((f for f in plan["files"] if f["path"] == rel), {"path": rel})
    shash = _hash(spec)
    bp = (plan.get("blueprints") or {}).get(rel)
    if bp and bp.get("spec_hash") == shash and bp.get("units"):
        return bp
    ctx.log(f"── {rel}: el arquitecto arma el mapa de funciones ──")
    share = min(ctx.budget() // 3, 9000)
    tests = "\n\n".join(_section(t, clip(p.read_file(t), share)) for t in stage["tests"] if (p.workspace / t).exists())
    user = (f"PLAN (archivos y APIs):\n{api_overview(plan)}\n\nTESTS del proyecto (contrato):\n{tests}\n\n"
            + BLUEPRINT_PROMPT.format(rel=rel))
    bp = ctx.json_call("architect", user, lambda obj: validate_blueprint(obj, spec), tries=2)
    bp["spec_hash"] = shash
    blueprints = dict(plan.get("blueprints") or {})
    blueprints[rel] = bp
    plan = dict(plan, blueprints=blueprints)
    p.set(plan=plan)
    p.emit("plan", f"Mapa de {rel}: {len(bp['units'])} unidades", {"blueprint": bp, "file": rel}, actor="architect")
    return bp


def write_unit(ctx: Ctx, stage: dict, rel: str, spec: dict, bp: dict, order: list[dict],
               done: dict, unit: dict, tests: str) -> dict:
    plan = ctx.project.data["plan"]
    others = {u["name"] for u in order if u["name"] != unit["name"]}
    lines = []
    for u in order:
        mark = " ✔ escrita" if u["name"] in done else (" ◀ ESTA" if u["name"] == unit["name"] else "")
        uses = ", ".join(u["depends_on"]) or "—"
        lines.append(f"- {u['name']} ({u['kind']}): {u['signature']} — {u['does']} [usa: {uses}]{mark}")
    deps = "\n\n".join(_section(d, done[d]["code"]) for d in unit["depends_on"] if d in done)
    user = (f"PLAN (archivos y APIs):\n{api_overview(plan)}\n\nMAPA DE «{rel}»:\n" + "\n".join(lines) +
            f"\n\nTESTS del proyecto (contrato):\n{tests}\n\n"
            f"CÓDIGO YA ESCRITO DE LAS UNIDADES QUE USÁS:\n{deps or '(ninguna)'}\n\n"
            f"UNIDAD: {unit['name']}\nFirma: {unit['signature']}\nQué hace: {unit['does']}\n\n"
            f"Escribí SOLO la unidad «{unit['name']}» de '{rel}'. FORMATO (anula el de arriba): un único bloque "
            "```python con SOLO esa función, clase o constante. Los imports que necesites van al principio del "
            "bloque. No repitas otras unidades.")
    feedback = ""
    for attempt in range(3):
        text, _ = ctx.call("developer", user + feedback, max_tokens=ctx.settings["unit_max_tokens"])
        edits = parse_edits(text)
        code = edits[0]["content"] if edits and edits[0]["kind"] == "full" else single_code_block(text)
        try:
            if not code:
                raise ValueError("no encontré un bloque ```python con el código")
            dropped: list = []
            imports, body = split_unit_code(code, unit["name"], others, dropped)
            if dropped:
                ctx.log(f"  descarté las copias de {sorted(set(dropped))} que venían en el bloque (ya están escritas)")
            drift = check_api_conformance(plan, rel, body)
            if drift:
                raise ValueError("; ".join(drift))
            return {"hash": _hash(unit), "imports": imports, "code": body}
        except SyntaxError as exc:
            msg = f"error de sintaxis en la línea {exc.lineno}: {exc.msg}"
        except ValueError as exc:
            msg = str(exc)
        ctx.log(f"  unidad «{unit['name']}» inválida ({msg}); reintento {attempt + 1}/3")
        feedback = f"\n\nTU RESPUESTA ANTERIOR NO SIRVIÓ: {msg}. Devolvé el bloque corregido."
    raise RuntimeError(f"no pude escribir la unidad «{unit['name']}» de {rel}")


def generate_file_units(ctx: Ctx, stage: dict, rel: str) -> None:
    p, plan = ctx.project, ctx.project.data["plan"]
    spec = next((f for f in plan["files"] if f["path"] == rel), {"path": rel})
    bp = ensure_blueprint(ctx, stage, rel)
    plan = p.data["plan"]
    order = order_units(bp["units"])
    store = _load_units(p)
    done = store.setdefault(rel, {})
    share = min(ctx.budget() // 3, 9000)
    tests = "\n\n".join(_section(t, clip(p.read_file(t), share)) for t in stage["tests"] if (p.workspace / t).exists())
    for i, unit in enumerate(order, 1):
        cached = done.get(unit["name"])
        if cached and cached.get("hash") == _hash(unit):
            continue
        ctx.check_stop()
        ctx.progress(unit=f"{rel}: {unit['name']} ({i}/{len(order)})")
        ctx.log(f"── {rel}: unidad {i}/{len(order)} «{unit['name']}» ──")
        done[unit["name"]] = write_unit(ctx, stage, rel, spec, bp, order, done, unit, tests)
        _save_units(p, store)
    ctx.progress(unit="")
    headers = list(bp["imports"])
    for unit in order:
        headers += done[unit["name"]]["imports"]
    headers = list(dict.fromkeys(h.strip() for h in headers if h.strip()))
    headers.sort(key=lambda h: 0 if h.startswith("from __future__") else 1)   # __future__ siempre primero
    content = "\n".join(headers) + ("\n\n\n" if headers else "") + \
        "\n\n\n".join(done[u["name"]]["code"] for u in order) + "\n"
    try:
        compile(content, rel, "exec")
    except SyntaxError as exc:
        raise RuntimeError(f"el ensamblado de {rel} no compila: {exc.msg} (línea {exc.lineno})") from exc
    p.write_file(rel, content, "developer", f"ensamblado por unidades ({len(order)})")


def generate_file(ctx: Ctx, stage: dict, rel: str) -> None:
    if ctx.settings.get("unit_mode") and rel.endswith(".py"):
        try:
            generate_file_units(ctx, stage, rel)
            return
        except Stopped:
            raise
        except (LLMError, RuntimeError, ValueError) as exc:
            ctx.log(f"  ⚠ no pude armar {rel} por unidades ({exc}); lo genero de una sola vez")
    generate_file_whole(ctx, stage, rel)



def analyze(ctx: Ctx, out: str) -> dict:
    ctx.log("  analizando el log por fragmentos...")
    diag = analyze_log(out, lambda prompt: ctx.call("diagnostician", prompt)[0], ctx.settings,
                       str(ctx.project.workspace), emit=ctx.log)
    ctx.project.emit(
        "diagnostico", f"Diagnóstico: {diag.get('error_type')} — {str(diag.get('explanation', ''))[:140]}",
        {"diagnosis": {k: v for k, v in diag.items() if k != "segment_text"},
         "fragmento": clip(diag.get("segment_text", ""), 3000)}, actor="diagnostician")
    ctx.log(f"  diagnóstico: {diag.get('explanation', '')}")
    return diag


def apply_edits(ctx: Ctx, edits: list[dict], editable: list[str], reason: str):
    applied, problems = [], []
    for e in edits:
        path = e["path"].replace("\\", "/")
        if path not in editable:
            problems.append(f"{path}: no está en EDITABLES")
            continue
        plan = ctx.project.data["plan"]
        if e["kind"] == "full":
            drift = check_api_conformance(plan, path, e["content"])
            if drift:
                problems.append(f"{path}: rechazado, " + "; ".join(drift))
                continue
            ctx.project.write_file(path, e["content"], "repairer", reason)
            applied.append(path)
            continue
        full = ctx.project.workspace / path
        if not full.exists():
            problems.append(f"{path}: no existe todavía")
            continue
        content, ok = full.read_text("utf-8"), True
        for search, replace in e["patches"]:
            content, err = apply_patch(content, search, replace)
            if err:
                problems.append(f"{path}: {err}")
                ok = False
                break
        if ok:
            drift = check_api_conformance(plan, path, content)
            if drift:
                problems.append(f"{path}: rechazado, " + "; ".join(drift))
                continue
            ctx.project.write_file(path, content, "repairer", reason)
            applied.append(path)
    return applied, problems


def repair(ctx: Ctx, stage: dict, diag: dict, history: list[dict], rewrite: bool) -> None:
    p, plan = ctx.project, ctx.project.data["plan"]
    sig = diag["signature"]
    plan_files = {f["path"] for f in plan["files"]}
    syntax_bad = []
    for t in stage["tests"]:
        try:
            compile(p.read_file(t), t, "exec")
        except SyntaxError:
            syntax_bad.append(t)
        except FileNotFoundError:
            pass
    named = [diag.get("file", "")] + sig["frames"]
    editable = list(dict.fromkeys(
        [f for f in named if f in plan_files and f in stage["files"]] +
        [f for f in stage["files"]] + syntax_bad))
    if rewrite and diag.get("file") in editable:
        editable = [diag["file"]] + [f for f in editable if f != diag["file"]]
    share = ctx.budget() // (len(editable) + len(stage["tests"]) + 2)
    files = "\n\n".join(_section(f, clip(p.read_file(f), share)) for f in editable if (p.workspace / f).exists())
    tests = "\n\n".join(_section(t, clip(p.read_file(t), share)) for t in stage["tests"]
                        if t not in editable and (p.workspace / t).exists())
    prior = "\n".join(f"- intento {h['n']}: {h['cause']} -> {h['result']}" for h in history[-4:]) or "(ninguno)"
    mode = ("\n\nATENCIÓN: el mismo error persiste después de parchear. Reescribí COMPLETO el archivo "
            "culpable (opción B), repensando la lógica en vez de retocarla.") if rewrite else ""
    user = (f"ETAPA '{stage['name']}'. Los tests FALLAN.\n\nDIAGNÓSTICO: {diag.get('explanation', '')}\n"
            f"Tipo: {diag.get('error_type')} | archivo: {diag.get('file')} | línea: {diag.get('line')}\n"
            f"Qué cambiar (pista): {diag.get('fix_hint', '')}\n\nFRAGMENTO DEL LOG:\n```\n"
            f"{clip(diag.get('segment_text', ''), 2500)}\n```\n\nEDITABLES: {', '.join(editable)}\n\n"
            f"API DEL PLAN (contrato: no cambies nombres ni parámetros):\n{api_overview(plan)}\n\n"
            f"CONTENIDO ACTUAL DE LOS EDITABLES:\n{files}\n\nTESTS (solo lectura):\n{tests or '(ver arriba)'}\n\n"
            f"INTENTOS PREVIOS:\n{prior}{mode}\n\n{FORMAT_EDITS}")
    text, n = ctx.call("repairer", user)
    cause = extract_cause(text) or str(diag.get("explanation", ""))[:120]
    edits = parse_edits(text)
    applied, problems = apply_edits(ctx, edits, editable, cause)
    if not edits:
        problems.append("la respuesta no tenía bloques '### FILE:' válidos")
    history.append({"n": len(history) + 1, "cause": cause,
                    "result": ("no aplicó: " + "; ".join(problems)) if problems and not applied
                    else "aplicado en " + ", ".join(applied) + (f" (problemas: {'; '.join(problems)})" if problems else "")})
    ctx.log(f"  reparación: {cause} | aplicado: {applied or 'nada'}" + (f" | problemas: {problems}" if problems else ""))
    p.emit("reparacion", f"Reparación: {cause[:140]}",
           {"call": n, "applied": applied, "problems": problems, "rewrite": rewrite}, actor="repairer")


def build_stage(ctx: Ctx, stage: dict) -> bool:
    p = ctx.project
    ctx.log(f"══ Etapa '{stage['name']}': {', '.join(stage['files'])} ══")
    ensure_env(ctx)
    for rel in stage["files"]:
        if not (p.workspace / rel).exists():
            ctx.check_stop()
            generate_file(ctx, stage, rel)
    fix_tests_if_needed(ctx, stage)
    history, last_key, same = [], None, 0
    maximum = ctx.settings["max_attempts_per_stage"]
    for attempt in range(1, maximum + 1):
        ctx.check_stop()
        ctx.progress(stage=stage["name"], attempt=attempt)
        ok, out = run_stage_tests(ctx, stage)
        run_name = p.save_run_log(stage["name"], attempt, out)
        tail = clip(out.strip(), 1500)
        ctx.log(f"  intento {attempt}/{maximum}: {'✔ tests OK' if ok else '✖ tests en rojo'}")
        p.emit("ejecucion", f"Etapa {stage['name']}, intento {attempt}: {'OK' if ok else 'FALLÓ'}",
               {"ok": ok, "log_file": run_name, "tail": tail}, actor="sistema")
        if ok:
            return True
        if attempt == maximum:
            break
        if fix_tests_if_needed(ctx, stage):          # el error era del test (contradice el plan), no del código
            continue
        diag = analyze(ctx, out)
        key = diag["signature"]["key"]
        same = same + 1 if key == last_key else 0
        last_key = key
        repair(ctx, stage, diag, history, rewrite=same >= 1)
    return False


def build(ctx: Ctx) -> bool:
    p = ctx.project
    plan = p.data.get("plan")
    if not plan:
        raise RuntimeError("Todavía no hay plan: tocá 'Procesar idea' primero.")
    p.set(status="construyendo")
    stages = list(plan["stages"])
    if len(stages) > 1:
        stages.append({"name": "integracion", "files": [f["path"] for f in plan["files"]],
                       "tests": [t["path"] for t in plan["tests"]]})
    status = dict(p.data.get("stage_status", {}))
    for stage in stages:
        ok = build_stage(ctx, stage)
        status[stage["name"]] = "ok" if ok else "fallido"
        p.set(stage_status=status)
        if not ok:
            p.set(status="fallido")
            p.emit("sistema", f"La etapa '{stage['name']}' no pasó tras {ctx.settings['max_attempts_per_stage']} intentos")
            ctx.log(f"✖ La etapa '{stage['name']}' sigue en rojo. Podés ajustar prompts/plan/tests y volver a construir.")
            return False
    p.set(status="completado")
    p.emit("sistema", "Proyecto completado: todos los tests pasan")
    ctx.log("✔ Proyecto completado: todos los tests pasan.")
    return True


# ---------------------------------------------------------------------------------------
# Trabajos en segundo plano (uno a la vez: hay una sola GPU)
# ---------------------------------------------------------------------------------------
class Job(threading.Thread):
    def __init__(self, project: Project, kind: str, settings: dict):
        super().__init__(daemon=True)
        self.project, self.kind, self.settings = project, kind, settings
        self.stop_event = threading.Event()
        self.info: dict = {"stage": "", "attempt": 0}

    def run(self) -> None:
        p = self.project
        ctx = Ctx(p, self.settings, self.stop_event, self.info)
        try:
            if self.kind == "process":
                p.set(status="planificando")
                process_idea(ctx)
            else:
                build(ctx)
        except Stopped:
            p.set(status="detenido")
            p.log("■ Detenido por el usuario.")
            p.emit("sistema", "Detenido por el usuario")
        except (LLMError, RuntimeError) as exc:
            p.set(status="error")
            p.log(f"✖ {exc}")
            p.emit("error", str(exc)[:300], {"type": type(exc).__name__})
        except Exception as exc:  # noqa: BLE001 - nunca dejar el trabajo colgado en silencio
            p.set(status="error")
            p.log(f"✖ Error inesperado: {exc}")
            p.emit("error", f"Error inesperado: {exc}", {"trace": traceback.format_exc()[-3000:]})


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.current: Job | None = None

    def start(self, project: Project, kind: str, settings: dict) -> Job:
        with self._lock:
            if self.current and self.current.is_alive():
                raise BusyError(f"Ya hay un trabajo en curso ({self.current.project.slug}: {self.current.kind}). "
                                "Esperá a que termine o detenelo.")
            job = Job(project, kind, settings)
            self.current = job
            job.start()
            return job

    def info(self, slug: str) -> dict:
        job = self.current
        if job and job.is_alive() and job.project.slug == slug:
            return {"running": True, "kind": job.kind, **job.info}
        busy_elsewhere = bool(job and job.is_alive())
        return {"running": False, "busy_elsewhere": busy_elsewhere}

    def stop(self, slug: str) -> bool:
        job = self.current
        if job and job.is_alive() and job.project.slug == slug:
            job.stop_event.set()
            return True
        return False


JOBS = JobManager()

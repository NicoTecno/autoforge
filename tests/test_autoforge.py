import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="autoforge_test_")
os.environ["AUTOFORGE_HOME"] = HOME
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dev"))

import edits  # noqa: E402
import llm  # noqa: E402
import logan  # noqa: E402
import mock_llm  # noqa: E402
import pipeline  # noqa: E402
from config import DEFAULTS, load_settings, save_settings  # noqa: E402
from store import Project  # noqa: E402


class UnitTests(unittest.TestCase):
    def test_parse_json_variants(self):
        self.assertEqual(llm.parse_json('texto ```json\n{"a": {"b": 1}}\n``` fin'), {"a": {"b": 1}})
        self.assertEqual(llm.parse_json('basura {"a": "}"} más'), {"a": "}"})
        with self.assertRaises(ValueError):
            llm.parse_json("nada de json")

    def test_strip_thinking(self):
        self.assertEqual(llm.strip_thinking("<think>uh</think>hola"), "hola")
        self.assertEqual(llm.strip_thinking("<think>cortado"), "")

    def test_parse_edits_full_and_patch(self):
        text = ("CAUSA: x\n### FILE: a.py\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n"
                "### FILE: b.py\n```python\nprint(1)\n```\n")
        e = edits.parse_edits(text)
        self.assertEqual([x["kind"] for x in e], ["patch", "full"])
        self.assertEqual(e[0]["patches"], [("old", "new")])
        self.assertEqual(e[1]["content"], "print(1)\n")
        self.assertEqual(edits.extract_cause(text), "x")

    def test_apply_patch(self):
        self.assertEqual(edits.apply_patch("a\nb\nc", "b", "B"), ("a\nB\nc", None))
        self.assertIn("no coincide", edits.apply_patch("a", "zzz", "y")[1])
        self.assertIn("2 veces", edits.apply_patch("x\nx", "x", "y")[1])
        # tolera espacios al final de línea
        self.assertEqual(edits.apply_patch("a  \nb", "a\nb", "c"), ("c", None))
        # reemplazo vacío (borrar)
        e = edits.parse_edits("### FILE: a.py\n<<<<<<< SEARCH\nx\n=======\n>>>>>>> REPLACE\n")
        self.assertEqual(e[0]["patches"], [("x", "")])

    def test_segment_and_signature(self):
        log = ("..\n======\nERROR: test_a (test_x.T)\nTraceback (most recent call last):\n"
               '  File "/w/test_x.py", line 5, in test_a\n    f()\n'
               '  File "/w/mod.py", line 3, in f\n    re.sub()\nNameError: name \'re\' is not defined\n\n'
               "----\nRan 1 test in 0.001s\n\nFAILED (errors=1)\n")
        segs = logan.segment_log(log, 400)
        self.assertGreater(len(segs), 1)
        best = max(segs, key=lambda s: s.score)
        self.assertIn("NameError", best.text)
        sig = logan.quick_signature(log, "/w")
        self.assertEqual((sig["error_type"], sig["file"], sig["line"]), ("NameError", "mod.py", 3))
        self.assertEqual(sig["frames"], ["test_x.py", "mod.py"])

    def test_analyze_stops_at_first_root_cause(self):
        calls = []

        def ask(prompt):
            calls.append(prompt)
            return json.dumps({"found": "NameError" in prompt.split("FRAGMENTO #")[-1], "error_type": "NameError",
                               "file": "mod.py", "line": 3, "explanation": "falta import", "fix_hint": ""})

        log = "ruido\n" * 5 + "Traceback (most recent call last):\n" \
              '  File "mod.py", line 3, in f\nNameError: x\n'
        diag = logan.analyze_log(log, ask, load_settings(), "/w")
        self.assertTrue(diag["found"])
        self.assertEqual(len(calls), 1)

    def test_validate_plan(self):
        ok = pipeline.validate_plan(mock_llm.PLAN)
        self.assertEqual(ok["stages"][0]["tests"], ["test_slugify.py"])
        with self.assertRaises(ValueError):
            pipeline.validate_plan({"files": ["a.py"], "tests": []})
        with self.assertRaises(ValueError):
            pipeline.validate_plan({"files": ["../a.py"], "tests": ["test_a.py"]})
        with self.assertRaises(ValueError):
            pipeline.validate_plan({"files": ["a.py"], "tests": ["tests/test_a.py"]})


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = mock_llm.make_server(0)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.settings = save_settings({**DEFAULTS, "base_url": f"http://127.0.0.1:{cls.server.server_address[1]}/v1",
                                      "use_venv": False, "max_attempts_per_stage": 6, "unit_mode": False})

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_full_flow_with_repairs(self):
        p = Project.create("Mi slugify")
        p.set(idea="una función slugify(texto)")
        ctx = pipeline.Ctx(p, self.settings, threading.Event())
        pipeline.process_idea(ctx)
        self.assertEqual(p.data["status"], "listo_para_construir")
        self.assertEqual({a["role"] for a in p.data["agents"]},
                         {"architect", "tester", "developer", "diagnostician", "repairer"})
        self.assertIn("REGLAS ESPECÍFICAS", p.agent_prompt("developer"))
        self.assertTrue((p.workspace / "test_slugify.py").exists())

        self.assertTrue(pipeline.build(ctx))
        self.assertEqual(p.data["status"], "completado")
        self.assertIn("unicodedata", (p.workspace / "slugify.py").read_text("utf-8"))

        events = p.events()
        kinds = [e["kind"] for e in events]
        for k in ("plan", "prompt", "archivo", "ejecucion", "diagnostico", "reparacion", "llm"):
            self.assertIn(k, kinds)
        runs = [e for e in events if e["kind"] == "ejecucion"]
        self.assertEqual([r["data"]["ok"] for r in runs], [False, False, False, True])
        repairs = [e["data"] for e in events if e["kind"] == "reparacion"]
        self.assertTrue(repairs[0]["problems"])            # el parche malo no aplicó
        self.assertTrue(repairs[1]["rewrite"])             # el mismo error dos veces -> reescritura
        self.assertTrue(any("diff" in e["data"] for e in events if e["kind"] == "archivo"))
        self.assertTrue(p.read_llm(1)["messages"])         # cada llamada queda guardada
        self.assertTrue(list(p.runs_dir.glob("*.log")))

    def test_projects_are_independent_and_tests_locked(self):
        a, b = Project.create("Uno"), Project.create("Uno")
        self.assertNotEqual(a.slug, b.slug)
        a.write_file("x.py", "print(1)\n", "usuario")
        self.assertFalse((b.workspace / "x.py").exists())
        with self.assertRaises(ValueError):
            a.write_file("../escape.py", "x", "usuario")

    def test_web_api(self):
        import app as web
        c = web.app.test_client()
        r = c.post("/api/projects", json={"name": "Web demo"})
        slug = r.get_json()["slug"]
        self.assertEqual(c.put(f"/api/projects/{slug}/idea", json={"idea": "hola"}).status_code, 200)
        self.assertEqual(c.put(f"/api/projects/{slug}/plan", json={"plan": {"files": [], "tests": []}}).status_code, 400)
        self.assertEqual(c.get("/api/projects/no-existe").status_code, 404)
        self.assertEqual(c.get(f"/api/projects/{slug}/file?path=../../x").status_code, 404)
        self.assertEqual(c.get("/").status_code, 200)
        hist = c.get(f"/api/projects/{slug}/history").get_json()
        self.assertTrue(any(e["kind"] == "idea" for e in hist))


def _serve(test, mode=None, **overrides):
    """Levanta el mock y devuelve (server, settings) con los ajustes por defecto + overrides."""
    server = mock_llm.make_server(0, thinking=mode)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    test.addCleanup(server.shutdown)
    settings = save_settings({**DEFAULTS, "base_url": f"http://127.0.0.1:{server.server_address[1]}/v1",
                              "use_venv": False, "unit_mode": False, "abort_cooldown": 0, **overrides})
    return server, settings


class Watchdog(unittest.TestCase):
    """El vigilante de streaming y la escalera de reintentos."""

    def _ctx(self, mode, **overrides):
        server, settings = _serve(self, mode, **overrides)
        project = Project.create("Vigilante")
        return project, pipeline.Ctx(project, settings, threading.Event())

    def test_endless_thinking_is_retried_without_thinking(self):
        project, ctx = self._ctx("retry", no_think=False)
        text, _ = ctx.call("tester", "escribí los tests")
        self.assertIn("SlugifyTests", text)
        log = project.log_file.read_text("utf-8")
        self.assertIn("intento 2/3", log)

    def test_think_limit_cuts_early_when_no_think_is_requested(self):
        project, ctx = self._ctx("think_once", no_think=True, think_char_limit=300)
        text, _ = ctx.call("tester", "escribí los tests")
        self.assertIn("SlugifyTests", text)
        log = project.log_file.read_text("utf-8")
        self.assertIn("se puso a razonar", log)       # cortó a los ~300 caracteres, no esperó los 8192 tokens
        self.assertIn("intento 2/3", log)

    def test_persistent_failure_gives_actionable_error(self):
        _, ctx = self._ctx("always")
        with self.assertRaises(llm.LLMError) as cm:
            ctx.call("tester", "escribí los tests")
        self.assertIn("Max Concurrent Predictions", str(cm.exception))

    def test_too_slow_generation_is_cut_and_retried(self):
        project, ctx = self._ctx("slow_once", min_tps=100, speed_window=1)
        text, _ = ctx.call("tester", "escribí los tests")
        self.assertIn("SlugifyTests", text)
        log = project.log_file.read_text("utf-8")
        self.assertIn("tokens/s", log)
        self.assertIn("intento 2/3", log)

    def test_repetition_loop_is_cut_and_retried(self):
        project, ctx = self._ctx("loop_once")
        text, _ = ctx.call("tester", "escribí los tests")
        self.assertIn("SlugifyTests", text)
        self.assertIn("repitiendo", project.log_file.read_text("utf-8"))

    def test_stop_button_aborts_a_running_call(self):
        server, settings = _serve(self, "slow_once")
        started = __import__("time").time()
        with self.assertRaises(llm.LLMAborted):
            llm.chat([{"role": "system", "content": "ROL: tester"}, {"role": "user", "content": "x"}], settings,
                     should_stop=lambda: __import__("time").time() - started > 0.5)

    def test_unreachable_server_waits_and_gives_up(self):
        project = Project.create("Sin servidor")
        settings = save_settings({**DEFAULTS, "base_url": "http://127.0.0.1:9/v1", "model": "x", "use_venv": False})
        ctx = pipeline.Ctx(project, settings, threading.Event())
        waits = []
        ctx.sleep = waits.append
        with self.assertRaises(llm.LLMError):
            ctx.call("tester", "hola")
        self.assertEqual(waits, [5, 10, 20])

    def test_old_settings_file_is_migrated(self):
        Path(HOME, "settings.json").write_text(json.dumps({"max_tokens": 4096, "no_think": False, "model": "x",
                                                           "request_timeout": 5}))
        s = load_settings()
        self.assertEqual((s["max_tokens"], s["no_think"], s["model"], s["request_timeout"]), (8192, True, "x", 900))
        self.assertTrue(s["unit_mode"])


class UnitHelpers(unittest.TestCase):
    def test_blueprint_adds_missing_public_api_and_cleans(self):
        spec = {"path": "a.py", "purpose": "p", "api": ["def pub(x) -> int", "    def method(self)", "class Caja"]}
        bp = pipeline.validate_blueprint({
            "imports": ["import re", "esto no es un import", "from os import path"],
            "units": [{"name": "_h", "signature": "def _h()", "depends_on": ["_h", "no_existe", "pub"]},
                      {"name": "malo nombre"}, {"name": "_h"}]}, spec)
        self.assertEqual(bp["imports"], ["import re", "from os import path"])
        self.assertEqual([u["name"] for u in bp["units"]], ["_h", "pub", "Caja"])
        self.assertEqual(bp["units"][0]["depends_on"], ["pub"])
        with self.assertRaises(ValueError):
            pipeline.validate_blueprint({"units": []}, {"path": "a.py"})

    PLAN_API = {"files": [{"path": "secret.py", "api": [
        "def decode_secret(encoded_int: int, prime: int) -> bytes  # decodifica",
        "def make(a, b=2, *, c=3)", "def encode_secret(data: bytes, prime: int) -> int",
        "    def metodo(self, x)", "class Secret"]}], "tests": [{"path": "test_secret.py"}]}

    def test_tests_contract_catches_wrong_arity_and_names(self):
        check = lambda src: pipeline.check_tests_contract(self.PLAN_API, src)  # noqa: E731
        self.assertEqual(check("from secret import decode_secret\ndecode_secret(1, 2)\ndecode_secret(1, prime=2)"), [])
        bad = check("from secret import decode_secret\ndecode_secret(-1, 7, 7)")
        self.assertEqual(len(bad), 1)
        self.assertIn("decode_secret(encoded_int: int, prime: int)", bad[0])
        self.assertTrue(check("import secret\nsecret.decode_secret(1)"))             # falta un argumento
        self.assertTrue(check("from secret import make\nmake(1, d=4)"))             # argumento con nombre inexistente
        self.assertEqual(check("from secret import make\nmake(1)\nmake(1, 2, c=5)"), [])
        self.assertEqual(check("def decode_secret(a, b, c): ...\ndecode_secret(1, 2, 3)"), [])   # definida en el test
        self.assertEqual(check("f(*args)\nfrom secret import decode_secret\ndecode_secret(*xs)"), [])
        self.assertNotIn("metodo", pipeline.parse_api(self.PLAN_API))               # los métodos no cuentan

    def test_api_conformance_rejects_changed_signatures(self):
        ok = "def decode_secret(encoded_int, prime):\n    return b''\n"
        bad = "def decode_secret(encoded_int, prime, wrong_prime):\n    return b''\n"
        self.assertEqual(pipeline.check_api_conformance(self.PLAN_API, "secret.py", ok), [])
        self.assertIn("firma del plan no se cambia", pipeline.check_api_conformance(self.PLAN_API, "secret.py", bad)[0])
        self.assertEqual(pipeline.check_api_conformance(self.PLAN_API, "otro.py", bad), [])

    def test_order_units_puts_dependencies_first_and_survives_cycles(self):
        u = lambda n, d: {"name": n, "depends_on": d}  # noqa: E731
        self.assertEqual([x["name"] for x in pipeline.order_units([u("a", ["b"]), u("b", ["c"]), u("c", [])])],
                         ["c", "b", "a"])
        self.assertEqual({x["name"] for x in pipeline.order_units([u("a", ["b"]), u("b", ["a"]), u("c", [])])},
                         {"a", "b", "c"})

    def test_split_unit_code(self):
        code = "import re\nfrom os import (\n    path,\n)\n\n\ndef f(x):\n    return re.sub('a', 'b', x)\n"
        imports, body = pipeline.split_unit_code(code, "f", {"g"})
        self.assertEqual(imports, ["import re", "from os import ( path, )"])
        self.assertEqual(body, "def f(x):\n    return re.sub('a', 'b', x)")
        with self.assertRaises(ValueError):
            pipeline.split_unit_code("def otra(): pass", "f", set())
        dropped = []                                  # copia de la dependencia dentro del bloque: se descarta
        imports, body = pipeline.split_unit_code("@deco\ndef g(): pass\n\n\ndef f(): return g()\nK = 1", "f", {"g"}, dropped)
        self.assertEqual((body, dropped), ("def f(): return g()\nK = 1", ["g"]))
        with self.assertRaises(SyntaxError):
            pipeline.split_unit_code("def f(:", "f", set())
        self.assertEqual(pipeline.split_unit_code("LIMITE = 3\n", "LIMITE", set())[1], "LIMITE = 3")


class ContractFlow(unittest.TestCase):
    def _run(self, mode):
        server, settings = _serve(self, mode, max_attempts_per_stage=6)
        p = Project.create("Contrato")
        p.set(idea="una función slugify(texto)")
        ctx = pipeline.Ctx(p, settings, threading.Event())
        pipeline.process_idea(ctx)
        return server, p, ctx

    def test_tester_is_sent_back_when_tests_break_the_plan_signature(self):
        server, p, ctx = self._run("bad_tests_once")
        self.assertNotIn('"Hola Mundo", 3', (p.workspace / "test_slugify.py").read_text("utf-8"))
        self.assertIn("no respetan el contrato", p.log_file.read_text("utf-8"))
        self.assertEqual(server.counters["tester"], 2)

    def test_bad_tests_that_slip_through_are_fixed_before_blaming_the_code(self):
        server, p, ctx = self._run("bad_tests")
        self.assertIn('"Hola Mundo", 3', (p.workspace / "test_slugify.py").read_text("utf-8"))   # se coló
        self.assertTrue(pipeline.build(ctx))
        log = p.log_file.read_text("utf-8")
        self.assertIn("contradice la API del plan", log)
        self.assertNotIn('"Hola Mundo", 3', (p.workspace / "test_slugify.py").read_text("utf-8"))
        self.assertTrue(any(e["data"].get("tests") for e in p.events() if e["kind"] == "reparacion"))

    def test_repairer_cannot_change_a_plan_signature(self):
        server, p, ctx = self._run(None)
        bad = "def slugify(text, extra):\n    return text\n"
        applied, problems = pipeline.apply_edits(
            ctx, [{"path": "slugify.py", "kind": "full", "content": bad}], ["slugify.py"], "prueba")
        self.assertEqual(applied, [])
        self.assertIn("rechazado", problems[0])


class UnitMode(unittest.TestCase):
    def _project(self, **overrides):
        server, settings = _serve(self, **{"max_attempts_per_stage": 6, "unit_mode": True, **overrides})
        p = Project.create("Por unidades")
        p.set(idea="una función slugify(texto)")
        ctx = pipeline.Ctx(p, settings, threading.Event())
        pipeline.process_idea(ctx)
        return server, p, ctx

    def test_function_by_function_with_dependency_map(self):
        server, p, ctx = self._project()
        self.assertTrue(pipeline.build(ctx))
        self.assertEqual(p.data["status"], "completado")
        # dependencias primero; slugify se pidió dos veces porque la primera respuesta fue inválida
        self.assertEqual(server.counters["units"], ["_strip_accents", "slugify", "slugify"])
        code = (p.workspace / "slugify.py").read_text("utf-8")
        self.assertEqual(code.count("import re"), 1)                 # imports deduplicados y arriba
        self.assertLess(code.index("import unicodedata"), code.index("def _strip_accents"))
        self.assertLess(code.index("def _strip_accents"), code.index("def slugify"))
        log = p.log_file.read_text("utf-8")
        self.assertIn("inválida", log)
        self.assertIn("unidad 1/2", log)
        self.assertEqual(len(p.data["plan"]["blueprints"]["slugify.py"]["units"]), 2)
        self.assertTrue(any(e["kind"] == "plan" and "Mapa de" in e["title"] for e in p.events()))
        runs = [e["data"]["ok"] for e in p.events() if e["kind"] == "ejecucion"]
        self.assertEqual(runs, [True])                               # a la primera, sin reparaciones

    def test_resume_reuses_finished_units(self):
        server, p, ctx = self._project()
        pipeline.build(ctx)
        before = list(server.counters["units"])
        (p.workspace / "slugify.py").unlink()
        self.assertTrue(pipeline.build(ctx))
        self.assertEqual(server.counters["units"], before)           # ninguna unidad se pidió de nuevo

    def test_changed_spec_regenerates_the_map(self):
        server, p, ctx = self._project()
        pipeline.build(ctx)
        plan = json.loads(json.dumps(p.data["plan"]))
        plan["files"][0]["api"].append("def extra(x) -> int")
        p.set(plan=plan)
        stage = plan["stages"][0]
        calls = server.counters.get("architect", 0)
        bp = pipeline.ensure_blueprint(ctx, stage, "slugify.py")
        self.assertEqual(server.counters["architect"], calls + 1)    # el mapa viejo ya no corresponde
        self.assertIn("extra", [u["name"] for u in bp["units"]])

    def test_falls_back_to_whole_file_when_the_map_fails(self):
        server, p, ctx = self._project()
        original = pipeline.ensure_blueprint

        def boom(*a, **k):
            raise RuntimeError("mapa roto")
        pipeline.ensure_blueprint = boom
        self.addCleanup(setattr, pipeline, "ensure_blueprint", original)
        self.assertTrue(pipeline.build(ctx))                         # el camino viejo (con reparaciones) llega al verde
        self.assertIn("de una sola vez", p.log_file.read_text("utf-8"))


if __name__ == "__main__":
    unittest.main()

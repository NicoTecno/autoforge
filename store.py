"""Almacenamiento por proyecto: carpeta independiente con workspace, historial y llamadas al LLM."""
from __future__ import annotations

import difflib
import json
import re
import threading
import unicodedata
from datetime import datetime
from pathlib import Path

from config import PROJECTS_DIR
from llm import clip

_LOCK = threading.RLock()


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def make_slug(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "proyecto"


class Project:
    def __init__(self, slug: str):
        self.slug = slug
        self.dir = PROJECTS_DIR / slug
        self.workspace = self.dir / "workspace"
        self.meta_file = self.dir / "project.json"
        self.history_file = self.dir / "history.jsonl"
        self.log_file = self.dir / "live.log"
        self.calls_dir = self.dir / "llm_calls"
        self.runs_dir = self.dir / "runs"
        self.data = json.loads(self.meta_file.read_text("utf-8"))
        self._eid = None

    # -- ciclo de vida -------------------------------------------------------
    @classmethod
    def exists(cls, slug: str) -> bool:
        return bool(re.fullmatch(r"[a-z0-9-]+", slug)) and (PROJECTS_DIR / slug / "project.json").exists()

    @classmethod
    def create(cls, name: str) -> "Project":
        base = make_slug(name)
        slug, i = base, 2
        while (PROJECTS_DIR / slug).exists():
            slug, i = f"{base}-{i}", i + 1
        d = PROJECTS_DIR / slug
        for sub in ("workspace", "llm_calls", "runs"):
            (d / sub).mkdir(parents=True)
        data = {"name": name, "idea": "", "plan": None, "agents": [], "status": "nuevo",
                "stage_status": {}, "created": now(), "env_hash": ""}
        (d / "project.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf-8")
        project = cls(slug)
        project.emit("proyecto", "Proyecto creado", {"name": name})
        return project

    @staticmethod
    def list_all() -> list[dict]:
        out = []
        if PROJECTS_DIR.exists():
            for d in sorted(PROJECTS_DIR.iterdir()):
                if (d / "project.json").exists():
                    data = json.loads((d / "project.json").read_text("utf-8"))
                    out.append({"slug": d.name, "name": data["name"], "status": data["status"]})
        return out

    def save(self) -> None:
        with _LOCK:
            self.meta_file.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), "utf-8")

    def set(self, **kwargs) -> None:
        with _LOCK:
            self.data.update(kwargs)
            self.save()

    # -- historial -----------------------------------------------------------
    def emit(self, kind: str, title: str, data: dict | None = None, actor: str = "sistema") -> int:
        with _LOCK:
            if self._eid is None:
                self._eid = (sum(1 for _ in self.history_file.open("rb"))
                             if self.history_file.exists() else 0)
            self._eid += 1
            event = {"id": self._eid, "ts": now(), "kind": kind, "actor": actor,
                     "title": title, "data": data or {}}
            with self.history_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            return self._eid

    def events(self, since: int = 0) -> list[dict]:
        if not self.history_file.exists():
            return []
        out = []
        for line in self.history_file.read_text("utf-8").splitlines():
            if line.strip():
                ev = json.loads(line)
                if ev["id"] > since:
                    out.append(ev)
        return out

    def log(self, line: str) -> None:
        with _LOCK, self.log_file.open("a", encoding="utf-8") as fh:
            fh.write(f"[{datetime.now():%H:%M:%S}] {line}\n")

    def read_log(self, offset: int) -> tuple[str, int]:
        if not self.log_file.exists():
            return "", 0
        raw = self.log_file.read_bytes()
        if offset < 0 or offset > len(raw):
            offset = max(0, len(raw) - 8000)
        return raw[offset:].decode("utf-8", "replace"), len(raw)

    def record_llm(self, role: str, messages: list[dict], response: str, seconds: float) -> int:
        with _LOCK:
            n = len(list(self.calls_dir.glob("*.json"))) + 1
            (self.calls_dir / f"{n:04d}.json").write_text(json.dumps(
                {"n": n, "ts": now(), "role": role, "seconds": round(seconds, 1),
                 "messages": messages, "response": response}, ensure_ascii=False, indent=1), "utf-8")
            return n

    def read_llm(self, n: int) -> dict | None:
        path = self.calls_dir / f"{n:04d}.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else None

    def save_run_log(self, stage: str, attempt: int, text: str) -> str:
        name = f"{now().replace(':', '-')}_{stage}_{attempt}.log"
        (self.runs_dir / name).write_text(text, "utf-8")
        return name

    # -- archivos del workspace ------------------------------------------------
    def safe_path(self, rel: str) -> Path:
        rel = rel.replace("\\", "/").strip()
        if not rel or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel) or ".." in Path(rel).parts:
            raise ValueError(f"ruta no permitida: {rel!r}")
        path = (self.workspace / rel).resolve()
        path.relative_to(self.workspace.resolve())
        return path

    def read_file(self, rel: str) -> str:
        return self.safe_path(rel).read_text("utf-8")

    def list_files(self) -> list[dict]:
        out = []
        for p in sorted(self.workspace.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = p.relative_to(self.workspace).as_posix()
                out.append({"path": rel, "size": p.stat().st_size,
                            "is_test": Path(rel).name.startswith("test_")})
        return out

    def write_file(self, rel: str, content: str, actor: str, reason: str = "") -> bool:
        path = self.safe_path(rel)
        old = path.read_text("utf-8") if path.exists() else ""
        if path.exists() and old == content:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, "utf-8", newline="\n")
        diff = "".join(difflib.unified_diff(old.splitlines(True), content.splitlines(True),
                                            f"a/{rel}", f"b/{rel}"))
        self.emit("archivo", f"{actor}: {'modificó' if old else 'creó'} {rel}",
                  {"path": rel, "reason": reason, "diff": clip(diff, 20000)}, actor=actor)
        return True

    # -- agentes ---------------------------------------------------------------
    def agent_prompt(self, role: str) -> str:
        for a in self.data["agents"]:
            if a["role"] == role:
                return a["prompt"]
        raise RuntimeError(f"El proyecto no tiene el agente '{role}'. Ejecutá 'Procesar idea' primero.")

    def set_agent_prompt(self, role: str, prompt: str, actor: str, name: str = "") -> None:
        with _LOCK:
            agents = self.data["agents"]
            current = next((a for a in agents if a["role"] == role), None)
            previous = current["prompt"] if current else ""
            if current is None:
                agents.append({"role": role, "name": name or role, "prompt": prompt})
            elif previous == prompt:
                return
            else:
                current["prompt"] = prompt
            self.save()
        diff = "".join(difflib.unified_diff(previous.splitlines(True), prompt.splitlines(True),
                                            "prompt anterior", "prompt nuevo"))
        self.emit("prompt", f"{actor}: prompt de '{role}' {'creado' if current is None else 'cambiado'}",
                  {"role": role, "diff": clip(diff, 20000), "prompt": prompt}, actor=actor)

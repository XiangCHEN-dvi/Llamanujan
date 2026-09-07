from __future__ import annotations

import atexit
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


DEFAULT_FORMAL_ROOT = Path(__file__).resolve().parents[2] / "formal"
_LEAN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*")
LOGGER = logging.getLogger(__name__)


class LeanConfigurationError(RuntimeError):
    """Raised when the local Lean/Lake project cannot be located."""


class LeanTimeoutError(RuntimeError):
    """Raised when Lean does not finish within the configured time limit."""


class MathlibQueryError(RuntimeError):
    """Raised when a mathlib query fails for a reason other than a missing name."""


@dataclass(frozen=True)
class LeanResult:
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    @property
    def successful(self) -> bool:
        return self.returncode == 0

    @property
    def diagnostic(self) -> str:
        return "\n".join(part.rstrip() for part in (self.stdout, self.stderr) if part).strip()


@dataclass(frozen=True)
class MathlibDeclaration:
    name: str
    signature: str


class LeanProject:
    """Run Lean checks inside a pinned Lake project.

    Lean elaboration may execute metaprograms. Callers must still sandbox source
    obtained from an untrusted model; a timeout alone is not a security boundary.
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_FORMAL_ROOT,
        *,
        lake: str | Path | None = None,
        timeout: float = 300.0,
        persistent: bool = True,
    ) -> None:
        self.root = Path(root).resolve()
        self._lake = str(lake) if lake is not None else None
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout
        self.persistent = persistent
        self._server: PersistentLeanServer | None = None
        self._server_lock = threading.RLock()
        atexit.register(self.close)

    def run_source(self, source: str, *, filename: str = "Candidate.lean") -> LeanResult:
        if not source.strip():
            raise ValueError("Lean source must not be empty")
        if not (self.root / "lakefile.toml").is_file():
            raise LeanConfigurationError(f"missing lakefile.toml in {self.root}")
        if not (self.root / "lean-toolchain").is_file():
            raise LeanConfigurationError(f"missing lean-toolchain in {self.root}")

        safe_filename = Path(filename).name
        if not safe_filename.endswith(".lean"):
            safe_filename += ".lean"
        lake = self._resolve_lake()
        if self.persistent:
            with self._server_lock:
                if self._server is None:
                    self._server = PersistentLeanServer(
                        self.root,
                        lake=lake,
                        timeout=self.timeout,
                    )
                return self._server.check(source, filename=safe_filename)
        return self._run_source_once(source, filename=safe_filename, lake=lake)

    def _run_source_once(
        self,
        source: str,
        *,
        filename: str,
        lake: str,
    ) -> LeanResult:
        with tempfile.TemporaryDirectory(prefix="llamanujan-lean-") as directory:
            source_path = Path(directory) / filename
            source_path.write_text(source, encoding="utf-8")
            command = (lake, "env", "lean", str(source_path))
            try:
                process = subprocess.run(
                    command,
                    cwd=self.root,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as error:
                raise LeanTimeoutError(
                    f"Lean exceeded the {self.timeout:g}-second timeout"
                ) from error
        return LeanResult(command, process.returncode, process.stdout, process.stderr)

    def close(self) -> None:
        with self._server_lock:
            if self._server is not None:
                self._server.close()
                self._server = None

    def _resolve_lake(self) -> str:
        if self._lake is not None:
            candidate = shutil.which(self._lake)
            if candidate is None and Path(self._lake).is_file():
                candidate = str(Path(self._lake).resolve())
            if candidate is None:
                raise LeanConfigurationError(f"Lake executable not found: {self._lake}")
            return candidate

        candidate = shutil.which("lake")
        if candidate is not None:
            return candidate
        elan_lake = Path.home() / ".elan" / "bin" / "lake"
        if elan_lake.is_file():
            return str(elan_lake)
        raise LeanConfigurationError(
            "Lake is not available; install elan or pass an explicit lake path"
        )


class PersistentLeanServer:
    """A minimal synchronous LSP client for one long-lived `lake serve` process."""

    def __init__(
        self,
        root: str | Path,
        *,
        lake: str,
        timeout: float,
    ) -> None:
        self.root = Path(root).resolve()
        self.lake = lake
        self.timeout = timeout
        self.command = (
            lake,
            "serve",
            "--",
            "-DstderrAsMessages=false",
            "-Dexperimental.module=true",
        )
        self._process: subprocess.Popen[bytes] | None = None
        self._messages: queue.Queue[dict[str, object]] = queue.Queue()
        self._stderr: deque[str] = deque(maxlen=200)
        self._write_lock = threading.Lock()
        self._request_id = 0
        self._version = 0
        self._opened = False
        self._uri = (self.root / ".llamanujan_persistent.lean").as_uri()

    def check(self, source: str, *, filename: str) -> LeanResult:
        del filename  # A stable URI lets Lean reuse the unchanged import prefix.
        try:
            self._ensure_started()
            self._version += 1
            version = self._version
            if not self._opened:
                self._send_notification(
                    "textDocument/didOpen",
                    {
                        "textDocument": {
                            "uri": self._uri,
                            "languageId": "lean",
                            "version": version,
                            "text": source,
                        }
                    },
                )
                self._opened = True
            else:
                self._send_notification(
                    "textDocument/didChange",
                    {
                        "textDocument": {"uri": self._uri, "version": version},
                        "contentChanges": [{"text": source}],
                    },
                )
            diagnostics = self._wait_for_completion(version)
        except LeanTimeoutError:
            self._terminate()
            raise
        except (BrokenPipeError, EOFError, OSError, RuntimeError) as error:
            diagnostic = self._server_diagnostic(str(error))
            self._terminate()
            raise LeanConfigurationError(diagnostic) from error

        errors = [item for item in diagnostics if item.get("severity", 1) == 1]
        output = "\n".join(
            str(item.get("message", ""))
            for item in diagnostics
            if item.get("severity") in {3, 4}
        )
        rendered = "\n".join(
            _render_lsp_diagnostic(item)
            for item in diagnostics
            if item.get("severity") not in {3, 4}
        )
        return LeanResult(self.command, 1 if errors else 0, output, rendered)

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            try:
                request_id = self._send_request("shutdown", None)
                self._wait_for_response(request_id, min(self.timeout, 2.0))
                self._send_notification("exit", None)
                process.wait(timeout=2.0)
            except Exception:
                pass
        self._terminate()

    def _ensure_started(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        self._terminate()
        started_at = time.monotonic()
        LOGGER.info("starting persistent Lean server: root=%s", self.root)
        try:
            self._process = subprocess.Popen(
                self.command,
                cwd=self.root,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as error:
            raise LeanConfigurationError(
                f"failed to start persistent Lean server: {error}"
            ) from error
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        request_id = self._send_request(
            "initialize",
            {
                "processId": os.getpid(),
                "clientInfo": {"name": "llamanujan", "version": "0.2.0"},
                "rootPath": str(self.root),
                "rootUri": self.root.as_uri(),
                "capabilities": {
                    "textDocument": {
                        "publishDiagnostics": {"relatedInformation": True}
                    },
                    "workspace": {"configuration": True},
                    "lean": {
                        "incrementalDiagnosticSupport": False,
                        "silentDiagnosticSupport": True,
                    },
                },
                "initializationOptions": {"editDelay": 0},
                "workspaceFolders": [
                    {"uri": self.root.as_uri(), "name": self.root.name}
                ],
            },
        )
        self._wait_for_response(request_id, self.timeout)
        self._send_notification("initialized", {})
        self._opened = False
        self._version = 0
        LOGGER.info(
            "persistent Lean server ready: elapsed=%.2fs",
            time.monotonic() - started_at,
        )

    def _wait_for_completion(self, version: int) -> list[dict[str, object]]:
        request_id = self._send_request(
            "textDocument/waitForDiagnostics",
            {"uri": self._uri, "version": version},
        )
        deadline = time.monotonic() + self.timeout
        diagnostics: list[dict[str, object]] = []
        while True:
            message = self._next_message(deadline)
            if message.get("id") == request_id and "method" not in message:
                if "error" in message:
                    raise LeanConfigurationError(
                        f"Lean diagnostic synchronization failed: {message['error']}"
                    )
                return diagnostics
            method = message.get("method")
            params = message.get("params")
            if not isinstance(params, dict):
                continue
            if method == "textDocument/publishDiagnostics":
                if params.get("uri") != self._uri or params.get("version") != version:
                    continue
                values = params.get("diagnostics")
                if isinstance(values, list):
                    received = [item for item in values if isinstance(item, dict)]
                    if params.get("isIncremental"):
                        diagnostics.extend(received)
                    else:
                        diagnostics = received
            elif method == "$/lean/fileProgress":
                document = params.get("textDocument")
                if not isinstance(document, dict):
                    continue
                if document.get("uri") != self._uri:
                    continue
                reported_version = document.get("version")
                if reported_version is not None and reported_version != version:
                    continue
                processing = params.get("processing")
                if isinstance(processing, list) and any(
                    isinstance(item, dict) and item.get("kind") == 2
                    for item in processing
                ):
                    return [
                        {
                            "severity": 1,
                            "message": self._server_diagnostic(
                                "Lean reported a fatal file-processing error"
                            ),
                        }
                    ]

    def _wait_for_response(self, request_id: int, timeout: float) -> object:
        deadline = time.monotonic() + timeout
        deferred: list[dict[str, object]] = []
        try:
            while True:
                message = self._next_message(deadline)
                if message.get("id") == request_id and "method" not in message:
                    if "error" in message:
                        raise LeanConfigurationError(
                            f"Lean server request failed: {message['error']}"
                        )
                    return message.get("result")
                deferred.append(message)
        finally:
            for message in deferred:
                self._messages.put(message)

    def _next_message(self, deadline: float) -> dict[str, object]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise LeanTimeoutError(
                f"persistent Lean server exceeded the {self.timeout:g}-second timeout"
            )
        try:
            message = self._messages.get(timeout=remaining)
        except queue.Empty as error:
            raise LeanTimeoutError(
                f"persistent Lean server exceeded the {self.timeout:g}-second timeout"
            ) from error
        if message.get("_stream") == "eof":
            raise EOFError(self._server_diagnostic("Lean server exited unexpectedly"))
        return message

    def _send_request(self, method: str, params: object) -> int:
        self._request_id += 1
        self._send({"jsonrpc": "2.0", "id": self._request_id, "method": method, "params": params})
        return self._request_id

    def _send_notification(self, method: str, params: object) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _send(self, message: dict[str, object]) -> None:
        process = self._process
        if process is None or process.stdin is None or process.poll() is not None:
            raise BrokenPipeError("Lean server is not running")
        payload = json.dumps(message, ensure_ascii=False).encode("utf-8")
        framed = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload
        with self._write_lock:
            process.stdin.write(framed)
            process.stdin.flush()

    def _read_stdout(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        try:
            while True:
                headers: dict[str, str] = {}
                while True:
                    line = process.stdout.readline()
                    if not line:
                        raise EOFError
                    if line in {b"\r\n", b"\n"}:
                        break
                    name, _, value = line.decode("ascii", errors="replace").partition(":")
                    headers[name.strip().lower()] = value.strip()
                length = int(headers["content-length"])
                raw = process.stdout.read(length)
                if len(raw) != length:
                    raise EOFError
                message = json.loads(raw)
                if not isinstance(message, dict):
                    continue
                if "method" in message and "id" in message:
                    self._respond_to_server_request(message)
                else:
                    self._messages.put(message)
        except (EOFError, KeyError, ValueError, json.JSONDecodeError):
            self._messages.put({"_stream": "eof"})

    def _respond_to_server_request(self, message: dict[str, object]) -> None:
        method = message.get("method")
        params = message.get("params")
        if method == "workspace/configuration" and isinstance(params, dict):
            items = params.get("items")
            result: object = [None] * len(items) if isinstance(items, list) else []
        else:
            result = None
        try:
            self._send({"jsonrpc": "2.0", "id": message.get("id"), "result": result})
        except (BrokenPipeError, OSError):
            pass

    def _read_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        for raw in iter(process.stderr.readline, b""):
            self._stderr.append(raw.decode("utf-8", errors="replace").rstrip())

    def _server_diagnostic(self, message: str) -> str:
        stderr = "\n".join(self._stderr).strip()
        return f"{message}\n{stderr}".strip()

    def _terminate(self) -> None:
        process = self._process
        self._process = None
        self._opened = False
        while not self._messages.empty():
            try:
                self._messages.get_nowait()
            except queue.Empty:
                break
        if process is None:
            return
        LOGGER.info("stopping persistent Lean server")
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.0)


def _render_lsp_diagnostic(diagnostic: dict[str, object]) -> str:
    message = str(diagnostic.get("message", "Lean diagnostic"))
    severity = diagnostic.get("severity")
    label = {1: "error", 2: "warning", 3: "information", 4: "hint"}.get(
        severity, "diagnostic"
    )
    range_value = diagnostic.get("range")
    if isinstance(range_value, dict):
        start = range_value.get("start")
        if isinstance(start, dict):
            line = start.get("line")
            character = start.get("character")
            if isinstance(line, int) and isinstance(character, int):
                return f"{label} at {line + 1}:{character + 1}: {message}"
    return f"{label}: {message}"


class LeanVerifier:
    """Check complete declarations with the kernel selected by the Lake project."""

    def __init__(self, project: LeanProject | None = None) -> None:
        self.project = project or LeanProject()
        self._cache: dict[tuple[tuple[str, ...], str], LeanResult] = {}

    def verify(
        self,
        declaration: str,
        *,
        imports: Sequence[str] = ("LlamanujanFormal",),
    ) -> LeanResult:
        import_tuple = tuple(imports)
        cache_key = (import_tuple, declaration)
        if cache_key in self._cache:
            return self._cache[cache_key]
        import_lines = []
        for module in import_tuple:
            _validate_lean_name(module, "import")
            import_lines.append(f"import {module}")
        source = "\n".join([*import_lines, "", declaration.rstrip(), ""])
        result = self.project.run_source(source, filename="VerificationCandidate.lean")
        self._cache[cache_key] = result
        return result


class MathlibDatabase:
    """Read-only exact-name lookup against the pinned mathlib environment."""

    def __init__(
        self,
        project: LeanProject | None = None,
        *,
        imports: Sequence[str] = ("Mathlib",),
    ) -> None:
        self.project = project or LeanProject()
        self.imports = tuple(imports)
        for module in self.imports:
            _validate_lean_name(module, "import")
        self._cache: dict[str, MathlibDeclaration | None] = {}

    def lookup(self, name: str) -> MathlibDeclaration | None:
        _validate_lean_name(name, "declaration")
        if name in self._cache:
            return self._cache[name]

        import_lines = "\n".join(f"import {module}" for module in self.imports)
        result = self.project.run_source(
            f"{import_lines}\n\n#check {name}\n", filename="MathlibLookup.lean"
        )
        if not result.successful:
            diagnostic = result.diagnostic.lower()
            if "unknown identifier" in diagnostic or "unknown constant" in diagnostic:
                self._cache[name] = None
                return None
            raise MathlibQueryError(result.diagnostic or f"failed to query {name}")

        declaration = MathlibDeclaration(name=name, signature=result.stdout.strip())
        self._cache[name] = declaration
        return declaration

    def contains(self, name: str) -> bool:
        return self.lookup(name) is not None


def _validate_lean_name(name: str, kind: str) -> None:
    if _LEAN_NAME.fullmatch(name) is None:
        raise ValueError(f"invalid Lean {kind} name: {name!r}")

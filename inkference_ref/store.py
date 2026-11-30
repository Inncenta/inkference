"""Read Inkling 2 Mini straight out of Ollama's local model store (no download, no conversion).

The manifest lists one blob per tensor (each blob is a safetensors file) plus JSON config blobs.
Expert-bank blobs hold two tensors: `<name>` (packed uint32) and `<name>_scale` (uint8).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import mlx.core as mx

TENSOR_MEDIA = "application/vnd.ollama.image.tensor"
JSON_MEDIA = "application/vnd.ollama.image.json"


class OllamaStore:
    def __init__(self, model: str = "inkling-2-mini", tag: str = "latest",
                 root: Path = Path.home() / ".ollama/models"):
        self.root = Path(root)
        self.model = model
        self.manifest_path = self.root / "manifests/registry.ollama.ai/library" / model / tag
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"no Ollama manifest for {model}:{tag} at {self.manifest_path}")
        raw = self.manifest_path.read_bytes()
        self.manifest_digest: str = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        self._tensors: dict[str, Path] = {}
        self._configs: dict[str, Path] = {}
        for layer in manifest["layers"]:
            path = self.root / "blobs" / layer["digest"].replace(":", "-")
            if layer["mediaType"] == TENSOR_MEDIA:
                self._tensors[layer["name"]] = path
            elif layer["mediaType"] == JSON_MEDIA:
                self._configs[layer["name"]] = path

    def config_path(self, name: str) -> Path:
        if name not in self._configs:
            raise KeyError(f"config {name!r} is not in the manifest (have: {sorted(self._configs)})")
        return self._configs[name]

    def config_json(self, name: str) -> dict:
        return json.loads(self.config_path(name).read_text())

    def tensor_blob_paths(self) -> dict[str, Path]:
        return dict(self._tensors)

    def load_tensors(self, prefixes: tuple[str, ...] = ("model.llm.",)) -> dict[str, mx.array]:
        """Union of every array stored in the blobs whose manifest name starts with one of `prefixes`.

        mx.load is lazy, so only the tensors that are later evaluated are read from disk."""
        out: dict[str, mx.array] = {}
        for name, path in self._tensors.items():
            if not name.startswith(prefixes):
                continue
            for key, value in mx.load(str(path), format="safetensors").items():
                if key in out:
                    raise ValueError(f"tensor {key!r} appears in more than one blob")
                out[key] = value
        return out


def assert_ollama_unloaded(model: str = "inkling-2-mini", host: str = "http://127.0.0.1:11434") -> None:
    """Refuse to load a second ~20 GB copy of the model on a 36 GB machine.

    Raises if Ollama has `model` loaded or a Strata Inkling engine is running. If Ollama is not running at
    all there is nothing to check, which is the one error this function deliberately tolerates."""
    try:
        with urllib.request.urlopen(f"{host}/api/ps", timeout=3) as response:
            loaded = json.loads(response.read()).get("models", [])
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        loaded = []  # Ollama is not running
    for entry in loaded:
        names = {entry.get("name", ""), entry.get("model", "")}
        if any(n.split(":")[0] == model for n in names):
            raise RuntimeError(
                f"Ollama has {model} loaded (~22 GB). Unload it first: curl -s {host}/api/generate "
                f"-d '{{\"model\":\"{model}\",\"keep_alive\":0}}'")
    strata = subprocess.run(["pgrep", "-f", "strata-inkling"], capture_output=True, text=True)
    if strata.stdout.strip():
        raise RuntimeError("a Strata Inkling engine is running (~22 GB). Stop it first: strata launch --stop")

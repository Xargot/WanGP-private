# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import os
import threading
import time
from contextlib import ExitStack, contextmanager
from urllib.parse import urlsplit, urlunsplit

import requests

from .config import ENGINE_OPENCODE, normalize_llm_config


_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_DEFAULT_URL = "http://127.0.0.1:1234"
_RELEASE_TIMEOUT = 20


def _selected_model(profile):
    if profile.get("provider") == "lmstudio" and urlsplit(profile.get("base_url") or "").hostname in _LOOPBACK:
        return profile.get("model") or ""
    return ""


class _Handoff:
    def __init__(self):
        self.condition = threading.Condition()
        self.inference_count = 0
        self.waiting_generations = 0
        self.generation_thread = None
        self.release_generator = None
        self.release_model = None

    def inference_allowed(self):
        return self.generation_thread is None and not self.waiting_generations

    def claim_generation(self, should_stop):
        with self.condition:
            self.waiting_generations += 1
            try:
                while self.inference_count or self.generation_thread is not None:
                    if should_stop():
                        return False
                    self.condition.wait(0.1)
                if should_stop():
                    return False
                self.generation_thread = threading.get_ident()
                return True
            finally:
                self.waiting_generations -= 1
                self.condition.notify_all()

    def finish_generation(self):
        with self.condition:
            self.release_generator = self.release_model = None
            self.generation_thread = None
            self.condition.notify_all()


_handoff = _Handoff()


class _Inference:
    def __init__(self, handoff, call_tool):
        self.handoff = handoff
        self.call_tool = call_tool
        self.active_tools = 0
        self.active = True
        self.closed = False

    def _set_active(self, active):
        if active != self.active:
            self.handoff.inference_count += 1 if active else -1
            self.active = active
            self.handoff.condition.notify_all()

    def tool(self, name, arguments):
        handoff = self.handoff
        with handoff.condition:
            if self.closed:
                return {"status": "interrupted", "error": "The OpenCode turn has ended."}
            self.active_tools += 1
            self._set_active(False)
            handoff.condition.notify_all()
        try:
            return self.call_tool(name, arguments)
        finally:
            with handoff.condition:
                self.active_tools -= 1
                # OpenCode can request inference again as soon as the last parallel tool returns.
                handoff.condition.wait_for(lambda: self.closed or self.active_tools or handoff.inference_allowed())
                if not self.closed and not self.active_tools:
                    self._set_active(True)

    def close(self):
        with self.handoff.condition:
            self.closed = True
            self._set_active(False)
            self.handoff.condition.notify_all()


@contextmanager
def lmstudio_inference(profile, call_tool, should_stop):
    if not _selected_model(profile):
        yield call_tool
        return
    handoff = _handoff
    if handoff.generation_thread == threading.get_ident():
        # Automatic prompt enhancement runs on the generation thread and can use the GPU in its own phase.
        handoff.release_generator()
        try:
            yield call_tool
        finally:
            handoff.release_model()
        return
    inference = None
    with handoff.condition:
        while not handoff.inference_allowed() and not should_stop():
            handoff.condition.wait(0.1)
        if not should_stop():
            inference = _Inference(handoff, call_tool)
            handoff.inference_count += 1
    try:
        yield inference.tool if inference is not None else None
    finally:
        if inference is not None:
            inference.close()


def _native_connection(backend, *, lookup_timeout=None):
    if lookup_timeout is None:
        backend._ensure_server()
    path = "/api/provider/lmstudio" if backend._api == 2 else "/config/providers"
    deadline = time.monotonic() + 5 if lookup_timeout is None else None
    while True:
        response = requests.get(backend.base_url + path, auth=backend._auth(), timeout=lookup_timeout or 10, allow_redirects=False)
        # OpenCode 2 can report healthy before its local provider discovery completes.
        if deadline is None or backend._api != 2 or response.status_code != 404 or time.monotonic() >= deadline:
            break
        time.sleep(0.25)
    if response.status_code != 200:
        raise RuntimeError(f"Could not look up the OpenCode LM Studio endpoint (HTTP {response.status_code}).")
    payload = response.json()
    if backend._api == 2:
        provider = payload.get("data", {})
        if provider.get("id") != "lmstudio":
            raise RuntimeError("OpenCode did not report an LM Studio provider.")
        settings = provider.get("settings") or {}
    else:
        provider = next((item for item in payload.get("providers", []) if item.get("id") == "lmstudio"), None)
        if provider is None:
            raise RuntimeError("OpenCode did not report an LM Studio provider.")
        settings = provider.get("options") or {}
    endpoint = urlsplit(settings.get("baseURL") or _DEFAULT_URL)
    if endpoint.hostname not in _LOOPBACK:
        return None
    if endpoint.scheme not in {"http", "https"} or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
        raise RuntimeError("The local LM Studio endpoint is not a supported HTTP URL.")
    path = endpoint.path.rstrip("/").removesuffix("/api/v1").removesuffix("/v1")
    base = urlunsplit((endpoint.scheme, endpoint.netloc, path, "", ""))
    key = os.environ.get("LMSTUDIO_API_KEY") or settings.get("apiKey")
    return base, {"Authorization": f"Bearer {key}"} if key else {}


def _native_request(connection, route, payload=None, *, timeout=10):
    base, headers = connection
    method = "GET" if payload is None else "POST"
    try:
        response = requests.request(method, f"{base}/api/v1/models{route}", json=payload, headers=headers, timeout=timeout, allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f"LM Studio model management failed (HTTP {response.status_code}).")
        return response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError("LM Studio's native model management API did not respond.") from exc


def _loaded_instances(connection):
    return {model["key"]: [item["id"] for item in model["loaded_instances"]]
            for model in _native_request(connection, "")["models"]}


def loaded_context_window(backend, model):
    """Read the loaded instance's limit without starting or loading anything."""
    if not model or urlsplit(backend.base_url).hostname not in _LOOPBACK:
        return 0
    try:
        connection = _native_connection(backend, lookup_timeout=1)
        if connection is None:
            return 0
        rows = _native_request(connection, "", timeout=1)["models"]
        exact, by_key = [], []
        for row in rows:
            for instance in row["loaded_instances"]:
                if instance["id"] == model:
                    exact.append(instance)
                if row["key"] == model:
                    by_key.append(instance)
        matches = exact or by_key
        if len(matches) == 1:
            context = matches[0]["config"]["context_length"]
            if type(context) is int and context > 0:
                return context
    except (requests.RequestException, RuntimeError, TypeError, ValueError, KeyError, AttributeError):
        pass  # Context reporting is optional when the API or instance is unavailable.
    return 0


def _unload_model(connection, model, free_vram):
    loaded = _loaded_instances(connection)
    instances = loaded.get(model)
    if model in (instances or []) or (instances is None and any(model in ids for ids in loaded.values())):
        instance = model
    elif instances is None:
        raise RuntimeError("The local LM Studio API did not list Deepy's selected model.")
    elif len(instances) == 1:
        instance = instances[0]
    elif len(instances) > 1:
        raise RuntimeError("LM Studio has multiple instances of Deepy's model. Select its exact instance before generation.")
    else:
        return

    before = free_vram()
    try:
        result = _native_request(connection, "/unload", {"instance_id": instance})
    except RuntimeError:
        # An idle eviction or a lost response can race the unload request.
        if any(instance in ids for ids in _loaded_instances(connection).values()):
            raise
    else:
        if result.get("instance_id") != instance:
            raise RuntimeError("LM Studio did not confirm unloading Deepy's model.")
    deadline = time.monotonic() + _RELEASE_TIMEOUT
    while True:
        still_loaded = any(instance in ids for ids in _loaded_instances(connection).values())
        after = free_vram()
        if not still_loaded and (before is None or after is not None and after > before):
            released = "" if before is None else f", CUDA free memory increased {(after - before) // (1024 * 1024)} MiB"
            print(f"[Deepy] LM Studio unloaded {instance}{released}.", flush=True)
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Could not confirm LM Studio released Deepy's model and CUDA memory before generation.")
        time.sleep(0.25)


@contextmanager
def generation_vram_handoff(server_config, *, should_stop, free_vram, release_generation_vram, report):
    from shared.deepy.config import normalize_deepy_enabled, normalize_deepy_type
    from .opencode_backend import OpenCodeBackend

    config = normalize_llm_config(server_config)
    profile = config["profiles"][ENGINE_OPENCODE]
    model = _selected_model(profile) if config["deepy"] == ENGINE_OPENCODE else ""
    if not model or not normalize_deepy_enabled(server_config.get("deepy_enabled", 0)) or normalize_deepy_type(server_config.get("deepy_type", "")) != "prime":
        yield True
        return

    handoff = _handoff
    report("Waiting to hand the GPU from Deepy to generation...")
    if not handoff.claim_generation(should_stop):
        yield False
        return
    with ExitStack() as cleanup:
        cleanup.callback(handoff.finish_generation)
        backend = OpenCodeBackend(profile)
        cleanup.callback(backend.close)
        connection = _native_connection(backend)
        if connection is None:
            cleanup.close()
            yield not should_stop()
            return
        report("Releasing Deepy's LM Studio model before generation...")
        handoff.release_generator = release_generation_vram
        handoff.release_model = lambda: _unload_model(connection, model, free_vram)
        handoff.release_model()
        if should_stop():
            yield False
            return
        cleanup.callback(release_generation_vram)
        yield True

"""Cold candidate execution. Keep the original proposal intact for history and deduplication."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shutil

from redrsi_serve.engine_taxonomy import TIER_COLD_RESTART


def resolve_cold(req):
    req.declared_eval_tier = req.resolved_eval_tier = TIER_COLD_RESTART
    req.recapture_decode_graph = None
    return req


def merge_launch(base, updates):
    result = dict(base)
    for key, value in updates.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = value
    return result


_GRAPH_FLAGS = {
    ("decode", "max_bs"): ("cuda_graph_max_bs_decode", "cuda_graph_max_bs"),
    ("decode", "bs"): ("cuda_graph_bs_decode", "cuda_graph_bs"),
    ("decode", "backend"): ("cuda_graph_backend_decode",),
    ("prefill", "backend"): ("cuda_graph_backend_prefill",),
    ("prefill", "max_bs"): ("cuda_graph_max_bs_prefill",),
    ("prefill", "bs"): ("cuda_graph_bs_prefill",),
    ("prefill", "max_seq_len"): ("cuda_graph_max_seq_len_prefill",),
    ("prefill", "max_context_size"): ("cuda_graph_prefill_max_context",),
}
_GRAPH_KEYS = {"cuda_graph_config", "disable_cuda_graph", "disable_decode_cuda_graph",
               "disable_prefill_cuda_graph"} | {k for flags in _GRAPH_FLAGS.values() for k in flags}


def _graph_json(launch):
    raw = launch.get("cuda_graph_config")
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    if not isinstance(raw, dict) or not all(isinstance(v, dict) for v in raw.values()):
        return None
    return {phase: dict(values) for phase, values in raw.items()}


def _graph_fields(launch, *, proposal=False):
    """Resolve SGLang's flags in order of increasing priority. False switches
    in a proposal re-enable the phase, unlike False defaults in a ping."""
    fields = {}
    for phase, default in (("decode", "full"), ("prefill", "breakable")):
        switch = launch.get(f"disable_{phase}_cuda_graph")
        if launch.get("disable_cuda_graph") or switch:
            fields[phase, "backend"] = "disabled"
        if proposal and switch is False:
            fields[phase, "backend"] = default
    for field, flags in _GRAPH_FLAGS.items():
        for key in flags:
            if launch.get(key) is not None:
                fields[field] = launch[key]
                break
    for phase, settings in (_graph_json(launch) or {}).items():
        for key, value in settings.items():
            if value is not None:
                fields[phase, key] = value
    return fields


def graph_mismatch(expected_updates, observed):
    """Report only an explicit disagreement in a worker's resolved graph settings."""
    actual = _graph_fields(observed or {})
    for field, value in _graph_fields(expected_updates, proposal=True).items():
        if field in actual and actual[field] != value:
            phase, key = field
            return f"cuda_graph_config.{phase}.{key} expected {value!r}, observed {actual[field]!r}"
    return ""


def _batch_limit(sizes):
    if isinstance(sizes, (list, tuple)) and sizes and all(type(n) is int for n in sizes):
        return max(sizes)
    return None


def graph_changed_keys(before, after):
    """Expose equivalent frozen CLI keys for changed JSON fields and aliases."""
    old, new = _graph_fields(before), _graph_fields(after)
    for fields in (old, new):
        maximum = _batch_limit(fields.get(("decode", "bs")))
        if maximum is not None:
            fields.setdefault(("decode", "max_bs"), maximum)
    changed = set()
    for phase, key in old.keys() | new.keys():
        prior, current = old.get((phase, key)), new.get((phase, key))
        if prior != current:
            changed.update(_GRAPH_FLAGS.get((phase, key), ()))
            if key == "backend" and "disabled" in (prior, current):
                changed.add(f"disable_{phase}_cuda_graph")
    return changed


def _derive_sglang_updates(base, updates, schema, observed=None, overrides=None):
    """Materialize the coupled settings formerly computed in a live worker."""
    observed, overrides = observed or {}, overrides or {}
    changes = {**updates, **overrides}
    result = dict(changes)
    chunk = changes.get("chunked_prefill_size")
    limit = observed.get("max_prefill_tokens") or base.get("max_prefill_tokens")
    if (isinstance(chunk, int) and isinstance(limit, int) and chunk > limit > 0
            and chunk != (observed.get("chunked_prefill_size") or base.get("chunked_prefill_size"))
            and "max_prefill_tokens" not in changes):
        result["max_prefill_tokens"] = chunk

    if not changes.keys() & (_GRAPH_KEYS | {"max_running_requests"}):
        return result
    inherited = _graph_json(base)
    explicit, stage = _graph_json(updates), _graph_json(overrides)
    if inherited is None or explicit is None or stage is None:
        return result  # Leave malformed input for the native CLI to reject.

    # Do not copy resolved defaults into the next CLI: SGLang locks every
    # field supplied in JSON, including otherwise adaptive graph policies.
    old = {**_graph_fields(base), **_graph_fields(observed)}
    wanted = {}
    # A stage can replace a global switch (including with False). Nested
    # stage JSON replaces only the explicitly supplied fields.
    common = {k: v for k, v in updates.items() if k not in overrides or k == "cuda_graph_config"}
    for source in (common, overrides):
        if source.get("disable_cuda_graph") is False and old.get(("decode", "backend")) == "disabled":
            wanted["decode", "backend"] = "full"
        wanted.update(_graph_fields(source, proposal=True))

    prior = old.get(("decode", "max_bs")) or _batch_limit(old.get(("decode", "bs")))
    if prior is not None:
        old["decode", "max_bs"] = prior
    sizes = wanted.get(("decode", "bs"))
    maximum = wanted.get(("decode", "max_bs"))
    running = changes.get("max_running_requests")
    size_limit = _batch_limit(sizes)
    if size_limit is not None:
        # SGLang sets max_bs to max(bs) during memory resolution.
        wanted["decode", "max_bs"] = size_limit
    elif sizes is None:
        if (maximum is None and isinstance(running, int) and isinstance(prior, int)
                and 0 < prior < running
                and running != (observed.get("max_running_requests") or base.get("max_running_requests"))):
            maximum = wanted["decode", "max_bs"] = running
        if isinstance(maximum, int) and maximum != prior and 0 < maximum <= 65536:
            ladder = [1, 2, 4, 8, *range(16, min(maximum, 256) + 1, 8), *range(272, maximum + 1, 16)]
            wanted["decode", "bs"] = sorted({n for n in ladder if n <= maximum} | {maximum})

    # Render only the changed fields. A new flag outranks inherited JSON,
    # while explicit JSON within the same proposal outranks its flat flags.
    for key in changes.keys() & _GRAPH_KEYS:
        if changes[key] is not None:
            result.pop(key)
    if "cuda_graph_config" in changes and changes["cuda_graph_config"] is None:
        inherited = {}
    changed = {key: val for key, val in wanted.items() if old.get(key) != val}
    if not changed:
        return result
    if base.get("disable_cuda_graph") and any(
            key == "backend" and value != "disabled" for (_, key), value in changed.items()):
        result["disable_cuda_graph"] = False
        for phase in ("decode", "prefill"):
            if old.get((phase, "backend")) == "disabled":
                changed.setdefault((phase, "backend"), "disabled")
    if changes.get("disable_cuda_graph") and all(
            wanted.get((phase, "backend")) == "disabled" for phase in ("decode", "prefill")):
        result["disable_cuda_graph"] = True

    modern = any({"cuda_graph_config", "cuda_graph_max_bs_decode", "cuda_graph_bs_decode"} & cfg.keys()
                 for cfg in (base, changes, observed))
    for (phase, key), value in changed.items():
        flags = _GRAPH_FLAGS.get((phase, key), ())
        nested = any(key in cfg.get(phase, {}) for cfg in (inherited, explicit, stage))
        target = next((flag for flag in flags if flag in schema), None)
        if not schema and flags:
            target = flags[0] if modern else flags[-1]
        if key == "backend":
            switch = f"disable_{phase}_cuda_graph"
            if base.get(switch) and value != "disabled":
                result[switch] = False
            if (value == "disabled" and not nested and not any(flag in base or flag in changes for flag in flags)
                    and (not schema or switch in schema or result.get("disable_cuda_graph"))):
                if not result.get("disable_cuda_graph"):
                    result[switch] = True
                continue
        if nested or (not target and "cuda_graph_config" in schema):
            inherited.setdefault(phase, {})[key] = value
            result["cuda_graph_config"] = inherited
            target = None
        elif target:
            result[target] = value
        elif key == "backend" and switch in schema:
            result[switch] = value == "disabled"
        for flag in flags:
            if flag in base and flag != target:
                result[flag] = None
    return result


def effective_updates(engine, req, *, baseline=None, stages=None, observed=None):
    """Derive launch deltas from the same accepted snapshot for preflight and evaluation."""
    if getattr(engine, "cold_only", False) is not True or engine.engine_kind != "sglang":
        return req
    base = engine.launch_cfg if baseline is None else baseline
    schema = getattr(engine, "_cli_schema_cache", {}) or {}
    if observed is None:
        observed = getattr(engine, "accepted_runtime_launch", {}) or {}
    if not engine.decode_host:
        common = _derive_sglang_updates(base, req.launch_updates, schema, observed.get("single"))
        if req.prefill_launch_updates or req.decode_launch_updates:
            raise ValueError("Per-stage launch changes require a split prefill/decode deployment")
        return dataclasses.replace(req, launch_updates=common)

    # Resolve each stage independently. Share graph deltas only if both
    # workers need the same settings, including the full merged graph JSON.
    common = {key: value for key, value in req.launch_updates.items() if key not in _GRAPH_KEYS}
    prior, merged = {}, {}
    for stage in ("prefill", "decode"):
        prior[stage] = getattr(engine, stage + "_overrides") if stages is None else stages.get(stage, {})
        merged[stage] = _derive_sglang_updates(
            {**base, **prior[stage]}, req.launch_updates, schema, observed.get(stage),
            getattr(req, stage + "_launch_updates"))
    for key in _GRAPH_KEYS & merged["prefill"].keys() & merged["decode"].keys():
        if merged["prefill"][key] == merged["decode"][key]:
            common[key] = merged["prefill"][key]

    def stage_delta(stage):
        delta = {k: None for k in common if k in prior[stage]}
        delta.update({k: v for k, v in merged[stage].items() if k not in common or v != common[k]})
        return delta

    return dataclasses.replace(req, launch_updates=common,
                               prefill_launch_updates=stage_delta("prefill"),
                               decode_launch_updates=stage_delta("decode"))


def extension_key(extension):
    contents = json.dumps(dataclasses.asdict(extension), sort_keys=True).encode()
    return hashlib.sha256(contents).hexdigest()


def activate_extensions(engine, manifest):
    """Expose only this version's native builds, never a pending or rejected same-name build."""
    root = engine.run_dir / "csrc_ext"
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    active = root / "active" / key
    active.mkdir(parents=True, exist_ok=True)
    for name, build_id in manifest.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{2,48}", name) or not re.fullmatch(r"[0-9a-f]{64}", build_id):
            raise ValueError("Invalid native extension manifest")
        artifact = root / "builds" / build_id / (name + ".so")
        if not artifact.is_file():
            raise FileNotFoundError(f"Missing precompiled extension {name}")
        shutil.copy2(artifact, active / artifact.name)
    if manifest and (engine.decode_host or engine.peer_hosts):
        engine._sync_rel_paths_to_all_peers(engine.run_dir, [str(active.relative_to(engine.run_dir))])
    engine.csrc_build_dir = active
    engine._active_extensions = dict(manifest)
    engine._ipc_has_native_extension = bool(manifest)

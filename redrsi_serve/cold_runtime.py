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


def _derive_sglang_updates(base, updates, schema):
    """Materialize the coupled prefill and graph settings formerly computed in a live worker."""
    result = dict(updates)
    chunk = updates.get("chunked_prefill_size")
    limit = base.get("max_prefill_tokens")
    if (isinstance(chunk, int) and isinstance(limit, int) and chunk > limit > 0
            and "max_prefill_tokens" not in updates):
        result["max_prefill_tokens"] = chunk

    if not updates.keys() & {"max_running_requests", "cuda_graph_max_bs_decode", "cuda_graph_max_bs",
                             "cuda_graph_bs_decode", "cuda_graph_bs"}:
        return result
    # Don't shadow a legacy alias with the previous value of its modern equivalent.
    def set_alias(modern, legacy, value):
        target = modern if modern in schema or (not schema and (modern in base or modern in updates)) else legacy
        if schema and target not in schema:
            return
        result[target] = value
        other = legacy if target == modern else modern
        if other in base or other in updates:
            result[other] = None

    sizes = updates.get("cuda_graph_bs_decode", updates.get("cuda_graph_bs"))
    maximum = updates.get("cuda_graph_max_bs_decode", updates.get("cuda_graph_max_bs"))
    if isinstance(sizes, (list, tuple)) and sizes:
        if not ({"cuda_graph_max_bs_decode", "cuda_graph_max_bs"} & updates.keys()):
            maximum = max(sizes)
    elif not ({"cuda_graph_max_bs_decode", "cuda_graph_max_bs"} & updates.keys()):
        running = updates.get("max_running_requests")
        old_sizes = base.get("cuda_graph_bs_decode") or base.get("cuda_graph_bs") or []
        prior = base.get("cuda_graph_max_bs_decode") or base.get("cuda_graph_max_bs") or max(old_sizes, default=0)
        if isinstance(running, int) and isinstance(prior, int) and 0 < prior < running:
            maximum = running
    if isinstance(maximum, int) and maximum > 0:
        set_alias("cuda_graph_max_bs_decode", "cuda_graph_max_bs", maximum)
        if not ({"cuda_graph_bs_decode", "cuda_graph_bs"} & updates.keys()):
            # Match the old capture ladder. Bound expansion for invalid proposals.
            if maximum <= 65536:
                ladder = [1, 2, 4, 8, *range(16, min(maximum, 256) + 1, 8), *range(272, maximum + 1, 16)]
                sizes = sorted({n for n in ladder if n <= maximum} | {maximum})
    if sizes is not None:
        set_alias("cuda_graph_bs_decode", "cuda_graph_bs", sizes)
    return result


def effective_updates(engine, req, *, baseline=None, stages=None, observed=None):
    """Derive launch deltas from the same accepted snapshot for preflight and evaluation."""
    if getattr(engine, "cold_only", False) is not True or engine.engine_kind != "sglang":
        return req
    base = engine.launch_cfg if baseline is None else baseline
    schema = getattr(engine, "_cli_schema_cache", {}) or {}
    if observed is None:
        observed = getattr(engine, "accepted_runtime_launch", {}) or {}
    # A minimal launch omits engine defaults. Read them from the accepted
    # generation, but only materialize settings affected by this proposal.
    if not engine.decode_host:
        common = _derive_sglang_updates({**(observed.get("single") or {}), **base}, req.launch_updates, schema)
        if req.prefill_launch_updates or req.decode_launch_updates:
            raise ValueError("Per-stage launch changes require a split prefill/decode deployment")
        return dataclasses.replace(req, launch_updates=common)

    # Stage limits can differ. Do not infer a global cap from one stage and
    # overwrite an independently sized pool on the other.
    common = _derive_sglang_updates({}, req.launch_updates, schema)

    def stage_delta(stage, overrides):
        prior = getattr(engine, stage + "_overrides") if stages is None else stages.get(stage, {})
        # Explicit stage changes outrank global changes, which outrank older overrides.
        merged = _derive_sglang_updates({**(observed.get(stage) or {}), **base, **prior},
                                         {**req.launch_updates, **overrides}, schema)
        delta = {k: None for k in common if k in prior}
        delta.update({k: v for k, v in merged.items()
                      if k in overrides or k not in common or v != common[k]})
        return delta

    return dataclasses.replace(req, launch_updates=common,
                               prefill_launch_updates=stage_delta("prefill", req.prefill_launch_updates),
                               decode_launch_updates=stage_delta("decode", req.decode_launch_updates))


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

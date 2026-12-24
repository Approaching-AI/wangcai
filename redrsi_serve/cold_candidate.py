"""Resolve cold proposals against an accepted parent, without rewriting the audit request."""

from __future__ import annotations

import dataclasses
import os

from redrsi_serve.cold_runtime import effective_updates, graph_changed_keys, merge_launch
from redrsi_serve.governance.contracts import PatchRequest
from redrsi_serve.governance.sandbox import IMMUTABLE_LAUNCH_KEYS, COLD_MANAGED_LAUNCH_KEYS


def _delta(before, after, observed):
    # Explicit removal of a flag restores engine defaults. An observed default
    # only establishes equivalence for a value that the worker will receive.
    return {k: after.get(k) for k in before.keys() | after.keys()
            if before.get(k) != after.get(k)
            and (k not in after or k not in observed or after[k] != observed[k])}


@dataclasses.dataclass(frozen=True)
class ColdCandidate:
    execution: PatchRequest
    changes: PatchRequest
    acl: PatchRequest
    error: str = ""
    graph_keys: frozenset = frozenset()

    def by_stage(self, split):
        if split:
            return {"prefill": self.changes.prefill_launch_updates, "decode": self.changes.decode_launch_updates}
        return {"single": self.changes.launch_updates}

    def has_launch_change(self):
        req = self.changes
        return bool(req.launch_updates or req.prefill_launch_updates or req.decode_launch_updates)

    def is_noop(self):
        req = self.changes
        return not (req.all_edits() or req.cuda_extension or req.env_updates or self.has_launch_change())


def cold_candidate(engine, req, *, baseline=None, stages=None, observed=None):
    """Use an immutable parent on CPU, and recompute on the GPU consumer after queuing."""
    from redrsi_serve.runtime.hardware import stage_launch, uses_dp_pool, _PREFILL_ONLY_KEYS, _DECODE_ONLY_KEYS

    if baseline is None:
        baseline = engine.launch_cfg
    if stages is None:
        stages = {k: getattr(engine, k + "_overrides", {}) for k in ("env", "prefill", "decode")}
    if observed is None:
        observed = getattr(engine, "accepted_runtime_launch", {}) or {}
    split = bool(getattr(engine, "decode_host", ""))
    if not split and (req.prefill_launch_updates or req.decode_launch_updates):
        return ColdCandidate(req, req, req, "Stage overrides require a split prefill/decode deployment")

    # Derive BEFORE discarding repeats: an explicit cap can suppress a default
    # expansion, and an unchanged common setting can clear an old stage override.
    applied = effective_updates(engine, req, baseline=baseline, stages=stages, observed=observed)
    launch = merge_launch(baseline, applied.launch_updates)
    env = stages.get("env") or {}
    env_delta = _delta(env, merge_launch(env, req.env_updates), {})
    delta = {}
    error = ""
    written = set(_delta(baseline, launch, {}))
    graph_keys = set()
    if split:
        if not uses_dp_pool(launch):
            for stage, excluded in (("prefill", _DECODE_ONLY_KEYS), ("decode", _PREFILL_ONLY_KEYS)):
                ignored = excluded.intersection(getattr(req, stage + "_launch_updates"))
                if ignored:
                    error = f"Invalid {stage} override: {sorted(ignored)} would be ignored by this stage"
        for stage in ("prefill", "decode"):
            prior = stages.get(stage) or {}
            overrides = merge_launch(prior, getattr(applied, stage + "_launch_updates"))
            written.update(_delta(prior, overrides, {}))
            old = stage_launch(baseline, prior, stage)
            new = stage_launch(launch, overrides, stage)
            delta[stage + "_launch_updates"] = _delta(old, new, observed.get(stage) or {})
            graph_keys.update(graph_changed_keys(old, new))
        # Physical stage maps describe the actual changes, including inherited flags.
        delta["launch_updates"] = {}
    else:
        delta["launch_updates"] = _delta(baseline, launch, observed.get("single") or {})
        if engine.engine_kind == "sglang":
            graph_keys.update(graph_changed_keys(baseline, launch))

    changes = dataclasses.replace(req, **delta, env_updates=env_delta)
    changed_keys = set().union(*delta.values())
    # Check deployment locks on derived changes too. Do not give the agent
    # extra CLI permissions just because the engine couples two settings.
    locked = IMMUTABLE_LAUNCH_KEYS | COLD_MANAGED_LAUNCH_KEYS | {
        k.strip().replace("-", "_") for k in os.environ.get("ORSI_FORBIDDEN_LAUNCH_KEYS", "").split(",") if k.strip()
    }
    # stage_launch also injects transport defaults when switching topology.
    # Only writes to the actual saved settings and equivalent graph controls
    # must be checked against the deployment contract.
    forbidden = locked.intersection(written | graph_keys)
    if forbidden:
        error = f"Effective launch changes a frozen key: {sorted(forbidden)}"

    # Validate agent-supplied keys (including unknown names and bad types),
    # not controller-derived settings that may be outside the role's scope.
    def relevant(values, prior):
        return {k: v for k, v in values.items() if k in changed_keys or k in COLD_MANAGED_LAUNCH_KEYS
                or k not in prior or type(prior[k]) is not type(v) or prior[k] != v}

    parent = {**(observed.get("single") or {}), **baseline}
    acl = dataclasses.replace(req, launch_updates=relevant(req.launch_updates, parent),
                              env_updates={k: v for k, v in req.env_updates.items() if k not in env or env[k] != v})
    if split:
        for stage in ("prefill", "decode"):
            attr = stage + "_launch_updates"
            prior = {**(observed.get(stage) or {}), **baseline, **(stages.get(stage) or {})}
            setattr(acl, attr, relevant(getattr(req, attr), prior))
    plan = ColdCandidate(applied, changes, acl, error, frozenset(graph_keys))
    # A queued launch-only no-op can become real if its parent changes.
    # Validate its original ACL now and defer the no-op verdict until dispatch.
    if plan.is_noop():
        return dataclasses.replace(plan, acl=req)
    return plan

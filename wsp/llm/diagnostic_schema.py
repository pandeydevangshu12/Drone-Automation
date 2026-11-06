"""JSON schemas for the file-based LLM interface (Claude Code reads reports, writes these documents).

Phase 3 uses DIAGNOSTIC_SCHEMA only (read-only reasoning). PATCH_SCHEMA is defined now so the contract is
fixed before any editor exists; nothing in this phase applies patches.

    python -m wsp.llm.diagnostic_schema validate path/to/doc.json   # auto-detects by "kind"
"""
from __future__ import annotations

import json
import sys

CONFIDENCE = ["low", "medium", "high"]

DIAGNOSTIC_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "WSP diagnostic report",
    "type": "object",
    "required": ["kind", "id", "parent_checkpoint_sha256", "observed_failure", "evidence", "hypotheses",
                 "proposed_experiments", "insufficient_evidence"],
    "additionalProperties": False,
    "properties": {
        "kind": {"const": "diagnostic"},
        "id": {"type": "string", "pattern": "^DX-[0-9]{3,}$"},
        "parent_checkpoint_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "tier": {"enum": ["synthetic", "airsim"]},
        "observed_failure": {"type": "string", "minLength": 10},
        "evidence": {"type": "array", "minItems": 1, "items": {
            "type": "object", "required": ["type", "source", "statement"], "additionalProperties": False,
            "properties": {"type": {"const": "measured"}, "source": {"type": "string"},
                           "statement": {"type": "string"}}}},
        "hypotheses": {"type": "array", "items": {
            "type": "object", "required": ["type", "statement", "confidence", "locations", "would_falsify"],
            "additionalProperties": False,
            "properties": {"type": {"const": "hypothesis"}, "statement": {"type": "string"},
                           "confidence": {"enum": CONFIDENCE},
                           "locations": {"type": "array", "items": {"type": "string"}},
                           "would_falsify": {"type": "string"}}}},
        "proposed_experiments": {"type": "array", "items": {
            "type": "object", "required": ["description", "expected_outcome", "regression_risks"],
            "additionalProperties": False,
            "properties": {"description": {"type": "string"}, "expected_outcome": {"type": "string"},
                           "regression_risks": {"type": "array", "items": {"type": "string"}}}}},
        "insufficient_evidence": {"type": "boolean"},
        "notes": {"type": "string"},
    },
}

PATCH_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "WSP parameter patch proposal",
    "type": "object",
    "required": ["kind", "id", "parent_checkpoint_sha256", "diagnostic_id", "hypothesis", "rationale",
                 "edits", "gradient_free"],
    "additionalProperties": False,
    "properties": {
        "kind": {"const": "patch"},
        "id": {"type": "string", "pattern": "^PT-[0-9]{3,}$"},
        "parent_checkpoint_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "diagnostic_id": {"type": "string", "pattern": "^DX-[0-9]{3,}$"},
        "hypothesis": {"type": "string"},
        "rationale": {"type": "string"},
        "gradient_free": {"const": True},
        "edits": {"type": "array", "minItems": 1, "maxItems": 4096, "items": {
            "type": "object", "required": ["tensor", "index", "old_value", "new_value"], "additionalProperties": False,
            "properties": {
                # Actor tensors only; the critic does not affect deterministic behaviour.
                "tensor": {"enum": ["mlp_extractor.policy_net.0.weight", "mlp_extractor.policy_net.0.bias",
                                    "mlp_extractor.policy_net.2.weight", "mlp_extractor.policy_net.2.bias",
                                    "action_net.weight", "action_net.bias", "log_std"]},
                "index": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1, "maxItems": 2},
                "old_value": {"type": "number"},
                "new_value": {"type": "number"}}}},
        "expected_effect": {"type": "string"},
        "regression_risks": {"type": "array", "items": {"type": "string"}},
    },
}


def _check(doc, schema, path="$") -> list[str]:
    """Minimal validator for the subset of JSON Schema used above (no external dependency)."""
    errs: list[str] = []
    if "const" in schema and doc != schema["const"]:
        errs.append(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and doc not in schema["enum"]:
        errs.append(f"{path}: {doc!r} not in {schema['enum']}")
    t = schema.get("type")
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float)}
    if t and (not isinstance(doc, types[t]) or (t in ("integer", "number") and isinstance(doc, bool))):
        return errs + [f"{path}: expected {t}"]
    if t == "object":
        for k in schema.get("required", []):
            if k not in doc:
                errs.append(f"{path}: missing '{k}'")
        props = schema.get("properties", {})
        for k, v in doc.items():
            if k in props:
                errs += _check(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected key '{k}'")
    elif t == "array":
        if len(doc) < schema.get("minItems", 0) or len(doc) > schema.get("maxItems", 10 ** 9):
            errs.append(f"{path}: array length {len(doc)} out of bounds")
        for i, item in enumerate(doc):
            errs += _check(item, schema.get("items", {}), f"{path}[{i}]")
    elif t == "string":
        import re
        if len(doc) < schema.get("minLength", 0):
            errs.append(f"{path}: too short")
        if "pattern" in schema and not re.match(schema["pattern"], doc):
            errs.append(f"{path}: does not match {schema['pattern']}")
    elif t in ("integer", "number") and "minimum" in schema and doc < schema["minimum"]:
        errs.append(f"{path}: below minimum")
    return errs


def validate(doc: dict) -> list[str]:
    kind = doc.get("kind") if isinstance(doc, dict) else None
    schema = {"diagnostic": DIAGNOSTIC_SCHEMA, "patch": PATCH_SCHEMA}.get(kind)
    if schema is None:
        return ["$: 'kind' must be 'diagnostic' or 'patch'"]
    return _check(doc, schema)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "validate":
        errors = validate(json.load(open(sys.argv[2])))
        print("VALID" if not errors else "\n".join(errors))
        sys.exit(1 if errors else 0)
    if len(sys.argv) == 2 and sys.argv[1] == "dump":
        print(json.dumps({"diagnostic": DIAGNOSTIC_SCHEMA, "patch": PATCH_SCHEMA}, indent=2))
        sys.exit(0)
    sys.exit("usage: python -m wsp.llm.diagnostic_schema validate DOC.json | dump")

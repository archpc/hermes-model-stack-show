#!/usr/bin/env python3
"""Print the Hermes model stack resolved from config (read-only).

Run with the Hermes venv python so defaults merge correctly:
  ~/.hermes/hermes-agent/venv/bin/python show_stack.py [--live] [--json]

--live  query the public OpenRouter catalog (no key) for listing/price/context.
--json  machine-readable output.
Never prints secrets: api_key/token/secret fields are skipped.
"""
import json
import sys
import urllib.request
from collections import Counter

sys.path.insert(0, str(__import__("pathlib").Path.home() / ".hermes/hermes-agent"))
from hermes_cli.config import load_config_readonly  # noqa: E402

CATALOG_URL = "https://openrouter.ai/api/v1/models"
NON_ROLE_AUX = {"openrouter_model", "free_only", "stream_only_base_urls", "transient_retries"}


def pin(extra_body):
    p = (extra_body or {}).get("provider") or {}
    if not p:
        return ""
    s = ",".join(p.get("order", []) or p.get("only", []))
    if p.get("allow_fallbacks") is False:
        s += " (no fallback)"
    return s


def reasoning(sec):
    eff = sec.get("reasoning_effort")
    r = (sec.get("extra_body") or {}).get("reasoning") or {}
    if r.get("enabled") is False:
        return f"{eff or ''} [reasoning off]".strip()
    return str(eff) if eff not in (None, "") else "default"


def alias_fields(target, default_provider=""):
    """Return (model, provider, note) for one ``model.aliases`` entry.

    Config accepts two shapes (see ``hermes_cli.model_switch._load_direct_aliases``):
    a mapping ``{model, provider, ...}`` or a string ``provider/model`` (bare
    ``model`` falls back to ``model.provider``). Anything else is reported as an
    invalid alias instead of being rendered as a raw Python object.
    """
    if isinstance(target, dict):
        model = str(target.get("model") or "").strip()
        if not model:
            return "", "", "INVALID alias (mapping has no model)"
        provider = str(target.get("provider") or "").strip()
        return model, provider or default_provider, ""
    if isinstance(target, str):
        val = target.strip()
        if "/" in val:
            prov, rest = val.split("/", 1)
            if prov.strip() and rest.strip():
                return rest.strip(), prov.strip(), ""
        return val, default_provider if val else "", "" if val else "INVALID alias (empty)"
    return "", "", f"INVALID alias ({type(target).__name__})"


def build_rows(cfg):
    rows = []
    m = cfg.get("model", {}) or {}
    agent = cfg.get("agent", {}) or {}
    default_provider = str(m.get("provider") or "")
    rows.append(dict(slot="main", model=str(m.get("default") or ""), provider=default_provider,
                     effort=str(agent.get("reasoning_effort") or "default"), pin=""))

    aliases = m.get("aliases") or {}
    if isinstance(aliases, dict):
        for alias, target in aliases.items():
            model, provider, note = alias_fields(target, default_provider)
            row = dict(slot=f"alias:{alias}", model=model or "(unset)", provider=provider,
                       effort="", pin="")
            if note:
                row["note"] = note
            rows.append(row)

    d = cfg.get("delegation", {}) or {}
    rows.append(dict(slot="delegation", model=d.get("model") or "(inherits main)",
                     provider=d.get("provider") or "", effort=reasoning(d),
                     pin=pin((d.get("request_overrides") or {}).get("extra_body")),
                     note=f"children={d.get('max_concurrent_children')} depth={d.get('max_spawn_depth')}"))

    aux = cfg.get("auxiliary", {}) or {}
    for role in sorted(k for k in aux if k not in NON_ROLE_AUX):
        sec = aux[role] if isinstance(aux[role], dict) else {}
        model = sec.get("model") or ""
        prov = sec.get("provider") or "auto"
        note = "" if sec.get("enabled", True) else "DISABLED"
        if not model:
            model = "(unset: provider auto-resolves)"
        rows.append(dict(slot=f"aux:{role}", model=model, provider=prov,
                         effort=reasoning(sec), pin=pin(sec.get("extra_body")), note=note))
    if aux.get("openrouter_model"):
        rows.append(dict(slot="aux:openrouter_model", model=aux["openrouter_model"],
                         provider="openrouter", effort="", pin="", note="default for aux on openrouter"))

    fb = cfg.get("fallback_model")
    rows.append(dict(slot="fallback_model", model=(fb or {}).get("model") or "NONE",
                     provider=(fb or {}).get("provider", ""), effort="", pin=""))

    moa = cfg.get("moa") or {}
    if moa.get("aggregator") or moa.get("reference_models"):
        rows.append(dict(slot="moa:aggregator", model=str(moa.get("aggregator") or ""), provider="",
                         effort="", pin=""))
        for i, r in enumerate(moa.get("reference_models") or []):
            rows.append(dict(slot=f"moa:ref{i}", model=str(r), provider="", effort="", pin=""))

    tts = cfg.get("tts") or {}
    tp = tts.get("provider", "")
    tm = (tts.get(tp) or {}).get("model") or (tts.get(tp) or {}).get("voice") or ""
    rows.append(dict(slot="tts", model=tm or "-", provider=tp, effort="", pin=""))
    stt = cfg.get("stt") or {}
    sp = stt.get("provider") or ("local" if stt.get("local") else "")
    rows.append(dict(slot="stt", model=(stt.get(sp) or {}).get("model", "-") if sp else "-",
                     provider=sp or "default", effort="", pin="",
                     note="" if stt.get("enabled", True) else "DISABLED"))
    return rows


def fetch_catalog(timeout=20):
    with urllib.request.urlopen(CATALOG_URL, timeout=timeout) as r:
        return {x["id"]: x for x in json.load(r)["data"]}


def annotate_live(rows, catalog):
    """Add a ``live`` cell to rows the OpenRouter catalog can answer for."""
    for row in rows:
        model = row.get("model") or ""
        if not isinstance(model, str):  # defensive: config values need not be strings
            model = str(model)
        provider = str(row.get("provider") or "").strip().lower()
        if provider and provider not in ("openrouter", "auto"):
            row["live"] = "n/a (not OpenRouter)"
            continue
        if model.count("/") != 1 or model.startswith("("):
            continue
        x = catalog.get(model)
        if x:
            p = x.get("pricing", {})
            row["live"] = (f"in ${float(p.get('prompt', 0))*1e6:.2f}/M "
                           f"out ${float(p.get('completion', 0))*1e6:.2f}/M "
                           f"ctx {x.get('context_length')}")
        else:
            row["live"] = "NOT LISTED on OpenRouter"


def format_table(rows, live):
    cols = ["slot", "model", "provider", "effort", "pin", "note"] + (["live"] if live else [])
    w = {c: max([len(c)] + [len(str(r.get(c, ""))) for r in rows]) for c in cols}
    lines = ["  ".join(c.upper().ljust(w[c]) for c in cols)]
    for r in rows:
        lines.append("  ".join(str(r.get(c, "")).ljust(w[c]) for c in cols).rstrip())
    return "\n".join(lines)


def print_summary(rows):
    models = [str(r.get("model") or "") for r in rows
              if "/" in str(r.get("model") or "") and not r["slot"].startswith("alias:")]
    fams = sorted({x.split("/")[0] for x in models})
    unpinned = [r["slot"] for r in rows
                if r["slot"].startswith("aux:") and "anthropic/" in str(r.get("model") or "") and not r["pin"]]
    print(f"\nvendors: {len(fams)} ({', '.join(fams)})")
    for mdl, n in Counter(models).most_common():
        print(f"  {n:2d} x {mdl}")
    if unpinned:
        print(f"WARN unpinned Anthropic aux slots (may route to other hosts): {', '.join(unpinned)}")
    print("NOTE: config view only. An in-session /model switch is not reflected here.")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    live = "--live" in argv
    as_json = "--json" in argv

    cfg = load_config_readonly() or {}
    rows = build_rows(cfg)

    if live:
        try:
            catalog = fetch_catalog()
            annotate_live(rows, catalog)
        except Exception as e:  # visible failure, no silent fallback
            print(f"WARNING: live catalog fetch failed: {e}", file=sys.stderr)

    if as_json:
        print(json.dumps(rows, indent=1))
        return 0

    print(format_table(rows, live))
    print_summary(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""One place for API keys, LangSmith tracing and the Claude / OpenAI calls used by the experiments.

Shared by every paper in this folder. Keys come from properties.json next to this file, or from
PROPERTIES_JSON if set. Environment variables that are already set win over the file.

    from llm_client import complete
    text, meta = complete("anthropic", "claude-sonnet-5-5", system="...", user="...")
"""
import json
import os
import pathlib
import threading

ROOT = pathlib.Path(__file__).resolve().parent
PROPS_PATH = pathlib.Path(os.environ.get("PROPERTIES_JSON", ROOT / "properties.json"))


def load_properties(path=PROPS_PATH):
    p = json.loads(pathlib.Path(path).read_text()) if pathlib.Path(path).exists() else {}
    ls, an, oa = p.get("langsmith", {}), p.get("anthropic", {}), p.get("openai", {})
    env = {
        "LANGSMITH_API_KEY": ls.get("api_key"),
        "LANGSMITH_ENDPOINT": ls.get("endpoint"),
        "LANGSMITH_TRACING": str(ls.get("tracing", True)).lower() if ls.get("api_key") else None,
        "LANGSMITH_PROJECT": ls.get("project"),
        "ANTHROPIC_API_KEY": an.get("api_key"),
        "OPENAI_API_KEY": oa.get("api_key"),
    }
    for k, v in env.items():
        if v and not os.environ.get(k):
            os.environ[k] = v
    return p


PROPS = load_properties()

try:
    from langsmith import traceable
    from langsmith.wrappers import wrap_anthropic, wrap_openai
except ImportError:  # tracing is optional
    def traceable(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]
    wrap_anthropic = wrap_openai = lambda c: c

_clients = {}


def gateway():
    """The TrueFoundry gateway config when switched on (properties.json truefoundry.enabled, or TFY_GATEWAY=1/0)."""
    g = PROPS.get("truefoundry", {})
    on = os.environ.get("TFY_GATEWAY", "1" if g.get("enabled") else "0") == "1"
    return g if on and g.get("api_key") and g.get("base_url") else None


def gw_model(provider, model):
    """Model id as the gateway names it: '<provider account>/<model>'. Unchanged when the gateway is off."""
    g = gateway()
    if not g:
        return model
    prefix = g.get("model_prefix", {}).get(provider, f"{provider}/")
    return model if model.startswith(prefix) else prefix + model


def _client(provider):
    """SDK client for the provider, pointed at the TrueFoundry gateway when it is on. Through the gateway the
    provider key stays in TrueFoundry and requests authenticate with the TrueFoundry token."""
    g = gateway()
    key = (provider, bool(g))
    if key not in _clients:
        if provider == "anthropic":
            import anthropic
            kw = dict(base_url=g["base_url"], api_key=g["api_key"]) if g else {}
            _clients[key] = wrap_anthropic(anthropic.Anthropic(max_retries=5, **kw))
        elif provider == "openai":
            from openai import OpenAI
            kw = dict(base_url=g["base_url"], api_key=g["api_key"]) if g else {}
            _clients[key] = wrap_openai(OpenAI(max_retries=5, **kw))
        else:
            raise ValueError(f"unknown provider {provider!r}")
    return _clients[key]


def default_model(provider):
    return PROPS.get(provider, {}).get("model")


def cost_usd(meta):
    """Dollar cost of one call from its usage meta and pricing_usd_per_mtok in properties.json; None if unpriced.
    Anthropic reports uncached input, cache reads and cache writes separately; OpenAI's input includes cached tokens."""
    table = PROPS.get("pricing_usd_per_mtok", {})
    model = (meta.get("model") or "").split("/")[-1]
    price = table.get(model) or next((v for k, v in table.items() if not k.startswith("_") and model.startswith(k)), None)
    if not price or price.get("input") is None or price.get("output") is None:
        return None
    inp, out = meta.get("input_tokens") or 0, meta.get("output_tokens") or 0
    cr, cw = meta.get("cache_read_tokens") or 0, meta.get("cache_write_tokens") or 0
    if meta.get("provider") == "openai":
        inp -= cr
    c = inp * price["input"] + out * price["output"] + cr * (price.get("cache_read") or price["input"]) \
        + cw * (price.get("cache_write") or price["input"])
    return round(c / 1e6, 4)


# ------------------------------------------------------------------ refusal circuit breaker
# Many refused requests in a row can get a model suspended for the whole organization (it happened on 2026-11-09:
# 240 refusals on one batch led to a temporary suspension of claude-opus-5-5). After REFUSAL_LIMIT consecutive
# refusals from one model, every further call to that model in this process raises instead of being sent.
REFUSAL_LIMIT = int(os.environ.get("REFUSAL_LIMIT", "3"))
_refusals = {}
_ref_lock = threading.Lock()


class RefusalBreaker(RuntimeError):
    pass


def note_stop(model, stop_reason):
    """Record a call's stop reason; raise RefusalBreaker once a model has refused REFUSAL_LIMIT times in a row."""
    with _ref_lock:
        _refusals[model] = _refusals.get(model, 0) + 1 if stop_reason == "refusal" else 0
        if _refusals[model] >= REFUSAL_LIMIT:
            raise RefusalBreaker(f"{model}: {_refusals[model]} refusals in a row; stopping calls to protect the account")


def check_breaker(model):
    if _refusals.get(model, 0) >= REFUSAL_LIMIT:
        raise RefusalBreaker(f"{model}: circuit open after {REFUSAL_LIMIT} refusals in a row")


@traceable(run_type="llm", name="complete")
def complete(provider, model, system, user, effort="high", max_tokens=64000, schema=None, cache_system=False,
             langsmith_extra=None):
    """Return (text, meta). meta records model, stop reason, token usage and request id for the run log.

    schema: a JSON schema (object, additionalProperties false, every property required) for structured output;
            the text is then guaranteed-valid JSON. cache_system: mark the system prompt for prompt caching
            (Anthropic; OpenAI caches long shared prefixes automatically).
    No refusal fallback is enabled on purpose: a fallback would silently swap the model being evaluated.
    A refusal comes back as stop_reason "refusal" with empty text, and the caller treats it as unanswered.
    """
    check_breaker(model)
    model = gw_model(provider, model)
    if provider == "anthropic":
        oc = {}
        if effort:
            oc["effort"] = effort
        if schema:
            oc["format"] = {"type": "json_schema", "schema": schema}
        sys_arg = {}
        if system:
            sys_arg["system"] = ([{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
                                 if cache_system else system)
        with _client(provider).messages.stream(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": user}],
            **sys_arg,
            **({"output_config": oc} if oc else {}),
        ) as stream:
            msg = stream.get_final_message()
        text = "".join(b.text for b in msg.content if b.type == "text")
        u = msg.usage
        meta = dict(provider=provider, model=msg.model, stop_reason=msg.stop_reason, request_id=getattr(msg, "_request_id", None),
                    input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                    cache_read_tokens=getattr(u, "cache_read_input_tokens", None),
                    cache_write_tokens=getattr(u, "cache_creation_input_tokens", None))
        if msg.stop_reason == "refusal" and msg.stop_details:
            meta["refusal_category"] = msg.stop_details.category
        note_stop(model.split("/")[-1], msg.stop_reason)
        return text, meta

    if provider == "openai":
        kw = dict(model=model, input=user, max_output_tokens=max_tokens)
        if system:
            kw["instructions"] = system
        if effort:
            kw["reasoning"] = {"effort": effort}
        if schema:
            kw["text"] = {"format": {"type": "json_schema", "name": "result", "schema": schema, "strict": True}}
        r = _client(provider).responses.create(**kw)
        u = r.usage
        meta = dict(provider=provider, model=r.model, stop_reason=r.status, request_id=getattr(r, "_request_id", None),
                    input_tokens=getattr(u, "input_tokens", None), output_tokens=getattr(u, "output_tokens", None),
                    cache_read_tokens=getattr(getattr(u, "input_tokens_details", None), "cached_tokens", None))
        return r.output_text, meta

    raise ValueError(f"unknown provider {provider!r}")

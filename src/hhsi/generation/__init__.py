from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from time import perf_counter


@dataclass(frozen=True)
class Evidence:
    passage_id: str
    text: str
    source: str | None = None


@dataclass(frozen=True)
class GenerationConfig:
    model_id: str
    model_fingerprint: str
    backend_id: str
    tokenizer_fingerprint: str
    template_fingerprint: str
    instruction: str
    input_limit: int
    output_limit: int
    decoding_json: str


@dataclass(frozen=True)
class Context:
    input_ids: tuple[int, ...]
    selected_ids: tuple[str, ...]
    included_ids: tuple[str, ...]
    excluded_ids: tuple[str, ...]
    available_evidence_tokens: int
    included_evidence_tokens: int
    prompt_overhead_tokens: int
    base_prompt_tokens: int


def build_context(question, evidence, config, backend):
    """Render the longest complete rank prefix fitting the backend's actual template."""
    evidence = tuple(evidence)
    if not question.strip() or config.input_limit < 1 or config.output_limit < 1:
        raise ValueError("Expected a question and positive input/output limits")
    ids = tuple(p.passage_id for p in evidence)
    if len(set(ids)) != len(ids) or any(not p.passage_id or not p.text.strip() for p in evidence):
        raise ValueError("Expected unique passage identifiers and nonempty texts")
    lengths = [len(backend.encode_text(p.text)) for p in evidence]

    def render(count, include_text=True):
        blocks = [{"passage_id": p.passage_id, "source": p.source, "text": p.text if include_text else ""}
                  for p in evidence[:count]]
        content = json.dumps({"question": question, "evidence": blocks}, ensure_ascii=False)
        return tuple(backend.encode_messages([
            {"role": "system", "content": config.instruction},
            {"role": "user", "content": content},
        ]))

    base = render(0)
    if len(base) > config.input_limit:
        raise ValueError("Question and prompt exceed the model input limit")
    for count in range(len(evidence), -1, -1):
        tokens = render(count) if count else base
        if len(tokens) <= config.input_limit:
            overhead = len(render(count, include_text=False)) if count else len(base)
            return Context(tokens, ids, ids[:count], ids[count:], sum(lengths), sum(lengths[:count]),
                           overhead, len(base))


def cache_key(config, context):
    request = {"schema": 1, "config": asdict(config), "input_ids": context.input_ids}
    return sha256(json.dumps(request, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def answer(question, evidence, config, backend, *, cache=None):
    """Generate with an injected backend that consumes already formatted model tokens."""
    started = perf_counter()
    context = build_context(question, evidence, config, backend)
    context_ms = (perf_counter() - started) * 1000
    key = cache_key(config, context)
    hit = cache is not None and key in cache
    generation_ms = None
    if hit:
        text, output_tokens = cache[key]
    else:
        started = perf_counter()
        text, output_tokens = backend.generate(context.input_ids, max_new_tokens=config.output_limit,
                                               decoding=json.loads(config.decoding_json))
        generation_ms = (perf_counter() - started) * 1000
        if not isinstance(text, str) or type(output_tokens) is not int or not 0 <= output_tokens <= config.output_limit:
            raise ValueError("Invalid generation output")
        if cache is not None:
            cache[key] = (text, output_tokens)
    prompt = json.dumps([1, config.template_fingerprint, config.instruction], ensure_ascii=False)
    return dict(answer=text, model_id=config.model_id, backend_id=config.backend_id,
                prompt_id=sha256(prompt.encode()).hexdigest(),
                context=context, input_tokens=len(context.input_ids), output_tokens=output_tokens,
                context_ms=context_ms, generation_ms=generation_ms, cache_hit=hit, cache_key=key)


def answer_question(question, pool, passages, budget, reranker, configuration, backend, *,
                    generation_cache=None, **selection):
    """Use the frozen ranking interface before building the answer-generation input."""
    ranking = reranker.select(question, pool, passages, budget, **selection)
    evidence = [Evidence(p.passage_id, passages[p.text_ref]["text"]) for p in ranking.selected]
    return ranking, answer(question, evidence, configuration, backend, cache=generation_cache)

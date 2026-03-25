# eval-runner

`eval-runner` is a thin public extraction of the response-evaluation ideas from `local_swarm`.

This repo keeps the part that is easiest to publish safely:

- load candidate responses from JSON
- score them with lightweight heuristics
- pick a winner with configurable strategies
- batch-evaluate multiple cases

This repo intentionally does not include:

- model downloads or local model hosting
- hardware detection
- network federation
- MCP/tool execution
- private machine config

## Supported Strategies

- `quality`: score structure, length, code blocks, and throughput hints
- `fastest`: pick the lowest latency
- `majority`: pick the most repeated normalized answer
- `similarity`: cluster similar answers with token overlap, then pick the best-quality answer in the largest cluster

## Quick Start

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .

eval-runner score examples/candidates.json --strategy quality
eval-runner batch examples --strategy similarity
```

Example JSON schema:

```json
{
  "prompt": "Pick the best answer",
  "responses": [
    {
      "name": "candidate-a",
      "text": "response text",
      "latency_ms": 140,
      "tokens_per_second": 32
    }
  ]
}
```

## Status

This is a demo-only public cut of the evaluation layer, not the full private swarm runtime.

## License

MIT

# Tiny Referee 🏟️

**Two options. One tiny 350M model. Minico blows the whistle.**

Tiny Referee settles your smallest everyday disputes — pizza vs sushi, one more
episode vs bed — with **Minico M1.1 running entirely in your browser**.
No server, no API key, no account: the model downloads once from Hugging Face,
your browser caches it, and every ruling happens on your own device.
Your argument never leaves the page.

Built after 28 Dec 2026 for the [Minico Hackathon](https://hackathon.mincoffical.codes/).

## How it uses Minico

- Model: [`Mincofficial/Minico-M1.1-ONNX`](https://huggingface.co/Mincofficial/Minico-M1.1-ONNX)
  (350M, thinking on/off switch), loaded with Transformers.js
  (`AutoTokenizer` + `AutoModelForCausalLM`, pinned `@huggingface/transformers@4.3.2`).
- Runs on WebGPU when available, with an automatic CPU/WASM fallback.
- Pick q4 (~294 MB, fast) or q8 (~510 MB, sharper); toggle Minico's
  `enable_thinking` switch; sampling follows the model card
  (temperature 0.1, top_k 50, repetition_penalty 1.05).
- The referee is prompted to return `WINNER / SCORE / WHY`; the page parses
  that into a winner banner, a 100-point score bar, and the reasoning —
  plus the raw ruling, so you can see exactly what the model said.

## Run it

Any static host works (the page is two files):

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

Best in Chrome/Edge or Safari 26+ (WebGPU). First load downloads the model;
after that it is cached.

## Honest limits

Minico M1.1 is 350M parameters and can be confidently wrong. Tiny Referee is
for fun and small decisions only — not medical, legal, or money advice.
With thinking on, a reply can occasionally end inside its thought; the page
tells you to retry with thinking off.

## License

Minico M1.1 is a modified version of LiquidAI/LFM2.5-350M, released under the
LFM Open License v1.0. Built on LFM2.5-350M by Liquid AI.

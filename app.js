// Tiny Referee — Minico M1.1 (ONNX) running entirely in the visitor's browser.
// Model card: https://huggingface.co/Mincofficial/Minico-M1.1-ONNX
// Library pinned so a CDN update can never break the entry.
import { AutoTokenizer, AutoModelForCausalLM, TextStreamer }
  from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODEL_ID = "Mincofficial/Minico-M1.1-ONNX";
const $ = (id) => document.getElementById(id);
const els = { a: $("optA"), b: $("optB"), ctx: $("context"), stakes: $("stakes"),
  dtype: $("dtype"), thinking: $("thinking"), go: $("go"), status: $("status"),
  bar: $("bar"), verdict: $("verdict"), winner: $("winner"), why: $("why"),
  raw: $("raw"), barA: $("barA"), barB: $("barB"), chips: $("chips") };

const EXAMPLES = [
  ["Pizza for dinner", "Sushi for dinner", "It is raining and we are both tired."],
  ["Wake up at 5am", "Sleep until 7am", "Big presentation tomorrow, already studied."],
  ["Text them back now", "Wait until tomorrow", "They replied with just 'k' last time."],
  ["One more episode", "Go to bed", "It is 11:40pm and the episode ends on a cliffhanger."],
  ["Cats", "Dogs", "Small apartment, travel twice a year."],
];
for (const [a, b, c] of EXAMPLES) {
  const btn = document.createElement("button");
  btn.className = "chip"; btn.type = "button"; btn.textContent = `${a} vs ${b}`;
  btn.onclick = () => { els.a.value = a; els.b.value = b; els.ctx.value = c; };
  els.chips.appendChild(btn);
}

let tokenizer = null, model = null, loadedDtype = null, busy = false;
const say = (t) => { els.status.textContent = t; };

async function loadModel(dtype) {
  if (model && loadedDtype === dtype) return;
  say("Downloading Minico M1.1 (one-time, then cached)…");
  els.bar.hidden = false; els.bar.value = 0;
  const progress = (p) => {
    if (p && typeof p.progress === "number") els.bar.value = Math.round(p.progress);
    if (p && p.file) say(`Downloading ${p.file.split("/").pop()}… ${Math.round(p.progress || 0)}%`);
  };
  tokenizer ??= await AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: progress });
  let device = "wasm";
  try { if (navigator.gpu && await navigator.gpu.requestAdapter()) device = "webgpu"; } catch { /* fall back */ }
  try {
    model = await AutoModelForCausalLM.from_pretrained(MODEL_ID,
      { dtype, device, progress_callback: progress });
  } catch (e) {
    if (device !== "webgpu") throw e;
    say("WebGPU hiccup — retrying on CPU (WASM), slower but works…");
    device = "wasm";
    model = await AutoModelForCausalLM.from_pretrained(MODEL_ID,
      { dtype, device, progress_callback: progress });
  }
  loadedDtype = dtype;
  els.bar.hidden = true;
  say(`Minico M1.1 ready (${dtype}, ${device.toUpperCase()}). The referee is listening…`);
}

function buildPrompt(a, b, ctx, stakes) {
  const tone = { silly: "Be playful and funny.", everyday: "Be warm and practical.",
    serious: "Be careful and fair, like a real mediator." }[stakes];
  return [
    { role: "system", content:
      "You are Tiny Referee, a fair and decisive referee for small everyday disputes. " +
      tone + " You must pick exactly one winner. Reply in exactly this format:\n" +
      "WINNER: <copy the winning option exactly>\nSCORE: <A points>-<B points> (two numbers adding to 100)\n" +
      "WHY: <2 or 3 short sentences explaining the ruling>" },
    { role: "user", content:
      `Option A: ${a}\nOption B: ${b}` + (ctx ? `\nSituation: ${ctx}` : "") +
      "\nReferee, make the call." },
  ];
}

function parseRuling(text, a, b) {
  const clean = text.replace(/<think>[\s\S]*?<\/think>/g, "").trim();
  const win = clean.match(/WINNER:\s*(.+)/i)?.[1]?.trim() || "";
  const score = clean.match(/SCORE:\s*(\d{1,3})\s*[-–:]\s*(\d{1,3})/i);
  const why = clean.match(/WHY:\s*([\s\S]+)/i)?.[1]?.trim() || clean;
  let sa = score ? +score[1] : 50, sb = score ? +score[2] : 50;
  if (sa + sb !== 100 || sa < 0 || sb < 0) { const t = sa + sb || 100; sa = Math.round(sa / t * 100); sb = 100 - sa; }
  const winnerIsB = win.toLowerCase().includes(b.toLowerCase()) && !win.toLowerCase().includes(a.toLowerCase())
    ? true : sb > sa && !win.toLowerCase().includes(a.toLowerCase());
  return { winner: winnerIsB ? b : a, sa, sb, why };
}

els.go.onclick = async () => {
  if (busy) return;
  const a = els.a.value.trim(), b = els.b.value.trim();
  if (!a || !b) { say("Give the referee two options first."); return; }
  if (a.toLowerCase() === b.toLowerCase()) { say("Those are the same option — even Minico calls that a draw."); return; }
  busy = true; els.go.disabled = true; els.go.textContent = "🤔 Minico is deliberating…";
  els.verdict.style.display = "none";
  try {
    await loadModel(els.dtype.value);
    const messages = buildPrompt(a, b, els.ctx.value.trim(), els.stakes.value);
    const inputs = tokenizer.apply_chat_template(messages, {
      add_generation_prompt: true, return_dict: true,
      enable_thinking: els.thinking.value === "on",
    });
    let text = "";
    const streamer = new TextStreamer(tokenizer, { skip_prompt: true,
      callback_function: (chunk) => { text += chunk; els.raw.textContent = text; } });
    const t0 = performance.now();
    await model.generate({ ...inputs, max_new_tokens: 320, do_sample: true,
      temperature: 0.1, top_k: 50, repetition_penalty: 1.05, streamer });
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    if (!text.trim()) throw new Error("Minico thought so hard it forgot to answer — try thinking Off.");
    const r = parseRuling(text, a, b);
    els.winner.textContent = `🏆 ${r.winner}`;
    els.barA.style.width = r.sa + "%"; els.barB.style.width = r.sb + "%";
    els.barA.textContent = `A · ${r.sa}`; els.barB.textContent = `${r.sb} · B`;
    els.why.textContent = r.why;
    els.raw.textContent = text.trim();
    els.verdict.style.display = "block";
    say(`Ruling delivered in ${secs}s by Minico M1.1 on your device. Rematch? Change an option and whistle again.`);
    els.go.textContent = "📣 Blow the whistle again";
  } catch (err) {
    console.error(err);
    say(`The referee tripped: ${err?.message || err}. Try the q4 size, a WebGPU browser (Chrome/Edge, Safari 26+), or reload.`);
    els.go.textContent = "📣 Load Minico & blow the whistle";
  } finally { busy = false; els.go.disabled = false; els.bar.hidden = true; }
};

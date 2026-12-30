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
  raw: $("raw"), barA: $("barA"), barB: $("barB"), chips: $("chips"),
  swap: $("swap"), nameA: $("nameA"), nameB: $("nameB") };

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
  btn.onclick = () => {
    els.a.value = a; els.b.value = b; els.ctx.value = c;
    for (const el of els.chips.querySelectorAll(".chip")) el.classList.remove("active");
    btn.classList.add("active");
  };
  els.chips.appendChild(btn);
}
els.swap.onclick = () => { [els.a.value, els.b.value] = [els.b.value, els.a.value]; };
for (const el of [els.a, els.b, els.ctx])
  el.addEventListener("input", () => {
    for (const chip of els.chips.querySelectorAll(".chip")) chip.classList.remove("active");
  });

// Lightweight confetti for the winning call (skipped for reduced-motion users).
function confetti() {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const cv = $("confetti"), ctx2 = cv.getContext("2d");
  cv.width = innerWidth; cv.height = innerHeight;
  const colors = ["#38bdf8", "#fb7185", "#fbbf24", "#2dd4bf", "#a78bfa"];
  const parts = Array.from({ length: 130 }, () => ({
    x: Math.random() * cv.width, y: -20 - Math.random() * cv.height * .35,
    w: 6 + Math.random() * 6, h: 8 + Math.random() * 8,
    vy: 2.2 + Math.random() * 3.2, vx: -1.4 + Math.random() * 2.8,
    rot: Math.random() * Math.PI, vr: -.12 + Math.random() * .24,
    c: colors[(Math.random() * colors.length) | 0],
  }));
  const t0 = performance.now();
  (function frame(t) {
    ctx2.clearRect(0, 0, cv.width, cv.height);
    for (const p of parts) {
      p.x += p.vx; p.y += p.vy; p.rot += p.vr;
      ctx2.save(); ctx2.translate(p.x, p.y); ctx2.rotate(p.rot);
      ctx2.fillStyle = p.c; ctx2.fillRect(-p.w / 2, -p.h / 2, p.w, p.h); ctx2.restore();
    }
    if (t - t0 < 2600) requestAnimationFrame(frame);
    else ctx2.clearRect(0, 0, cv.width, cv.height);
  })(t0);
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
  // The q4/q8 ONNX builds use GatherBlockQuantized for the embedding, which
  // the WASM backend in Transformers.js 4.3.2 cannot run (verified 30 Dec
  // 2026: "Could not find an implementation for GatherBlockQuantized").
  // WebGPU is required; fail fast with a clear message instead of
  // downloading hundreds of MB and then tripping.
  let adapter = null;
  try { adapter = navigator.gpu ? await navigator.gpu.requestAdapter() : null; } catch { /* no WebGPU */ }
  if (!adapter) throw new Error(
    "WebGPU is not available in this browser, and Minico's quantized build needs it. " +
    "Please open this page in Chrome or Edge (or Safari 26+) with hardware acceleration on.");
  tokenizer ??= await AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: progress });
  const device = "webgpu";
  try {
    model = await AutoModelForCausalLM.from_pretrained(MODEL_ID,
      { dtype, device, progress_callback: progress });
  } catch (e) {
    // One retry with the other quantized size on WebGPU (q8 is the model
    // card's recommended build); never retry on WASM, it cannot run either.
    const other = dtype === "q8" ? "q4" : "q8";
    say(`That size hiccupped on WebGPU — retrying with ${other}…`);
    model = await AutoModelForCausalLM.from_pretrained(MODEL_ID,
      { dtype: other, device, progress_callback: progress });
    dtype = other;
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

// The ONNX repo ships its template as a separate chat_template.jinja file and
// tokenizer_config.json has no chat_template, so Transformers.js cannot run
// apply_chat_template(). Build the prompt by hand, byte-for-byte as that
// official template renders system + user + generation prompt:
//   <|startoftext|><|im_start|>system\n<system trimmed><|im_end|>\n
//   <|im_start|>user\n<user><|im_end|>\n<|im_start|>assistant\n
// plus a pre-filled empty think block when thinking is off.
function formatChatPrompt(messages, thinkingOn) {
  let out = "<|startoftext|>";
  for (const m of messages) {
    const content = m.role === "system" ? m.content.trim() : m.content;
    out += `<|im_start|>${m.role}\n${content}<|im_end|>\n`;
  }
  out += "<|im_start|>assistant\n";
  if (!thinkingOn) out += "<think>\n\n</think>\n\n";
  return out;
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
  els.verdict.classList.remove("show"); els.verdict.style.display = "none";
  try {
    await loadModel(els.dtype.value);
    const messages = buildPrompt(a, b, els.ctx.value.trim(), els.stakes.value);
    const prompt = formatChatPrompt(messages, els.thinking.value === "on");
    const inputs = tokenizer(prompt, { add_special_tokens: false });
    let text = "";
    const streamer = new TextStreamer(tokenizer, { skip_prompt: true,
      callback_function: (chunk) => { text += chunk; els.raw.textContent = text; } });
    const t0 = performance.now();
    await model.generate({ ...inputs, max_new_tokens: 320, do_sample: true,
      temperature: 0.1, top_k: 50, repetition_penalty: 1.05, streamer });
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    if (!text.trim()) throw new Error("Minico thought so hard it forgot to answer — try thinking Off.");
    const r = parseRuling(text, a, b);
    els.winner.textContent = r.winner;
    els.nameA.textContent = `🔵 ${a}`; els.nameB.textContent = `${b} 🔴`;
    els.barA.style.width = "50%"; els.barB.style.width = "50%";
    els.barA.textContent = "A · 50"; els.barB.textContent = "50 · B";
    els.why.textContent = r.why;
    els.raw.textContent = text.trim();
    els.verdict.style.display = "block"; els.verdict.classList.add("show");
    requestAnimationFrame(() => requestAnimationFrame(() => {
      els.barA.style.width = r.sa + "%"; els.barB.style.width = r.sb + "%";
      els.barA.textContent = `A · ${r.sa}`; els.barB.textContent = `${r.sb} · B`;
    }));
    confetti();
    els.verdict.scrollIntoView({ behavior: "smooth", block: "nearest" });
    say(`Ruling delivered in ${secs}s by Minico M1.1 on your device. Rematch? Change an option and whistle again.`);
    els.go.textContent = "📣 Blow the whistle again";
  } catch (err) {
    console.error(err);
    say(`The referee tripped: ${err?.message || err}`);
    els.go.textContent = "📣 Load Minico & blow the whistle";
  } finally { busy = false; els.go.disabled = false; els.bar.hidden = true; }
};

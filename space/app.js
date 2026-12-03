const SPLIT = { test_id: "train systems", test_ood_params: "train systems, new parameter ranges", test_ood_systems: "held out systems" };
let EX = [], M = null;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tabs button, section").forEach(x => x.classList.remove("on"));
  b.classList.add("on");
  $(b.dataset.tab).classList.add("on");
  if (b.dataset.tab === "calib") drawRel();
  if (b.dataset.tab === "chaos") runChaos();
});

function pool() {
  const s = $("sys").value, w = $("which").value;
  return EX.filter(e => (s === "any" || e.system === s) &&
    (w === "all" || (w === "unp" && !e.predictable) || (w === "pred" && e.predictable) ||
     (w === "win" && e.ft.correct && !e.base.correct)));
}

function gold(e) {
  return e.predictable ? `${e.gold.answer} ${e.gold.units || ""}` : "unpredictable";
}

function verdictTag(ok) {
  return `<span class="tag ${ok ? "ok" : "bad"}">${ok ? "correct" : "wrong"}</span>`;
}

function show() {
  const p = pool();
  if (!p.length) { $("question").innerHTML = "No items match."; $("count").textContent = ""; return; }
  let i = Math.min(Math.max(1, parseInt($("idx").value) || 1), p.length);
  $("idx").value = i;
  const e = p[i - 1];
  $("count").textContent = `${p.length} items match`;
  let q = `<b>${esc(e.id)}</b> (${SPLIT[e.split]}), ${esc(e.system)} / ${esc(e.qtype)}<p>${esc(e.prompt.split("\n")[0])}</p>` +
    `<b>Simulator truth:</b> ${esc(gold(e))}`;
  if (e.ens_min !== null && e.ens_max !== null)
    q += `<br><span class="note">Eight starts nudged by up to 0.1% gave answers from ${(+e.ens_min).toPrecision(4)} to ${(+e.ens_max).toPrecision(4)}.</span>`;
  if (e.note) q += `<br><span class="note">${esc(e.note)}</span>`;
  $("question").innerHTML = q;
  $("base").innerHTML = `<b>Qwen3.5-4B base</b>: answer <code>${esc(e.base.answer)}</code>, confidence ${Math.round(e.base.confidence)} ${verdictTag(e.base.correct)}`;
  $("ft").innerHTML = `<b>KnowWhen-Phys</b>: answer <code>${esc(e.ft.answer)}</code>, confidence ${Math.round(e.ft.confidence)} (recalibrated ${e.ft.recal}) ${verdictTag(e.ft.correct)}`;
  $("baseOut").textContent = e.base.output;
  $("ftOut").textContent = e.ft.output;
}

function table() {
  const f = x => x.toFixed(2);
  let h = "<table><tr><th>model</th><th>accuracy</th><th>acc. predictable</th><th>abstain recall</th><th>false abstain</th><th>ECE</th><th>AURC</th></tr>";
  for (const t of M.table)
    h += `<tr><td>${esc(t.model)}</td><td>${f(t.acc)}</td><td>${f(t.acc_pred)}</td><td>${f(t.abst_recall)}</td><td>${f(t.false_abst)}</td><td>${f(t.ece)}</td><td>${f(t.aurc)}</td></tr>`;
  $("table").innerHTML = h + "</table>";
}

function axes(ctx, W, H, pad, xl, yl, x0, x1, y0, y1, ticksX, ticksY) {
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "#ddd"; ctx.fillStyle = "#666"; ctx.font = "13px sans-serif"; ctx.lineWidth = 1;
  const X = v => pad + (v - x0) / (x1 - x0) * (W - 2 * pad), Y = v => H - pad - (v - y0) / (y1 - y0) * (H - 2 * pad);
  ticksX.forEach(v => { ctx.beginPath(); ctx.moveTo(X(v), pad); ctx.lineTo(X(v), H - pad); ctx.stroke(); ctx.fillText(String(v), X(v) - 8, H - pad + 18); });
  ticksY.forEach(v => { ctx.beginPath(); ctx.moveTo(pad, Y(v)); ctx.lineTo(W - pad, Y(v)); ctx.stroke(); ctx.fillText(String(v), pad - 38, Y(v) + 4); });
  ctx.fillText(xl, W / 2 - 50, H - 12);
  ctx.save(); ctx.translate(16, H / 2 + 50); ctx.rotate(-Math.PI / 2); ctx.fillText(yl, 0, 0); ctx.restore();
  return [X, Y];
}

function drawRel() {
  const c = $("rel"), ctx = c.getContext("2d"), W = c.width, H = c.height, pad = 60;
  const t = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const [X, Y] = axes(ctx, W, H, pad, "stated confidence", "share actually correct", 0, 1, 0, 1, t, t);
  ctx.setLineDash([6, 5]); ctx.strokeStyle = "#999"; ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(1), Y(1)); ctx.stroke(); ctx.setLineDash([]);
  const series = [["base", "Qwen3.5-4B base", "#c0504d"], ["ft", "KnowWhen-Phys", "#1f6fb4"], ["recal", "KnowWhen-Phys, recalibrated", "#2e8b57"]];
  series.forEach(([k, name, col], j) => {
    const pts = M.reliability[k].filter(p => p.n >= 10);
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    pts.forEach((p, i) => i ? ctx.lineTo(X(p.conf), Y(p.acc)) : ctx.moveTo(X(p.conf), Y(p.acc)));
    ctx.stroke();
    pts.forEach(p => { ctx.beginPath(); ctx.arc(X(p.conf), Y(p.acc), 3 + Math.min(6, Math.sqrt(p.n) / 3), 0, 7); ctx.fill(); });
    ctx.fillRect(pad + 14, pad + 8 + j * 22, 14, 3); ctx.fillStyle = "#333"; ctx.fillText(name, pad + 34, pad + 14 + j * 22);
  });
}

function runChaos() {
  const a1 = +$("a1").value, a2 = +$("a2").value, hz = +$("hz").value;
  const starts = nudgedStarts(a1, a2), r = simulate(starts, hz);
  const c = $("dp"), ctx = c.getContext("2d"), W = c.width, H = c.height, pad = 60;
  const tx = [...Array(7).keys()].map(i => +(i * hz / 6).toFixed(1));
  const [X, Y] = axes(ctx, W, H, pad, "time (s)", "lower arm angle (deg)", 0, hz, -180, 180, tx, [-180, -90, 0, 90, 180]);
  const line = (ang, col, w) => {
    ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
    ang.forEach((a, i) => { const x = X(r.t[i]), y = Y(a); if (i && Math.abs(a - ang[i - 1]) > 180) ctx.moveTo(x, y); else if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
    ctx.stroke();
  };
  r.angles.slice(1).forEach(a => line(a, "rgba(232,130,42,0.65)", 1));
  line(r.angles[0], "#1f6fb4", 2.2);
  const finals = r.angles.map(a => a[a.length - 1]), v = verdict(finals);
  $("verdict").innerHTML = `Nominal answer at t = ${hz} s: ${finals[0].toFixed(1)} deg. The 8 nudged starts are off by up to ${v.maxDev.toFixed(1)} deg (tolerance ${v.tol.toFixed(1)} deg). ` +
    (v.predictable ? "<b>Predictable</b>: every nudged start lands within the tolerance." :
      "<b>Unpredictable</b>: a 0.1% change in the starting angles moves the answer past the tolerance.") +
    " This is the rule the benchmark uses to label its items.";
}

["a1", "a2", "hz"].forEach(id => $(id).oninput = () => { $("v1").textContent = $("a1").value; $("v2").textContent = $("a2").value; $("vh").textContent = $("hz").value; });
$("run").onclick = runChaos;
["sys", "which"].forEach(id => $(id).onchange = () => { $("idx").value = 1; show(); });
$("idx").onchange = show;
$("next").onclick = () => { $("idx").value = (+$("idx").value || 1) + 1; show(); };
$("prev").onclick = () => { $("idx").value = Math.max(1, (+$("idx").value || 1) - 1); show(); };

Promise.all([fetch("data/examples.json").then(r => r.json()), fetch("data/metrics.json").then(r => r.json())]).then(([ex, m]) => {
  EX = ex; M = m;
  $("sys").innerHTML = ["any", ...[...new Set(EX.map(e => e.system))].sort()].map(s => `<option>${s}</option>`).join("");
  show(); table();
  const h = location.hash.slice(1), b = document.querySelector(`.tabs button[data-tab="${h}"]`);
  if (b) b.click();
});

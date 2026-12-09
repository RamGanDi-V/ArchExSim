// 2AFC survey client. Stores only the anonymous participant id in localStorage.
const $ = (id) => document.getElementById(id);
const KEY = "archexsim_survey_pid";
let pid = localStorage.getItem(KEY);
let current = null;
let shownAt = 0;
let busy = false;

function esc(s) { return s.replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }
function md(text) { // tiny markdown: headings, bold, lists, paragraphs
  return text.split(/\n{2,}/).map(block => {
    const b = esc(block.trim()).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    if (/^#{1,3} /.test(b)) { const n = b.match(/^#+/)[0].length; return `<h${n+1}>${b.slice(n+1)}</h${n+1}>`; }
    if (/^[-*] /m.test(b)) return "<ul>" + b.split("\n").map(l => `<li>${l.replace(/^[-*] /, "")}</li>`).join("") + "</ul>";
    return `<p>${b.replace(/\n/g, "<br>")}</p>`;
  }).join("");
}
function show(id) { for (const s of ["consent","trial","done"]) $(s).hidden = s !== id; }
function fail(msg) { $("error").textContent = msg; $("error").hidden = false; }
async function api(path, body) {
  const r = await fetch(path, body ? {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)} : {});
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

async function init() {
  const cfg = await api("/api/config");
  document.title = cfg.title; $("title").textContent = cfg.title;
  $("consent-text").innerHTML = md(cfg.consent_markdown);
  $("completion").textContent = cfg.completion_message;
  const form = $("profile");
  for (const q of cfg.profile_questions) {
    const label = document.createElement("label"); label.textContent = q.label; label.htmlFor = "q_" + q.id;
    let input;
    if (q.options) {
      input = document.createElement("select");
      input.append(new Option("Please choose", ""));
      for (const o of q.options) input.append(new Option(o, o));
    } else { input = document.createElement("input"); }
    input.id = "q_" + q.id; input.dataset.qid = q.id; input.dataset.required = q.required ? "1" : "";
    form.append(label, input);
  }
  const ready = () => $("start").disabled = !$("agree").checked ||
    [...form.querySelectorAll("[data-qid]")].some(el => el.dataset.required && !el.value);
  form.addEventListener("input", ready); $("agree").addEventListener("change", ready);
  $("start").onclick = start;

  if (pid) { try { return await next(); } catch { localStorage.removeItem(KEY); pid = null; } }
  show("consent");
}

async function start() {
  const profile = {};
  for (const el of $("profile").querySelectorAll("[data-qid]")) profile[el.dataset.qid] = el.value;
  try {
    const r = await api("/api/start", {consent: true, profile});
    pid = r.pid; localStorage.setItem(KEY, pid);
    await next();
  } catch (e) { fail(e.message); }
}

async function next() {
  const t = await api(`/api/next/${encodeURIComponent(pid)}`);
  if (t.done) { $("pid").textContent = pid; show("done"); return; }
  current = t;
  $("question").textContent = t.question;
  $("bar").style.width = `${100 * t.position / t.total}%`;
  const imgs = [["img-ref", t.reference], ["img-left", t.left], ["img-right", t.right]];
  await Promise.all(imgs.map(([id, src]) => new Promise(res => { const el = $(id); el.onload = el.onerror = res; el.src = src; })));
  show("trial"); shownAt = performance.now(); busy = false;
}

async function choose(choice) {
  if (busy || !current) return; busy = true;
  try {
    await api("/api/answer", {pid, position: current.position, choice, rt_ms: Math.round(performance.now() - shownAt)});
    await next();
  } catch (e) { busy = false; fail(e.message); }
}

document.querySelectorAll("[data-choice]").forEach(b => b.onclick = () => choose(b.dataset.choice));
document.addEventListener("keydown", e => {
  if ($("trial").hidden) return;
  const m = {"1":"left", "2":"right", "0":"cannot_judge"}[e.key]; if (m) choose(m);
});
$("withdraw").onclick = async () => {
  if (!pid) return;
  await api("/api/withdraw", {pid}); localStorage.removeItem(KEY);
  $("withdraw").hidden = true; $("withdrawn").hidden = false;
};
init().catch(e => fail(e.message));

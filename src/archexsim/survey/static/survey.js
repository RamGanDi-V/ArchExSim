// Survey client (spec §4.1). The browser keeps only the random session id.
{
const $ = (id) => document.getElementById(id);
const SID = "archexsim_survey_session", DONE = "archexsim_survey_done";
const LS = {  // localStorage may be unavailable (privacy mode, sandboxed frames)
  get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch {} },
  del: (k) => { try { localStorage.removeItem(k); } catch {} },
};
let cfg, sid = LS.get(SID);
let screen = null, shownAt = 0, sentPractice = false, busy = false;

const esc = (s) => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function md(text) { // tiny markdown: #/##/### headings, "- " lists, **bold**, paragraphs
  const out = []; let para = [], list = [];
  const inline = (t) => esc(t).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  const flush = () => {
    if (para.length) out.push(`<p>${para.map(inline).join(" ")}</p>`);
    if (list.length) out.push(`<ul>${list.map(l => `<li>${inline(l)}</li>`).join("")}</ul>`);
    para = []; list = [];
  };
  for (const raw of text.split("\n")) {
    const line = raw.trim(), h = line.match(/^(#{1,3}) (.*)$/);
    if (!line) { flush(); continue; }
    if (h) { flush(); out.push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`); continue; }
    if (line.startsWith("- ")) { if (para.length) flush(); list.push(line.slice(2)); continue; }
    if (list.length) flush();
    para.push(line);
  }
  flush();
  return out.join("");
}
function show(id) {
  document.querySelectorAll("main > section").forEach(s => s.hidden = s.id !== id);
  $("trial-bar").hidden = id !== "s-trial";
  window.scrollTo(0, 0);
}
function fail(m) { $("error").textContent = m; $("error").hidden = false; }
async function api(path, body) {
  if (window.LOCAL_API) return window.LOCAL_API(path, body);  // offline demo page (static_demo.py)
  const r = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
function chips(el, name, options) {
  el.innerHTML = [...options, "Prefer not to answer"].map((o, i) =>
    `<label class="chip"><input type="radio" name="${name}" id="${name}-${i}" value="${i < options.length ? esc(o) : ""}"><span>${esc(o)}</span></label>`).join("");
}
const picked = (name) => document.querySelector(`input[name="${name}"]:checked`)?.value || null;

// no "back": keep the participant on this page
try {
  history.pushState(null, "", location.href);
  window.addEventListener("popstate", () => { try { history.pushState(null, "", location.href); } catch {} });
} catch {}

async function init() {
  cfg = await api("/api/config");
  document.title = cfg.title; $("brand").textContent = cfg.title;
  $("consent-text").innerHTML = md(cfg.consent_markdown);
  $("row-question").textContent = cfg.row_question;
  $("n-practice").textContent = cfg.n_practice;
  chips($("role"), "role", cfg.roles); chips($("experience"), "experience", cfg.experience_bands);
  if (!cfg.n_practice) $("start").textContent = "Start";
  if (LS.get(DONE)) return show("s-already");
  if (sid) { try { return await loadScreen(); } catch { LS.del(SID); sid = null; } }
  show("s-consent");
}

$("agree").onchange = () => $("to-background").disabled = !$("agree").checked;
$("to-background").onclick = () => show("s-background");
$("start").onclick = async () => {
  try {
    const r = await api("/api/start", {consent: true, role: picked("role"), experience: picked("experience"),
                                       viewport_width: window.innerWidth});
    sid = r.session_id; LS.set(SID, sid);
    await loadScreen();
  } catch (e) { fail(e.message); }
};
$("to-main").onclick = () => { sentPractice = true; loadScreen(); };

async function loadScreen() {
  const s = await api(`/api/screen/${encodeURIComponent(sid)}`);
  if (s.done) {
    LS.set(DONE, "1"); LS.del(SID);
    $("done-message").textContent = s.completion_message;
    if (s.completion_code) { $("code").textContent = s.completion_code; $("code-wrap").hidden = false; }
    if (s.demo_summary) { $("demo-summary").textContent = s.demo_summary; $("demo-summary").hidden = false; }
    $("bar").style.width = "100%"; $("progress-label").textContent = "Finished";
    return show("s-done");
  }
  if (!s.is_practice && s.idx === s.n_practice && s.n_practice > 0 && !sentPractice) {
    sentPractice = true; $("progress-label").textContent = "Practice done"; return show("s-interlude");
  }
  screen = s;
  $("practice-banner").hidden = !s.is_practice;
  $("progress-label").textContent = s.is_practice ? `Practice ${s.idx + 1} of ${s.n_practice}` : `Screen ${s.progress.current} of ${s.progress.of}`;
  $("bar").style.width = s.is_practice ? "0" : `${100 * (s.progress.current - 1) / s.progress.of}%`;
  $("rows").innerHTML = s.rows.map((r, i) => `
    <div class="row" data-cond="${esc(r.cond_id)}">
      <p class="cond"><span class="n">${i + 1}</span><span>${esc(r.text)}</span></p>
      <div class="cols choice" role="radiogroup" aria-label="${esc(r.text)}">
        <label class="opt ab"><input type="radio" name="c${i}" value="left" aria-label="A"><span>A</span></label>
        <label class="opt ct"><input type="radio" name="c${i}" value="cant_tell"><span>Can't tell</span></label>
        <label class="opt ab"><input type="radio" name="c${i}" value="right" aria-label="B"><span>B</span></label>
      </div>
    </div>`).join("");
  const imgs = [["img-left", s.images.left], ["img-ref", s.images.ref], ["img-right", s.images.right]];
  await Promise.all(imgs.map(([id, src]) => new Promise(res => { const el = $(id); el.onload = el.onerror = res; el.src = src; })));
  ["left", "ref", "right"].forEach(k => $("z-" + k).src = s.images[k]);
  busy = false; refresh();
  show("s-trial"); shownAt = performance.now();
}

const rowEls = () => [...document.querySelectorAll("#rows .row")];
const answerOf = (row) => row.querySelector("input:checked")?.value;
function refresh() {
  const rows = rowEls();
  const open = rows.filter(r => !answerOf(r));
  rows.forEach(r => { r.classList.toggle("done", !!answerOf(r)); r.classList.toggle("active", r === open[0]); });
  $("next").disabled = open.length > 0 || busy;
  $("remaining").textContent = open.length ? `${open.length} of ${rows.length} left` : "All answered";
}
$("rows").addEventListener("change", refresh);

async function next() {
  if (!screen || busy || $("next").disabled) return;
  busy = true; $("next").disabled = true;
  const choices = {};
  rowEls().forEach((r, i) => { choices[screen.rows[i].cond_id] = answerOf(r); });
  try {
    await api("/api/answer", {session_id: sid, idx: screen.idx, choices, dwell_ms: Math.round(performance.now() - shownAt)});
    await loadScreen();
  } catch (e) { busy = false; fail(e.message); }
}
$("next").onclick = next;

// keyboard: A / B / C answer the highlighted row, Enter goes on
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { $("zoom").hidden = true; return; }
  if ($("s-trial").hidden || e.altKey || e.ctrlKey || e.metaKey) return;
  const k = e.key.toLowerCase();
  if (k === "enter") { e.preventDefault(); return next(); }
  const v = {a: "left", b: "right", c: "cant_tell"}[k];
  const row = document.querySelector("#rows .row.active");
  if (!v || !row) return;
  row.querySelector(`input[value="${v}"]`).checked = true; refresh();
});

// enlarge: all three images side by side
$("triplet").onclick = () => { $("zoom").hidden = false; };
$("zoom").onclick = () => { $("zoom").hidden = true; };

init().catch(e => fail(e.message));
}

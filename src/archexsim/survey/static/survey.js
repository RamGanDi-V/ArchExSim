// Survey client (spec §4.1). The browser keeps only the random session id.
const $ = (id) => document.getElementById(id);
const SID = "archexsim_survey_session", DONE = "archexsim_survey_done";
const LS = {  // localStorage may be unavailable (privacy mode, sandboxed frames)
  get: (k) => { try { return LS.get(k); } catch { return null; } },
  set: (k, v) => { try { LS.set(k, v); } catch {} },
  del: (k) => { try { LS.del(k); } catch {} },
};
let cfg, sid = LS.get(SID), screen = null, shownAt = 0, sentPractice = false;

const esc = (s) => s.replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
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
function show(id) { document.querySelectorAll("main > section").forEach(s => s.hidden = s.id !== id); window.scrollTo(0, 0); }
function fail(m) { $("error").textContent = m; $("error").hidden = false; }
async function api(path, body) {
  if (window.LOCAL_API) return window.LOCAL_API(path, body);  // offline demo page (static_demo.py)
  const r = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
function fillSelect(el, options) {
  el.append(new Option("Prefer not to answer", ""));
  options.forEach(o => el.append(new Option(o, o)));
}

// no "back": keep the user on this page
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
  fillSelect($("role"), cfg.roles); fillSelect($("experience"), cfg.experience_bands);
  if (!cfg.n_practice) $("start").textContent = "Start";
  if (LS.get(DONE)) return show("s-already");
  if (sid) { try { return await loadScreen(); } catch { LS.del(SID); sid = null; } }
  show("s-consent");
}

$("agree").onchange = () => $("to-background").disabled = !$("agree").checked;
$("to-background").onclick = () => show("s-background");
$("start").onclick = async () => {
  try {
    const r = await api("/api/start", {consent: true, role: $("role").value || null,
      experience: $("experience").value || null, viewport_width: window.innerWidth});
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
    $("bar").style.width = "100%"; $("progress-label").textContent = "";
    return show("s-done");
  }
  if (!s.is_practice && s.idx === s.n_practice && s.n_practice > 0 && !sentPractice) {
    sentPractice = true; $("progress-label").textContent = ""; return show("s-interlude");
  }
  screen = s;
  $("practice-banner").hidden = !s.is_practice;
  $("progress-label").textContent = s.is_practice ? `Practice ${s.idx + 1} / ${s.n_practice}` : `${s.progress.current} / ${s.progress.of}`;
  $("bar").style.width = s.is_practice ? "0" : `${100 * (s.progress.current - 1) / s.progress.of}%`;
  const tbody = $("rows"); tbody.innerHTML = "";
  for (const r of s.rows) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td class="text">${esc(r.text)}</td>` + ["left", "right", "cant_tell"].map(v =>
      `<td><label class="${v === "cant_tell" ? "cant" : ""}"><input type="radio" name="${r.cond_id}" value="${v}"><span>${{left: "A", right: "B", cant_tell: "Can't tell"}[v]}</span></label></td>`).join("");
    tr.addEventListener("change", () => { tr.classList.add("answered"); checkNext(); });
    tbody.append(tr);
  }
  $("next").disabled = true;
  const imgs = [["img-left", s.images.left], ["img-ref", s.images.ref], ["img-right", s.images.right]];
  await Promise.all(imgs.map(([id, src]) => new Promise(res => { const el = $(id); el.onload = el.onerror = res; el.src = src; })));
  ["left", "ref", "right"].forEach(k => $("z-" + k).src = s.images[k]);
  show("s-trial"); shownAt = performance.now();
}

function checkNext() {
  $("next").disabled = screen.rows.some(r => !document.querySelector(`input[name="${CSS.escape(r.cond_id)}"]:checked`));
}

$("next").onclick = async () => {
  $("next").disabled = true;
  const choices = {};
  for (const r of screen.rows) choices[r.cond_id] = document.querySelector(`input[name="${CSS.escape(r.cond_id)}"]:checked`).value;
  try {
    await api("/api/answer", {session_id: sid, idx: screen.idx, choices, dwell_ms: Math.round(performance.now() - shownAt)});
    await loadScreen();
  } catch (e) { fail(e.message); }
};

// enlarge: all three images side by side
$("triplet").onclick = () => { $("zoom").hidden = false; };
$("zoom").onclick = () => { $("zoom").hidden = true; };
document.addEventListener("keydown", e => { if (e.key === "Escape") $("zoom").hidden = true; });

init().catch(e => fail(e.message));

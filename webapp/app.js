/* Sentinel MoE console. Plays back webapp/data/demo.js written by export_demo.py.
   Keys: ← → step probes · S switch model · A auto-scan */
(() => {
  const D = window.DEMO;
  const $ = (id) => document.getElementById(id);
  if (!D) {
    $("finding").textContent = "No demo data. Run: python webapp/export_demo.py";
    return;
  }

  const STAGES = { stage0: "Stage 0 · zero-shot", stage2: "Stage 2 · fine-tuned" };
  const DISTS = [4.2, 2.6, 1.0];
  const has = (s) => s in D.stages;
  const gallery = Object.fromEntries(D.gallery.map((g) => [g.id, g.img]));
  const pad = (id) => String(id).padStart(3, "0");
  const pct = (x) => x.toFixed(2) + "%";
  const name = (p) => p.img.split("/").pop().replace(".jpg", "");
  const hit = (s, i) => D.stages[s].matches[i][0][0] === D.probes[i].id;
  D.probes.forEach((p, i) => (p.i = i));

  // self-checks: exported metrics agree with the per-probe matches
  for (const s in D.stages) {
    const n = D.probes.filter((p) => hit(s, p.i)).length;
    console.assert(Math.abs((100 * n) / D.probes.length - D.stages[s].rank1) < 1e-3, s + " rank1 mismatch");
  }

  const st = { stage: has("stage2") ? "stage2" : "stage0", dist: "all", cam: "all", errorsOnly: false, sel: 0, auto: null };

  /* ---------- controls ---------- */
  function radios(el, items, key, onPick) {
    el.innerHTML = "";
    for (const [value, label, disabled, hint] of items) {
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(st[key] === value));
      b.innerHTML = label + (hint ? `<small>${hint}</small>` : "");
      if (disabled) { b.disabled = true; }
      b.onclick = () => { st[key] = value; onPick(); };
      el.appendChild(b);
    }
  }

  function renderControls() {
    radios($("stageSwitch"), Object.entries(STAGES).map(([k, v]) => [k, v, !has(k), has(k) ? "" : "not exported"]), "stage", renderAll);
    radios($("distFilter"), [["all", "All distances"], ...DISTS.map((d) => [d, d.toFixed(1) + " m"])], "dist", renderAll);
    radios($("camFilter"), [["all", "All cameras"], ...[1, 2, 3, 4, 5].map((c) => [c, "Cam " + c])], "cam", renderAll);
  }

  /* ---------- finding line ---------- */
  function renderFinding() {
    const n = D.probes.length, ids = D.gallery.length;
    const miss = (s) => D.probes.filter((p) => !hit(s, p.i));
    const far = (s) => D.stages[s].by_distance["4.2"].rank1;
    let html;
    if (has("stage2")) {
      const m0 = miss("stage0"), fixed = m0.filter((p) => hit("stage2", p.i)).length;
      html = `Fine-tuning on SCface fixes <b>${fixed} of ${m0.length}</b> zero-shot misses; at 4.2 m, Rank-1 rises from <b>${pct(far("stage0"))}</b> to <b>${pct(far("stage2"))}</b>.`;
    } else {
      const m0 = miss("stage0"), farMiss = m0.filter((p) => p.distance === 4.2).length;
      html = `Zero-shot TinyFace checkpoint names <b>${pct(D.stages.stage0.rank1)}</b> of ${n} CCTV probes correctly against ${ids} watchlist faces; <b>${farMiss} of ${m0.length}</b> misses are at 4.2 m.`;
    }
    $("finding").innerHTML = html;
  }

  /* ---------- feed ---------- */
  const filtered = () => D.probes.filter((p) =>
    (st.dist === "all" || p.distance === st.dist) &&
    (st.cam === "all" || p.cam === st.cam) &&
    (!st.errorsOnly || !hit(st.stage, p.i)));

  function renderFeed() {
    const list = filtered();
    $("feedCount").textContent = `${list.length} / ${D.probes.length}`;
    const box = $("thumbs");
    box.innerHTML = "";
    if (!list.length) {
      box.innerHTML = `<p class="empty">No probes match these filters.${st.errorsOnly ? " This model has no misses here." : ""}</p>`;
      return;
    }
    const frag = document.createDocumentFragment();
    for (const p of list) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "thumb" + (p.i === st.sel ? " sel" : "") + (hit(st.stage, p.i) ? "" : " miss");
      b.setAttribute("role", "option");
      b.setAttribute("aria-selected", String(p.i === st.sel));
      b.setAttribute("aria-label", `Probe ${name(p)}, camera ${p.cam}, ${p.distance.toFixed(1)} metres${hit(st.stage, p.i) ? "" : ", misidentified"}`);
      b.innerHTML = `<img loading="lazy" src="${p.img}" alt=""><span>${pad(p.id)}</span>`;
      b.onclick = () => select(p.i);
      frag.appendChild(b);
    }
    box.appendChild(frag);
  }

  /* ---------- match panel ---------- */
  function renderMatch(animate) {
    const p = D.probes[st.sel], m = D.stages[st.stage].matches[st.sel];
    const ok = m[0][0] === p.id;
    $("probeImg").src = p.img;
    $("probeImg").alt = `CCTV probe of subject ${pad(p.id)}, camera ${p.cam} at ${p.distance} m`;
    $("matchImg").src = gallery[m[0][0]];
    $("matchImg").alt = `Watchlist frontal photo of subject ${pad(m[0][0])}`;
    $("hudCam").textContent = `CAM ${p.cam}`;
    $("hudDist").textContent = `${p.distance.toFixed(1)} m`;
    $("probeName").textContent = name(p);
    $("matchName").textContent = "ID " + pad(m[0][0]);
    $("topScore").textContent = m[0][1].toFixed(3);
    $("truth").textContent = "ID " + pad(p.id);
    const v = $("verdict");
    v.className = "pill " + (ok ? "ok" : "bad");
    v.textContent = ok ? "Identified" : "Misidentified";

    $("cands").innerHTML = m.map(([id, s], k) => `
      <li class="cand${id === p.id ? " truth" : ""}" style="animation-delay:${animate ? 0.35 + k * 0.06 : 0}s">
        <span class="rank mono">${k + 1}</span>
        <img src="${gallery[id]}" alt="">
        <span class="who mono">ID ${pad(id)}</span>
        <span class="bar"><i style="transform:scaleX(${Math.max(0, s).toFixed(3)})"></i></span>
        <span class="val mono">${s.toFixed(3)}</span>
      </li>`).join("");

    if (animate) {
      const f = $("probeFrame");
      f.style.setProperty("--h", f.clientHeight + "px");
      f.classList.remove("scanning"); void f.offsetWidth; f.classList.add("scanning");
    }
  }

  /* ---------- subject matrix ---------- */
  function renderMatrix() {
    const p = D.probes[st.sel];
    const mine = D.probes.filter((q) => q.id === p.id);
    const hits = mine.filter((q) => hit(st.stage, q.i)).length;
    $("matrixSubject").textContent = pad(p.id);
    $("matrixScore").textContent = `${hits} / ${mine.length} identified`;
    let html = `<span></span>` + [1, 2, 3, 4, 5].map((c) => `<span class="lab col">cam ${c}</span>`).join("");
    for (const d of DISTS) {
      html += `<span class="lab">${d.toFixed(1)} m</span>`;
      for (const c of [1, 2, 3, 4, 5]) {
        const q = mine.find((x) => x.cam === c && x.distance === d);
        html += q
          ? `<button type="button" class="cell${hit(st.stage, q.i) ? "" : " miss"}${q.i === st.sel ? " sel" : ""}" data-i="${q.i}" aria-label="Camera ${c} at ${d} m${hit(st.stage, q.i) ? "" : ", misidentified"}"><img src="${q.img}" alt=""></button>`
          : `<span class="cell" aria-label="no capture"></span>`;
      }
    }
    const el = $("matrix");
    el.innerHTML = html;
    el.querySelectorAll("button.cell").forEach((b) => (b.onclick = () => select(+b.dataset.i)));
  }

  /* ---------- distance table ---------- */
  function renderDistTable() {
    const two = has("stage2");
    let html = `<tr><th>Distance</th><th class="num">Probes</th><th class="num">Stage 0</th>${two ? `<th class="num">Stage 2</th><th class="num">Change</th>` : ""}</tr>`;
    const all = (s) => ({ n: D.probes.length, rank1: D.stages[s].rank1 });
    for (const d of [...DISTS, "All"]) {
      const k = d === "All" ? null : d.toFixed(1), a = k ? D.stages.stage0.by_distance[k] : all("stage0");
      html += `<tr><td class="mono">${k ? k + " m" : "All"}</td><td class="num">${a.n}</td><td class="num">${pct(a.rank1)}</td>`;
      if (two) {
        const b = k ? D.stages.stage2.by_distance[k] : all("stage2"), diff = +b.rank1.toFixed(2) - +a.rank1.toFixed(2);
        html += `<td class="num">${pct(b.rank1)}</td><td class="num ${diff > 0 ? "up" : ""}">${diff === 0 ? "0.00" : (diff > 0 ? "+" : "") + diff.toFixed(2)}</td>`;
      }
      html += "</tr>";
    }
    $("distTable").innerHTML = html;
  }

  /* ---------- report ---------- */
  function renderReport() {
    const s0 = D.stages.stage0, s2 = D.stages.stage2;
    const misses = D.probes.filter((p) => !hit(st.stage, p.i));
    $("kpis").innerHTML = [
      ["Rank-1 · Stage 0", pct(s0.rank1), "zero-shot TinyFace"],
      ["Rank-1 · Stage 2", s2 ? pct(s2.rank1) : "—", s2 ? "fine-tuned on SCface" : "checkpoint not exported"],
      ["Rank-5 · " + STAGES[st.stage].split(" · ")[0], pct(D.stages[st.stage].rank5), "true identity in top 5"],
      ["Test probes", `${D.probes.length} <small>/ ${D.gallery.length} IDs</small>`, "subjects never seen in training"],
    ].map(([l, v, c]) => `<div class="kpi"><div class="meta">${l}</div><div class="v">${v}</div><div class="meta">${c}</div></div>`).join("");

    // bars on an 80-100% axis: all three distances sit above 90%, a 0-100 axis would hide the gaps
    const lo = 80, w = (x) => Math.max(0, ((x - lo) / (100 - lo)) * 100).toFixed(1);
    $("distChart").innerHTML = `<div class="dchart">${DISTS.map((d) => {
      const k = d.toFixed(1);
      const row = (s, cls) => `<div class="brow"><div class="btrack ${cls}"><i style="width:${w(s.by_distance[k].rank1)}%"></i></div><span class="num">${pct(s.by_distance[k].rank1)}</span></div>`;
      return `<div class="drow"><span class="mono">${d.toFixed(1)} m</span><div class="bars">${row(s0, "")}${s2 ? row(s2, "s2") : ""}</div></div>`;
    }).join("")}</div>
      <div class="axis"><span>80%</span><span>85%</span><span>90%</span><span>95%</span><span>100%</span></div>
      <div class="legend"><span><i style="background:var(--soft)"></i>Stage 0 · zero-shot</span>${s2 ? `<span><i style="background:var(--accent)"></i>Stage 2 · fine-tuned</span>` : `<span>Stage 2 not exported yet</span>`}</div>`;

    $("failMeta").textContent = `${STAGES[st.stage]} · ${misses.length} of ${D.probes.length} probes`;
    $("fails").innerHTML = misses.length ? misses.map((p) => {
      const wrong = D.stages[st.stage].matches[p.i][0][0];
      return `<button type="button" class="fail" data-i="${p.i}" aria-label="Open probe ${name(p)}">
        <div class="trio"><img src="${p.img}" alt=""><img src="${gallery[wrong]}" alt=""><img src="${gallery[p.id]}" alt=""></div>
        <div class="cap"><span>Probe<b>${p.distance.toFixed(1)}m c${p.cam}</b></span><span class="wrong">Matched<b>ID ${pad(wrong)}</b></span><span>Actually<b>ID ${pad(p.id)}</b></span></div>
      </button>`;
    }).join("") : `<p class="meta">No misidentified probes for this model.</p>`;
    $("fails").querySelectorAll(".fail").forEach((b) => (b.onclick = () => { location.hash = "identify"; select(+b.dataset.i); }));
  }

  /* ---------- glue ---------- */
  function select(i, animate = true) {
    st.sel = i;
    renderFeed(); renderMatch(animate); renderMatrix();
    document.querySelector(".thumb.sel")?.scrollIntoView({ block: "nearest" });
  }

  function renderAll() {
    renderControls(); renderFeed(); renderMatch(true); renderMatrix(); renderDistTable(); renderReport(); route();
    document.dispatchEvent(new CustomEvent("stagechange", { detail: st.stage }));
  }

  function step(dir) {
    const list = filtered();
    if (!list.length) return;
    const at = list.findIndex((p) => p.i === st.sel);
    select(list[(at + dir + list.length) % list.length].i);
  }

  function setAuto(on) {
    clearInterval(st.auto);
    st.auto = on ? setInterval(() => step(1), 2400) : null;
    $("autoBtn").setAttribute("aria-pressed", String(on));
    $("autoBtn").textContent = on ? "Stop scan" : "Auto-scan";
  }

  const TITLES = { identify: "Probe identification", report: "Evaluation report", live: "Live recognition" };
  function route() {
    const view = location.hash.slice(1) in TITLES ? location.hash.slice(1) : "identify";
    for (const v in TITLES) $("view-" + v).hidden = v !== view;
    $("title").textContent = TITLES[view];
    $("autoBtn").hidden = view === "live";
    if (view === "live") {
      setAuto(false);
      $("finding").textContent = "Enroll people from their photos, then drop in a photo or video. Every face is detected, aligned and matched by FaceMoE on this machine.";
    } else renderFinding();
    document.querySelectorAll(".rail a[data-view]").forEach((a) => {
      a.classList.toggle("active", a.dataset.view === view);
      a.toggleAttribute("aria-current", a.dataset.view === view);
    });
  }

  $("errorsOnly").onchange = (e) => { st.errorsOnly = e.target.checked; renderFeed(); };
  $("autoBtn").onclick = () => setAuto(!st.auto);
  window.addEventListener("hashchange", route);
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "ArrowRight") { step(1); e.preventDefault(); }
    else if (e.key === "ArrowLeft") { step(-1); e.preventDefault(); }
    else if (e.key.toLowerCase() === "s" && has("stage2")) { st.stage = st.stage === "stage0" ? "stage2" : "stage0"; renderAll(); }
    else if (e.key.toLowerCase() === "a") setAuto(!st.auto);
  });

  // open on a far (4.2 m) probe: the hard case is the interesting one to film
  window.sentinelStage = () => st.stage;
  st.sel = (D.probes.find((p) => p.distance === 4.2 && p.cam === 1) || D.probes[0]).i;
  renderAll();
})();

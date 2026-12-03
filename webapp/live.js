/* Live recognition view: talks to webapp/server.py. Videos are sampled in the
   browser (seek + canvas), so the server only ever sees still frames. */
(() => {
  const $ = (id) => document.getElementById(id);
  const stage = () => (window.sentinelStage ? window.sentinelStage() : "stage0");
  const MAX_SIDE = 1280;
  let frames = [];     // [{t, w, h, faces}] for the current media (one entry for a photo)
  let media = null;    // <img> or <video>
  let scanToken = 0;   // bumps to cancel a running video scan

  async function api(path, body) {
    const res = await fetch("/api/" + path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  // Draw any image/video frame into a JPEG data URL no larger than MAX_SIDE.
  function snapshot(src, w, h) {
    const k = Math.min(1, MAX_SIDE / Math.max(w, h));
    const c = document.createElement("canvas");
    c.width = Math.round(w * k); c.height = Math.round(h * k);
    c.getContext("2d").drawImage(src, 0, 0, c.width, c.height);
    return { url: c.toDataURL("image/jpeg", 0.9), w: c.width, h: c.height };
  }

  const readImage = (file) => new Promise((ok, bad) => {
    const img = new Image();
    img.onload = () => ok(img);
    img.onerror = () => bad(new Error(`${file.name} is not a readable image`));
    img.src = URL.createObjectURL(file);
  });

  /* ---------- watchlist ---------- */
  function renderPeople(s) {
    $("wlCount").textContent = `${s.people.length} people · ${s.images} photos`;
    const ul = $("people");
    ul.innerHTML = "";
    if (!s.people.length) {
      ul.innerHTML = `<li class="meta">Nobody enrolled yet. Every face will read as Unknown.</li>`;
      return;
    }
    for (const p of s.people) {
      const li = document.createElement("li");
      li.innerHTML = `<img alt=""><span class="pname"></span><span class="meta num">${p.ids.length}</span><button type="button" class="ghost small">Remove</button>`;
      li.querySelector("img").src = p.thumb;
      li.querySelector(".pname").textContent = p.name;
      const b = li.querySelector("button");
      b.setAttribute("aria-label", "Remove " + p.name);
      b.onclick = async () => renderPeople(await api("remove", { name: p.name }));
      ul.appendChild(li);
    }
  }

  async function enroll(e) {
    e.preventDefault();
    const name = $("enrollName").value.trim(), files = [...$("enrollFiles").files];
    if (!name || !files.length) return;
    $("enrollBtn").disabled = true;
    $("enrollStatus").textContent = `Enrolling ${name}…`;
    try {
      const images = [];
      for (const f of files.slice(0, 20)) {
        const img = await readImage(f);
        images.push(snapshot(img, img.naturalWidth, img.naturalHeight).url);
      }
      const s = await api("enroll", { name, images });
      renderPeople(s);
      $("enrollStatus").textContent = `${name} added` + (s.skipped ? ` · ${s.skipped} photo(s) had no detectable face` : "");
      e.target.reset();
      rerun();
    } catch (err) {
      $("enrollStatus").textContent = err.message;
    } finally {
      $("enrollBtn").disabled = false;
    }
  }

  /* ---------- media ---------- */
  // Highest-cosine identity, unless it scores under the server's calibrated threshold: then Unknown.
  const best = (f) => f.matches[0] && f.matches[0].score >= +$("thresh").value ? f.matches[0] : null;

  function draw(frame) {
    const cv = $("overlay"), ctx = cv.getContext("2d");
    if (!frame) { ctx.clearRect(0, 0, cv.width, cv.height); return; }
    cv.width = frame.w; cv.height = frame.h;
    const px = Math.max(2, frame.w / 400), fs = Math.max(13, frame.w / 50);
    ctx.font = `600 ${fs}px "Public Sans", system-ui, sans-serif`;
    for (const f of frame.faces) {
      const [x, y, w, h] = f.box, m = best(f);
      const col = m ? "#5fc39c" : "#e5566f";
      ctx.lineWidth = px; ctx.strokeStyle = col; ctx.strokeRect(x, y, w, h);
      const label = m ? `${m.name}  ${m.score.toFixed(2)}` : "Unknown";
      const tw = ctx.measureText(label).width + fs * 0.8, th = fs * 1.5;
      const ly = y - th >= 0 ? y - th : y + h;
      const lx = Math.max(0, Math.min(x - px / 2, frame.w - tw));  // keep the label inside the frame
      ctx.fillStyle = col; ctx.fillRect(lx, ly, tw, th);
      ctx.fillStyle = "#000"; ctx.fillText(label, lx + fs * 0.4, ly + fs * 1.1);
    }
  }

  function frameAt(t) {
    let pick = null;
    for (const f of frames) if (f.t <= t + 0.05) pick = f;
    return pick;
  }

  function renderDets() {
    const ul = $("dets");
    ul.innerHTML = "";
    const isVideo = media && media.tagName === "VIDEO";
    let items;
    if (!isVideo) {
      items = (frames[0]?.faces || []).map((f) => ({ f, m: best(f) }));
    } else {
      // one row per person (best sighting), unknown faces grouped into one row
      const people = new Map();
      let unknown = 0, firstUnknown = null;
      for (const fr of frames) for (const f of fr.faces) {
        const m = best(f);
        if (!m) { unknown++; firstUnknown ??= { f, t: fr.t }; continue; }
        const p = people.get(m.name);
        if (!p) people.set(m.name, { f, m, t: fr.t, n: 1 });
        else { p.n++; if (m.score > p.m.score) { p.f = f; p.m = m; } }
      }
      items = [...people.values()].sort((a, b) => a.t - b.t);
      if (unknown) items.push({ f: firstUnknown.f, m: null, t: firstUnknown.t, n: unknown });
    }
    const faces = isVideo ? frames.reduce((a, f) => a + f.faces.length, 0) : items.length;
    $("detCount").textContent = isVideo ? `${items.length} rows · ${faces} faces in ${frames.length} frames` : `${faces} faces`;
    if (!items.length) {
      ul.innerHTML = `<li class="meta">${frames.length ? "No faces found. Try a larger or more front-facing shot." : "Faces found in the photo or video show up here."}</li>`;
      return;
    }
    for (const it of items) {
      const li = document.createElement("li");
      li.className = it.m ? "ok" : "unk";
      li.innerHTML = `<img alt=""><div><b class="dname"></b><span class="meta dsub"></span></div><span class="mono dscore"></span>`;
      li.querySelector("img").src = it.f.crop;
      li.querySelector("img").alt = "Aligned 120 by 120 face crop";
      li.querySelector(".dname").textContent = it.m ? it.m.name : "Unknown";
      li.querySelector(".dsub").textContent = isVideo
        ? `${it.n} sighting${it.n > 1 ? "s" : ""} · first at ${it.t.toFixed(1)} s`
        : it.m ? "" : it.f.matches[0] ? "Not on the watchlist" : "Watchlist is empty";
      li.querySelector(".dscore").textContent = it.f.matches[0] ? (it.m || it.f.matches[0]).score.toFixed(3) : "—";
      if (isVideo) {
        li.tabIndex = 0; li.setAttribute("role", "button");
        li.onclick = li.onkeydown = (e) => { if (e.type === "click" || e.key === "Enter") { media.currentTime = it.t; media.pause(); } };
      }
      ul.appendChild(li);
    }
  }

  function showMedia(el) {
    const wrap = $("mediaWrap");
    wrap.querySelector("img, video")?.remove();
    wrap.prepend(el);
    media = el;
    $("drop").hidden = true; $("viewer").hidden = false;
  }

  async function runPhoto(img) {
    const snap = snapshot(img, img.naturalWidth, img.naturalHeight);
    $("mediaStatus").textContent = "Detecting faces…";
    const r = await api("recognize", { image: snap.url, stage: stage() });
    frames = [{ t: 0, w: snap.w, h: snap.h, faces: r.faces }];
    $("mediaStatus").textContent = `${r.faces.length} face(s) · ${r.stage === "stage2" ? "Stage 2 fine-tuned" : "Stage 0 zero-shot"} model`;
    draw(frames[0]); renderDets();
  }

  const seek = (v, t) => new Promise((ok) => { v.addEventListener("seeked", ok, { once: true }); v.currentTime = t; });

  async function runVideo(v) {
    const token = ++scanToken;
    frames = [];
    v.pause(); v.controls = false;
    const step = Math.max(0.5, v.duration / 120), total = Math.floor(v.duration / step) + 1;
    for (let i = 0; i < total; i++) {
      if (token !== scanToken) return;
      const t = Math.min(i * step, v.duration - 0.05);
      await seek(v, t);
      const snap = snapshot(v, v.videoWidth, v.videoHeight);
      const r = await api("recognize", { image: snap.url, stage: stage() });
      if (token !== scanToken) return;
      frames.push({ t, w: snap.w, h: snap.h, faces: r.faces });
      draw(frames.at(-1)); renderDets();
      $("mediaStatus").textContent = `Scanning frame ${i + 1} of ${total}…`;
    }
    $("mediaStatus").textContent = `Scanned ${total} frames every ${step.toFixed(1)} s. Press play to watch with labels.`;
    v.controls = true;
    await seek(v, 0);
    draw(frameAt(0));
  }

  async function load(file) {
    if (!file) return;
    scanToken++;
    frames = []; draw(null); renderDets();
    try {
      if (file.type.startsWith("video/")) {
        const v = document.createElement("video");
        v.muted = true; v.playsInline = true; v.preload = "auto";
        v.src = URL.createObjectURL(file);
        await new Promise((ok, bad) => { v.onloadeddata = ok; v.onerror = () => bad(new Error("This browser cannot play that video format.")); });
        showMedia(v);
        v.addEventListener("timeupdate", () => draw(frameAt(v.currentTime)));
        v.addEventListener("seeked", () => draw(frameAt(v.currentTime)));
        await runVideo(v);
      } else {
        const img = await readImage(file);
        img.alt = "Uploaded photo";
        showMedia(img);
        await runPhoto(img);
      }
    } catch (err) {
      $("mediaStatus").textContent = err.message;
    }
  }

  // Re-score the current photo after the watchlist or model changes (videos keep their scan).
  function rerun() {
    if (media && media.tagName === "IMG") runPhoto(media).catch((e) => ($("mediaStatus").textContent = e.message));
  }

  /* ---------- wiring ---------- */
  $("enrollForm").onsubmit = enroll;
  $("scfaceBtn").onclick = async () => {
    $("enrollStatus").textContent = "Adding SCface Test subjects…";
    try { renderPeople(await api("enroll-scface", {})); $("enrollStatus").textContent = "43 SCface frontal photos added"; rerun(); }
    catch (err) { $("enrollStatus").textContent = err.message; }
  };
  $("mediaFile").onchange = (e) => load(e.target.files[0]);
  const drop = $("drop");
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); load(e.dataTransfer.files[0]); };
  $("clearMedia").onclick = () => {
    scanToken++; frames = []; media?.remove(); media = null; draw(null); renderDets();
    $("viewer").hidden = true; $("drop").hidden = false; $("mediaFile").value = "";
  };

  $("thresh").oninput = () => {
    $("threshVal").textContent = (+$("thresh").value).toFixed(2);
    renderDets();
    draw(media && media.tagName === "VIDEO" ? frameAt(media.currentTime) : frames[0]);
  };
  document.addEventListener("stagechange", async () => {
    try { await api("stage", { stage: stage() }); rerun(); } catch (err) { $("mediaStatus").textContent = err.message; }
  });

  api("status").then((s) => { $("thresh").value = s.threshold; $("threshVal").textContent = s.threshold.toFixed(2); renderPeople(s); }).catch(() => {
    $("liveOffline").hidden = false;
    document.querySelectorAll("#view-live input, #view-live button").forEach((el) => (el.disabled = true));
  });
})();

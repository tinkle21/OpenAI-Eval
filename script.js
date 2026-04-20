(() => {
  const anchor = MODELS.find((m) => m.anchor);
  const challengers = MODELS.filter((m) => !m.anchor);

  const state = {
    brand: "all",
    index: 0,
  };

  // ---- Rendering helpers --------------------------------------------------

  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") node.className = v;
      else if (k === "html") node.innerHTML = v;
      else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
      else if (v !== undefined && v !== null) node.setAttribute(k, v);
    }
    for (const c of children.flat()) {
      if (c == null) continue;
      node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    }
    return node;
  };

  const benchRow = (key, val, maxOfPair) => {
    const meta = BENCH_META[key];
    if (val == null) {
      return el("div", { class: "bench-row" },
        el("span", { class: "name" }, meta.label),
        el("div", { class: "bar" }),
        el("span", { class: "val" }, "—"),
      );
    }
    const pct = Math.min(100, (val / meta.max) * 100);
    const bar = el("div", { class: "bar" });
    const fill = el("div", { class: "fill" });
    fill.style.width = pct + "%";
    bar.appendChild(fill);
    return el("div", { class: "bench-row" },
      el("span", { class: "name" }, meta.label),
      bar,
      el("span", { class: "val" }, val + meta.unit),
    );
  };

  const modelCard = (model) => {
    const card = el("div", { class: "model-card" });
    const head = el("div", { class: "model-head" },
      el("h3", {}, model.name),
      el("div", { class: "vendor" }, model.vendor + " · " + model.released),
      el("p", { class: "tagline" }, model.tagline),
    );

    const specs = el("div", { class: "spec-grid" },
      el("div", { class: "spec" }, el("div", { class: "k" }, "Context"), el("div", { class: "v" }, model.contextWindow)),
      el("div", { class: "spec" }, el("div", { class: "k" }, "Max output"), el("div", { class: "v" }, model.maxOutput)),
      el("div", { class: "spec" }, el("div", { class: "k" }, "Modalities"), el("div", { class: "v" }, model.modalities.join(" · "))),
      el("div", { class: "spec" }, el("div", { class: "k" }, "Pricing"), el("div", { class: "v" }, model.pricing)),
    );

    const benchTitle = el("div", { class: "bench-title" }, "Benchmarks");
    const benchList = el("div", { class: "bench-list" });
    for (const k of Object.keys(BENCH_META)) {
      benchList.appendChild(benchRow(k, model.benchmarks[k]));
    }

    const actions = el("div", { class: "card-actions" },
      el("button", { class: "btn primary", onclick: () => openModal(model.id) }, "Open sub-page →"),
    );

    card.append(head, specs, benchTitle, benchList, actions);
    return card;
  };

  // ---- Anchor pane --------------------------------------------------------

  const anchorPane = document.getElementById("anchorPane");
  anchorPane.appendChild(modelCard(anchor));

  // ---- Challenger controls ------------------------------------------------

  const brands = [...new Set(challengers.map((m) => m.brand))];
  const brandFilter = document.getElementById("brandFilter");
  for (const b of brands) {
    brandFilter.appendChild(el("option", { value: b }, b));
  }
  brandFilter.addEventListener("change", (e) => {
    state.brand = e.target.value;
    state.index = 0;
    renderDeck();
    updateChips();
    rebuildModelSelect();
  });

  const brandChips = document.getElementById("brandChips");
  const updateChips = () => {
    brandChips.innerHTML = "";
    const values = ["all", ...brands];
    for (const b of values) {
      const chip = el("div", { class: "chip" + (state.brand === b ? " active" : ""), onclick: () => {
        state.brand = b;
        brandFilter.value = b;
        state.index = 0;
        renderDeck();
        updateChips();
        rebuildModelSelect();
      } }, b === "all" ? "All" : b);
      brandChips.appendChild(chip);
    }
  };
  updateChips();

  const modelSelect = document.getElementById("modelSelect");
  const rebuildModelSelect = () => {
    modelSelect.innerHTML = "";
    for (const m of filtered()) {
      modelSelect.appendChild(el("option", { value: m.id }, m.name));
    }
    const current = filtered()[state.index];
    if (current) modelSelect.value = current.id;
  };
  modelSelect.addEventListener("change", (e) => {
    const idx = filtered().findIndex((m) => m.id === e.target.value);
    if (idx >= 0) {
      state.index = idx;
      renderDeck();
    }
  });

  const filtered = () =>
    state.brand === "all" ? challengers : challengers.filter((m) => m.brand === state.brand);

  // ---- Card deck ----------------------------------------------------------

  const cardTrack = document.getElementById("cardTrack");
  const viewport = document.getElementById("cardViewport");

  const renderDeck = () => {
    cardTrack.innerHTML = "";
    const list = filtered();
    if (list.length === 0) {
      cardTrack.appendChild(el("div", { class: "deck-card" },
        el("div", { class: "model-card" },
          el("p", { class: "muted" }, "No models for this brand."))));
      return;
    }
    state.index = Math.max(0, Math.min(state.index, list.length - 1));
    for (const m of list) {
      const card = el("div", { class: "deck-card", onclick: (ev) => {
        if (ev.target.closest("button")) return;
        openModal(m.id);
      } });
      card.appendChild(modelCard(m));
      cardTrack.appendChild(card);
    }
    cardTrack.style.transform = `translateX(-${state.index * 100}%)`;
    rebuildModelSelect();
    const current = list[state.index];
    if (current) {
      modelSelect.value = current.id;
      refreshUsecaseSelector();
    }
  };

  document.getElementById("nextBtn").addEventListener("click", () => stepDeck(1));
  document.getElementById("prevBtn").addEventListener("click", () => stepDeck(-1));

  const stepDeck = (dir) => {
    const list = filtered();
    if (list.length === 0) return;
    state.index = (state.index + dir + list.length) % list.length;
    renderDeck();
  };

  // Keyboard arrows
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
    if (e.key === "ArrowRight") stepDeck(1);
    if (e.key === "ArrowLeft") stepDeck(-1);
  });

  // Drag / swipe
  let dragStart = null;
  let dragDelta = 0;
  const onDown = (x) => {
    dragStart = x;
    dragDelta = 0;
    cardTrack.classList.add("grabbing");
  };
  const onMove = (x) => {
    if (dragStart == null) return;
    dragDelta = x - dragStart;
    const w = viewport.clientWidth;
    const base = -state.index * 100;
    const deltaPct = (dragDelta / w) * 100;
    cardTrack.style.transform = `translateX(${base + deltaPct}%)`;
  };
  const onUp = () => {
    if (dragStart == null) return;
    cardTrack.classList.remove("grabbing");
    const w = viewport.clientWidth;
    const threshold = w * 0.2;
    if (dragDelta < -threshold) stepDeck(1);
    else if (dragDelta > threshold) stepDeck(-1);
    else cardTrack.style.transform = `translateX(-${state.index * 100}%)`;
    dragStart = null;
    dragDelta = 0;
  };
  viewport.addEventListener("mousedown", (e) => onDown(e.clientX));
  window.addEventListener("mousemove", (e) => { if (dragStart != null) { e.preventDefault(); onMove(e.clientX); } });
  window.addEventListener("mouseup", onUp);
  viewport.addEventListener("touchstart", (e) => onDown(e.touches[0].clientX), { passive: true });
  viewport.addEventListener("touchmove", (e) => onMove(e.touches[0].clientX), { passive: true });
  viewport.addEventListener("touchend", onUp);

  // ---- Modal / sub-page ---------------------------------------------------

  const modalBackdrop = document.getElementById("modalBackdrop");
  const modalBody = document.getElementById("modalBody");
  document.getElementById("modalClose").addEventListener("click", closeModal);
  modalBackdrop.addEventListener("click", (e) => {
    if (e.target === modalBackdrop) closeModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeModal();
  });

  function openModal(id) {
    const m = MODELS.find((x) => x.id === id);
    if (!m) return;
    modalBody.innerHTML = "";
    modalBody.appendChild(el("h2", { id: "modalTitle" }, m.name));
    modalBody.appendChild(el("div", { class: "vendor" }, m.vendor + " · released " + m.released + (m.anchor ? " · ANCHOR" : "")));

    const tags = el("div", { class: "link-row" }, [
      el("span", { class: "link-pill" }, m.contextWindow + " context"),
      el("span", { class: "link-pill" }, m.pricing),
      ...m.modalities.map((x) => el("span", { class: "link-pill" }, x)),
    ]);
    modalBody.appendChild(tags);

    const release = el("div", { class: "section" },
      el("h4", {}, "Vendor release brief"),
      el("p", {}, m.release),
    );
    modalBody.appendChild(release);

    const caps = el("div", { class: "section" },
      el("h4", {}, "Capabilities"),
      el("ul", {}, m.capabilities.map((c) => el("li", {}, c))),
    );
    modalBody.appendChild(caps);

    const best = el("div", { class: "section" },
      el("h4", {}, "Best for"),
      el("ul", {}, m.bestFor.map((c) => el("li", {}, c))),
    );
    modalBody.appendChild(best);

    if (m.caveats && m.caveats.length) {
      const caveats = el("div", { class: "section" },
        el("h4", {}, "Caveats"),
        el("ul", {}, m.caveats.map((c) => el("li", {}, c))),
      );
      modalBody.appendChild(caveats);
    }

    // Full bench table
    const benchSection = el("div", { class: "section" },
      el("h4", {}, "Full benchmark table"),
    );
    const benchList = el("div", { class: "bench-list" });
    for (const k of Object.keys(BENCH_META)) {
      benchList.appendChild(benchRow(k, m.benchmarks[k]));
    }
    benchSection.appendChild(benchList);
    modalBody.appendChild(benchSection);

    // vs. Opus section
    if (!m.anchor) {
      const vs = el("div", { class: "section" }, el("h4", {}, "vs. Claude Opus 4.7"));
      const lines = [];
      for (const k of Object.keys(BENCH_META)) {
        const a = anchor.benchmarks[k];
        const b = m.benchmarks[k];
        if (a == null || b == null) continue;
        const diff = (b - a).toFixed(0);
        const sign = diff > 0 ? "+" : "";
        lines.push(`${BENCH_META[k].label}: ${b} vs ${a} (${sign}${diff})`);
      }
      vs.appendChild(el("ul", {}, lines.map((l) => el("li", {}, l))));
      modalBody.appendChild(vs);
    }

    modalBackdrop.hidden = false;
    document.body.style.overflow = "hidden";
  }

  function closeModal() {
    modalBackdrop.hidden = true;
    document.body.style.overflow = "";
  }

  // ---- Catalog ------------------------------------------------------------

  const catalog = document.getElementById("catalogGrid");
  for (const m of MODELS) {
    catalog.appendChild(el("div", { class: "catalog-card", onclick: () => openModal(m.id) },
      el("div", { class: "name" }, m.name),
      el("div", { class: "vendor" }, m.vendor),
      el("span", { class: "tag" }, m.anchor ? "ANCHOR" : m.brand),
    ));
  }

  // ---- Use case analyzer --------------------------------------------------

  const usecaseChallenger = document.getElementById("usecaseChallenger");
  const usecaseInput = document.getElementById("usecaseInput");
  const usecaseResult = document.getElementById("usecaseResult");

  const refreshUsecaseSelector = () => {
    const prev = usecaseChallenger.value;
    usecaseChallenger.innerHTML = "";
    for (const m of challengers) {
      usecaseChallenger.appendChild(el("option", { value: m.id }, `${m.name} (${m.brand})`));
    }
    const current = filtered()[state.index];
    if (current) usecaseChallenger.value = current.id;
    else if (prev) usecaseChallenger.value = prev;
  };
  refreshUsecaseSelector();

  const scoreModelForUsecase = (model, text) => {
    const t = text.toLowerCase();
    const hits = {};
    for (const [bucket, kws] of Object.entries(USECASE_KEYWORDS)) {
      let count = 0;
      for (const kw of kws) if (t.includes(kw)) count++;
      if (count > 0) hits[bucket] = count;
    }

    // Baseline from headline benchmarks, weighted.
    const b = model.benchmarks;
    let base = 0;
    let weight = 0;
    const add = (v, w) => { if (v != null) { base += v * w; weight += w; } };
    add(b.swe, 1.2);
    add(b.mmlu, 0.6);
    add(b.gpqa, 1);
    add(b.math, 0.8);
    add(b.humaneval, 1);
    add(b.mmmu, 0.4);
    add(b.tau, 1);
    let score = weight ? base / weight : 70;

    // Use-case keyword bumps
    const rationale = [];
    const bump = (bucket, label, delta) => {
      if (hits[bucket]) {
        score += delta;
        rationale.push(`${label}: ${delta > 0 ? "+" : ""}${delta.toFixed(0)}`);
      }
    };

    // Model-specific alignment
    const has = (s) => model.strengths.some((x) => x.includes(s));
    if (hits.coding) bump("coding", "coding focus", has("coding") || has("refactor") ? 6 : -2);
    if (hits.agent) bump("agent", "agentic workload", has("agent") || has("tool use") || has("long-horizon") ? 8 : -3);
    if (hits.reasoning) bump("reasoning", "deep reasoning", has("reasoning") || has("math") || has("research") ? 7 : -2);
    if (hits.multimodal) bump("multimodal", "multimodal input", model.modalities.some((x) => /vision|audio|video/i.test(x)) ? 5 : -5);
    if (hits.longContext) bump("longContext", "long context need", /1m|2m|200k/i.test(model.contextWindow) ? 5 : -3);
    if (hits.latency) bump("latency", "latency-sensitive", has("fast") || has("low-latency") || has("speed") ? 8 : -6);
    if (hits.cost) bump("cost", "cost-sensitive", has("cheap") || has("cost-efficient") ? 7 : -5);
    if (hits.privacy) bump("privacy", "privacy / self-host", has("open weights") || has("self-host") ? 9 : -8);
    if (hits.writing) bump("writing", "writing quality", has("writing") || model.brand === "Anthropic" ? 4 : 0);

    score = Math.max(5, Math.min(99, score));
    return { score: Math.round(score), rationale, hits };
  };

  const runUsecase = () => {
    const text = usecaseInput.value.trim();
    if (!text) {
      usecaseResult.innerHTML = `<p class="muted">Describe a use case above — the analyzer will rethink it against Opus 4.7.</p>`;
      return;
    }
    const other = MODELS.find((m) => m.id === usecaseChallenger.value);
    const a = scoreModelForUsecase(anchor, text);
    const b = scoreModelForUsecase(other, text);
    const winner = a.score >= b.score ? anchor : other;
    const loser = winner === anchor ? other : anchor;
    const margin = Math.abs(a.score - b.score);

    const verdictText =
      margin < 3
        ? `Too close to call — both ${winner.name} and ${loser.name} are within a few points. Prefer ${anchor.name} if you need stability anchored on Opus 4.7.`
        : margin < 10
        ? `${winner.name} edges ahead by ${margin} points on this use case.`
        : `${winner.name} is a clear fit for this use case — leading by ${margin} points.`;

    const buckets = Object.keys(a.hits);
    const detectedLine = buckets.length
      ? `Detected signals: <b>${buckets.join(", ")}</b>.`
      : `No strong keyword signals detected — scoring based on headline benchmarks only.`;

    usecaseResult.innerHTML = `
      <div class="verdict">
        <div class="side anchor">
          <h5>${anchor.name} <span class="muted">(anchor)</span></h5>
          <div class="score">${a.score}</div>
          <div class="muted">${a.rationale.join(" · ") || "benchmark baseline"}</div>
        </div>
        <div class="side">
          <h5>${other.name} <span class="muted">(${other.brand})</span></h5>
          <div class="score">${b.score}</div>
          <div class="muted">${b.rationale.join(" · ") || "benchmark baseline"}</div>
        </div>
      </div>
      <div class="verdict winner"><strong>Verdict:</strong> ${verdictText}</div>
      <p class="rationale">${detectedLine} The analyzer reweights each model's strengths against the words you used, then recomputes a score anchored on Opus 4.7's profile. Open either sub-page above for the full capability brief.</p>
    `;
  };

  document.getElementById("usecaseRun").addEventListener("click", runUsecase);
  document.getElementById("usecaseClear").addEventListener("click", () => {
    usecaseInput.value = "";
    usecaseResult.innerHTML = "";
  });
  usecaseInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) runUsecase();
  });

  // ---- Init ---------------------------------------------------------------
  rebuildModelSelect();
  renderDeck();
})();

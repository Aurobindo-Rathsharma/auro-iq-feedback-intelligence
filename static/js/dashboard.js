(() => {
  const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";
  const initialStatsEl = document.getElementById("initial-stats-data");
  const initialStats = initialStatsEl ? JSON.parse(initialStatsEl.textContent) : null;

  let pieChart = null;
  let barChart = null;
  let activeSentimentFilter = "";
  let searchTimeout = null;

  function showToast(message) {
    const toastEl = document.getElementById("actionToast");
    const toastBody = document.getElementById("actionToastBody");
    if (!toastEl || !toastBody || !window.bootstrap) return;
    toastBody.textContent = message;
    window.bootstrap.Toast.getOrCreateInstance(toastEl, { delay: 2600 }).show();
  }

  function statusPillHtml(sentiment) {
    let cls = "status-negative";
    if (sentiment === "Positive") cls = "status-positive";
    else if (sentiment === "Neutral") cls = "status-neutral";
    return `<span class="status-pill ${cls}"><span class="pill-dot"></span>${escapeHtml(sentiment)}</span>`;
  }

  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
  }

  function renderCharts(stats) {
    const counts = stats?.counts || { Positive: 0, Neutral: 0, Negative: 0 };
    const avgConf = stats?.avg_confidence_by_sentiment || { Positive: 0, Neutral: 0, Negative: 0 };

    if (window.Chart) {
      Chart.defaults.font.family = '"Inter", system-ui, -apple-system, sans-serif';
      Chart.defaults.color = "#64748b";
    }

    const pieCtx = document.getElementById("sentimentPieChart");
    if (pieCtx && window.Chart) {
      const pieData = [counts.Positive, counts.Neutral, counts.Negative];
      if (!pieChart) {
        pieChart = new Chart(pieCtx, {
          type: "doughnut",
          data: {
            labels: ["Positive", "Neutral", "Negative"],
            datasets: [
              {
                data: pieData,
                backgroundColor: ["#059669", "#d97706", "#dc2626"],
                borderWidth: 2,
                borderColor: "#ffffff",
                hoverOffset: 4,
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: "68%",
            plugins: {
              legend: {
                position: "bottom",
                labels: { boxWidth: 10, usePointStyle: true, padding: 16 },
              },
            },
          },
        });
      } else {
        pieChart.data.datasets[0].data = pieData;
        pieChart.update();
      }
    }

    const barCtx = document.getElementById("confidenceBarChart");
    if (barCtx && window.Chart) {
      const confData = [avgConf.Positive, avgConf.Neutral, avgConf.Negative];
      const volData = [counts.Positive, counts.Neutral, counts.Negative];
      if (!barChart) {
        barChart = new Chart(barCtx, {
          type: "bar",
          data: {
            labels: ["Positive", "Neutral", "Negative"],
            datasets: [
              {
                label: "Mean Confidence (%)",
                data: confData,
                backgroundColor: ["rgba(5,150,105,0.85)", "rgba(217,119,6,0.85)", "rgba(220,38,38,0.85)"],
                borderRadius: 5,
                barPercentage: 0.55,
                yAxisID: "y",
              },
              {
                label: "Review Volume",
                data: volData,
                backgroundColor: "rgba(30, 41, 59, 0.16)",
                borderColor: "rgba(30, 41, 59, 0.7)",
                borderWidth: 1,
                borderRadius: 5,
                barPercentage: 0.55,
                yAxisID: "y1",
              },
            ],
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
              legend: {
                position: "bottom",
                labels: { boxWidth: 10, usePointStyle: true, padding: 16 },
              },
            },
            scales: {
              x: { grid: { display: false } },
              y: {
                beginAtZero: true,
                max: 100,
                grid: { color: "#f1f5f9" },
                title: { display: true, text: "Confidence (%)" },
              },
              y1: {
                beginAtZero: true,
                position: "right",
                grid: { drawOnChartArea: false },
                ticks: { precision: 0 },
                title: { display: true, text: "Volume" },
              },
            },
          },
        });
      } else {
        barChart.data.datasets[0].data = confData;
        barChart.data.datasets[1].data = volData;
        barChart.update();
      }
    }
  }

  function updateKpis(stats) {
    document.getElementById("kpiTotal").textContent = stats.total_reviews;
    document.getElementById("kpiAvgConf").textContent = `${stats.avg_confidence_pct}%`;
    document.getElementById("kpiPositive").textContent = stats.counts.Positive;
    document.getElementById("kpiPositivePct").textContent = `${stats.percentages.Positive}%`;
    document.getElementById("kpiPositiveBar").style.width = `${stats.percentages.Positive}%`;

    document.getElementById("kpiNeutral").textContent = stats.counts.Neutral;
    document.getElementById("kpiNeutralPct").textContent = `${stats.percentages.Neutral}%`;
    document.getElementById("kpiNeutralBar").style.width = `${stats.percentages.Neutral}%`;

    document.getElementById("kpiNegative").textContent = stats.counts.Negative;
    document.getElementById("kpiNegativePct").textContent = `${stats.percentages.Negative}%`;
    document.getElementById("kpiNegativeBar").style.width = `${stats.percentages.Negative}%`;

    renderCharts(stats);
  }

  async function refreshStats() {
    const res = await fetch("/api/stats/");
    if (res.ok) {
      const stats = await res.json();
      updateKpis(stats);
    }
  }

  async function refreshHistory() {
    const q = document.getElementById("historySearch").value.trim();
    const params = new URLSearchParams();
    if (activeSentimentFilter) params.set("sentiment", activeSentimentFilter);
    if (q) params.set("q", q);
    params.set("limit", "100");

    const res = await fetch(`/api/history/?${params.toString()}`);
    if (!res.ok) return;
    const data = await res.json();
    const tbody = document.getElementById("historyTableBody");

    if (!data.results || data.results.length === 0) {
      tbody.innerHTML = `
        <tr>
          <td colspan="7" class="text-center text-secondary py-5">
            No matching feedback records found.
          </td>
        </tr>`;
      return;
    }

    tbody.innerHTML = data.results
      .map((row) => {
        const dt = row.created_at ? row.created_at.slice(0, 16).replace("T", " ") : "";
        const batchBadge = row.batch_name
          ? `<span class="batch-tag mt-1">${escapeHtml(row.batch_name)}</span>`
          : "";
        return `
          <tr data-record-id="${row.id}">
            <td>
              <div class="review-cell">${escapeHtml(row.review_text)}</div>
              ${batchBadge}
            </td>
            <td>${statusPillHtml(row.sentiment)}</td>
            <td>
              <div class="d-flex align-items-center gap-2">
                <div class="kpi-bar-track flex-grow-1" style="min-width: 56px;">
                  <div class="kpi-bar-fill bg-slate-bar" style="width: ${row.confidence_pct}%"></div>
                </div>
                <span class="fw-semibold tabular-nums small">${row.confidence_pct}%</span>
              </div>
            </td>
            <td class="small text-secondary tabular-nums">
              ${Number(row.probabilities.Positive).toFixed(2)} /
              ${Number(row.probabilities.Neutral).toFixed(2)} /
              ${Number(row.probabilities.Negative).toFixed(2)}
            </td>
            <td><span class="source-tag">${escapeHtml(String(row.source).toUpperCase())}</span></td>
            <td class="small text-secondary tabular-nums">${escapeHtml(dt)}</td>
            <td class="text-end text-nowrap">
              <button class="btn-icon-action draft-reply-btn me-1" data-id="${row.id}" data-text="${escapeHtml(row.review_text)}" data-sentiment="${escapeHtml(row.sentiment)}" title="Draft AI reply" aria-label="Draft AI reply">
                <i class="bi bi-reply"></i>
              </button>
              <button class="btn-icon-delete delete-record-btn" data-id="${row.id}" title="Remove record" aria-label="Remove record">
                <i class="bi bi-trash3"></i>
              </button>
            </td>
          </tr>`;
      })
      .join("");
  }

  function showSinglePrediction(data) {
    const box = document.getElementById("predictionResultBox");
    const badge = document.getElementById("resultBadge");
    let cls = "status-negative";
    if (data.sentiment === "Positive") cls = "status-positive";
    else if (data.sentiment === "Neutral") cls = "status-neutral";

    badge.className = `status-pill ${cls}`;
    badge.innerHTML = `<span class="pill-dot"></span>${escapeHtml(data.sentiment)}`;
    document.getElementById("resultConfidence").textContent = `${data.confidence_pct}%`;

    const posPct = Math.round(data.probabilities.Positive * 100);
    const neuPct = Math.round(data.probabilities.Neutral * 100);
    const negPct = Math.round(data.probabilities.Negative * 100);

    document.getElementById("probPosVal").textContent = `${posPct}%`;
    document.getElementById("probNeuVal").textContent = `${neuPct}%`;
    document.getElementById("probNegVal").textContent = `${negPct}%`;
    document.getElementById("probPosBar").style.width = `${posPct}%`;
    document.getElementById("probNeuBar").style.width = `${neuPct}%`;
    document.getElementById("probNegBar").style.width = `${negPct}%`;
    box.classList.remove("d-none");
  }

  // Single review submit + Ctrl/Cmd+Enter shortcut
  const singleForm = document.getElementById("singleReviewForm");
  const reviewInput = document.getElementById("reviewInput");
  reviewInput?.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      singleForm?.requestSubmit();
    }
  });

  singleForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errorEl = document.getElementById("singleErrorAlert");
    const spinner = document.getElementById("analyzeSpinner");
    const btn = document.getElementById("analyzeBtn");

    errorEl.classList.add("d-none");
    const reviewText = reviewInput.value.trim();
    if (!reviewText) {
      errorEl.textContent = "Please enter customer feedback before running classification.";
      errorEl.classList.remove("d-none");
      return;
    }

    spinner.classList.remove("d-none");
    btn.disabled = true;
    try {
      const res = await fetch("/api/predict/", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-CSRFToken": csrfToken,
        },
        body: JSON.stringify({ review_text: reviewText, source: "web", save: true }),
      });
      const data = await res.json();
      if (!res.ok) {
        errorEl.textContent = data.error || "Unable to classify review.";
        errorEl.classList.remove("d-none");
        return;
      }
      showSinglePrediction(data);
      showToast(`Classified as ${data.sentiment} (${data.confidence_pct}%)`);
      await Promise.all([refreshStats(), refreshHistory()]);
    } catch (err) {
      errorEl.textContent = "Network error while contacting prediction API.";
      errorEl.classList.remove("d-none");
    } finally {
      spinner.classList.add("d-none");
      btn.disabled = false;
    }
  });

  // Sample quick-fill buttons
  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      reviewInput.value = btn.dataset.text || "";
      document.getElementById("singleErrorAlert").classList.add("d-none");
      reviewInput.focus();
    });
  });

  // CSV Dropzone state & upload
  const csvForm = document.getElementById("csvUploadForm");
  const csvFileInput = document.getElementById("csvFileInput");
  const csvDropzone = document.getElementById("csvDropzone");
  const csvDropzoneTitle = document.getElementById("csvDropzoneTitle");
  const csvDropzoneMeta = document.getElementById("csvDropzoneMeta");

  function updateDropzoneLabel(file) {
    if (file) {
      const kb = (file.size / 1024).toFixed(1);
      csvDropzoneTitle.textContent = file.name;
      csvDropzoneMeta.textContent = `Ready to classify (${kb} KB)`;
    } else {
      csvDropzoneTitle.textContent = "Drop a CSV file here, or click to browse";
      csvDropzoneMeta.innerHTML = 'Auto-detects columns named <code>review_text</code>, <code>review</code>, <code>feedback</code>, <code>text</code>, or <code>comment</code>';
    }
  }

  csvFileInput?.addEventListener("change", () => {
    updateDropzoneLabel(csvFileInput.files?.[0] || null);
  });

  csvDropzone?.addEventListener("dragover", (e) => {
    e.preventDefault();
    csvDropzone.classList.add("is-dragover");
  });

  csvDropzone?.addEventListener("dragleave", () => {
    csvDropzone.classList.remove("is-dragover");
  });

  csvDropzone?.addEventListener("drop", (e) => {
    e.preventDefault();
    csvDropzone.classList.remove("is-dragover");
    if (e.dataTransfer?.files?.length) {
      csvFileInput.files = e.dataTransfer.files;
      updateDropzoneLabel(e.dataTransfer.files[0]);
    }
  });

  csvForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errorEl = document.getElementById("csvErrorAlert");
    const successEl = document.getElementById("csvSuccessAlert");
    const spinner = document.getElementById("csvSpinner");
    const btn = document.getElementById("csvSubmitBtn");

    errorEl.classList.add("d-none");
    successEl.classList.add("d-none");
    if (!csvFileInput.files || csvFileInput.files.length === 0) {
      errorEl.textContent = "Please select a CSV file first.";
      errorEl.classList.remove("d-none");
      return;
    }

    const formData = new FormData();
    formData.append("file", csvFileInput.files[0]);

    spinner.classList.remove("d-none");
    btn.disabled = true;
    try {
      const res = await fetch("/api/batch-predict/", {
        method: "POST",
        headers: { "X-CSRFToken": csrfToken },
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        errorEl.textContent = data.error || "CSV upload failed.";
        errorEl.classList.remove("d-none");
        return;
      }
      const b = data.breakdown;
      successEl.textContent = `Processed ${data.processed_count} rows from "${data.detected_column}" (Positive: ${b.Positive}, Neutral: ${b.Neutral}, Negative: ${b.Negative}).`;
      successEl.classList.remove("d-none");
      csvForm.reset();
      updateDropzoneLabel(null);
      showToast(`Batch saved: ${data.processed_count} reviews classified`);
      await Promise.all([refreshStats(), refreshHistory()]);
    } catch (err) {
      errorEl.textContent = "Network error during CSV upload.";
      errorEl.classList.remove("d-none");
    } finally {
      spinner.classList.add("d-none");
      btn.disabled = false;
    }
  });

  // Copy API cURL snippet
  const copyApiBtn = document.getElementById("copyApiBtn");
  copyApiBtn?.addEventListener("click", async () => {
    const snippet = document.getElementById("apiCurlSnippet")?.textContent || "";
    try {
      await navigator.clipboard.writeText(snippet.trim());
      copyApiBtn.innerHTML = '<i class="bi bi-check2 me-1"></i>Copied';
      showToast("cURL example copied to clipboard");
      setTimeout(() => {
        copyApiBtn.innerHTML = '<i class="bi bi-clipboard me-1"></i>Copy cURL';
      }, 1800);
    } catch {
      showToast("Select and copy the snippet manually");
    }
  });

  // History filters & search
  document.querySelectorAll("#historyFilterGroup button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#historyFilterGroup button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeSentimentFilter = btn.dataset.sentiment || "";
      refreshHistory();
    });
  });

  document.getElementById("historySearch")?.addEventListener("input", () => {
    clearTimeout(searchTimeout);
    searchTimeout = setTimeout(refreshHistory, 250);
  });

  // Delete record & Draft Reply delegation
  document.getElementById("historyTableBody")?.addEventListener("click", async (e) => {
    const draftBtn = e.target.closest(".draft-reply-btn");
    if (draftBtn) {
      const reviewText = draftBtn.dataset.text || "";
      const sentiment = draftBtn.dataset.sentiment || "";
      const replyTabBtn = document.getElementById("tab-reply-btn");
      if (replyTabBtn && window.bootstrap) {
        window.bootstrap.Tab.getOrCreateInstance(replyTabBtn).show();
      }
      const replyInput = document.getElementById("replyReviewInput");
      const replySent = document.getElementById("replySentimentSelect");
      if (replyInput) replyInput.value = reviewText;
      if (replySent) replySent.value = sentiment;
      document.getElementById("genaiSuiteCard")?.scrollIntoView({ behavior: "smooth", block: "start" });
      document.getElementById("replyGeneratorForm")?.requestSubmit();
      return;
    }

    const deleteBtn = e.target.closest(".delete-record-btn");
    if (!deleteBtn) return;
    const recordId = deleteBtn.dataset.id;
    const res = await fetch(`/api/history/${recordId}/`, {
      method: "DELETE",
      headers: { "X-CSRFToken": csrfToken },
    });
    if (res.ok) {
      showToast("Record removed from history");
      await Promise.all([refreshStats(), refreshHistory()]);
    }
  });

  // --- Generative AI Intelligence Suite ---

  // 1. AI Review Summarization
  document.getElementById("runSummaryBtn")?.addEventListener("click", async () => {
    const out = document.getElementById("summaryOutput");
    const sentiment = document.getElementById("summarySentimentSelect")?.value || "";
    out.innerHTML = '<div class="small text-secondary">Generating summary...</div>';
    const res = await fetch("/api/genai/summarize/", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken },
      body: JSON.stringify({ sentiment }),
    });
    const data = await res.json();
    const posThemes = (data.positive_themes || []).map((t) => `<span class="genai-theme-chip">+ ${escapeHtml(t)}</span>`).join(" ");
    const negThemes = (data.negative_themes || []).map((t) => `<span class="genai-theme-chip">- ${escapeHtml(t)}</span>`).join(" ");
    const quotes = (data.representative_quotes || [])
      .map(
        (q) => `
        <div class="genai-quote-card">
          <div class="d-flex justify-content-between align-items-center mb-1">
            ${statusPillHtml(q.sentiment)}
            <span class="small text-secondary tabular-nums">${q.confidence_pct}% confidence</span>
          </div>
          <div class="small text-dark">${escapeHtml(q.review_text)}</div>
        </div>`
      )
      .join("");

    out.innerHTML = `
      <div class="d-flex justify-content-between align-items-center mb-2">
        <span class="small fw-semibold text-dark">Executive Summary (${data.total_analyzed} reviews)</span>
        <span class="source-tag">${escapeHtml(data.engine || "")}</span>
      </div>
      <p class="small text-dark mb-3 lh-base">${escapeHtml(data.executive_summary || "")}</p>
      ${posThemes || negThemes ? `<div class="d-flex flex-wrap gap-1_5 mb-3">${posThemes}${negThemes}</div>` : ""}
      ${quotes ? `<div class="d-grid gap-2">${quotes}</div>` : ""}
    `;
  });

  // 2. AI Root Cause Analysis
  document.getElementById("runRootCausesBtn")?.addEventListener("click", async () => {
    const out = document.getElementById("rootCausesOutput");
    out.innerHTML = '<div class="small text-secondary">Analyzing negative review drivers...</div>';
    const res = await fetch("/api/genai/root-causes/");
    const data = await res.json();
    if (!data.root_causes || data.root_causes.length === 0) {
      out.innerHTML = `<div class="small text-secondary">${escapeHtml(data.summary || "No negative feedback found.")}</div>`;
      return;
    }
    const cards = data.root_causes
      .map((c) => {
        const sevCls = c.severity === "Critical" ? "priority-p1" : c.severity === "High" ? "priority-p2" : "priority-p3";
        const samples = (c.sample_reviews || []).map((s) => `<li class="small text-secondary">${escapeHtml(s)}</li>`).join("");
        return `
          <div class="genai-rec-card">
            <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-1">
              <div class="fw-semibold small text-dark">${escapeHtml(c.category)} <span class="text-secondary fw-normal">(${escapeHtml(c.department)})</span></div>
              <div class="d-flex align-items-center gap-2">
                <span class="priority-badge ${sevCls}">${escapeHtml(c.severity)}</span>
                <span class="small fw-semibold tabular-nums">${c.count} (${c.share_of_negative_pct}%)</span>
              </div>
            </div>
            <div class="small text-dark mb-1"><strong>Fix:</strong> ${escapeHtml(c.recommended_fix)}</div>
            ${samples ? `<ul class="mb-0 ps-3">${samples}</ul>` : ""}
          </div>`;
      })
      .join("");

    out.innerHTML = `
      <div class="d-flex justify-content-between align-items-center mb-2">
        <span class="small fw-semibold text-dark">${escapeHtml(data.summary || "")}</span>
        <span class="source-tag">${escapeHtml(data.engine || "")}</span>
      </div>
      <div class="d-grid gap-2">${cards}</div>
    `;
  });

  // 3. AI Response Generator
  document.getElementById("replyGeneratorForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const out = document.getElementById("replyOutput");
    const reviewText = document.getElementById("replyReviewInput")?.value.trim() || "";
    const sentiment = document.getElementById("replySentimentSelect")?.value || "";
    const tone = document.getElementById("replyToneSelect")?.value || "empathetic";

    out.classList.remove("d-none");
    if (!reviewText) {
      out.innerHTML = '<div class="small text-danger">Please enter a customer review or complaint first.</div>';
      return;
    }

    out.innerHTML = '<div class="small text-secondary">Drafting policy-grounded response...</div>';
    const res = await fetch("/api/genai/generate-reply/", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken },
      body: JSON.stringify({ review_text: reviewText, sentiment, tone }),
    });
    const data = await res.json();
    if (!res.ok) {
      out.innerHTML = `<div class="small text-danger">${escapeHtml(data.error || "Unable to generate reply.")}</div>`;
      return;
    }
    const policies = (data.applied_policies || [])
      .map((p) => `<span class="genai-theme-chip">${escapeHtml(p.doc_title)} · ${escapeHtml(p.section)}</span>`)
      .join(" ");

    out.innerHTML = `
      <div class="d-flex justify-content-between align-items-center mb-2">
        <div class="d-flex align-items-center gap-2">
          ${statusPillHtml(data.sentiment)}
          <span class="source-tag">${escapeHtml(data.tone.toUpperCase())}</span>
        </div>
        <button type="button" id="copyGeneratedReplyBtn" class="btn btn-sample">
          <i class="bi bi-clipboard me-1"></i>Copy Reply
        </button>
      </div>
      <div class="genai-quote-card small text-dark mb-2" id="generatedReplyText" style="white-space: pre-line;">${escapeHtml(data.reply_text)}</div>
      ${policies ? `<div class="d-flex flex-wrap align-items-center gap-1_5"><span class="small text-secondary">Policies applied:</span>${policies}</div>` : ""}
    `;
    document.getElementById("copyGeneratedReplyBtn")?.addEventListener("click", async () => {
      await navigator.clipboard.writeText(data.reply_text || "");
      showToast("Customer reply copied to clipboard");
    });
  });

  // 4. Conversational Analytics Assistant
  async function runAnalyticsAsk(question) {
    const out = document.getElementById("analyticsAskOutput");
    if (!question.trim()) {
      out.innerHTML = '<div class="small text-danger">Please enter a question.</div>';
      return;
    }
    out.innerHTML = '<div class="small text-secondary">Querying SQL analytics...</div>';
    const res = await fetch("/api/genai/ask/", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) {
      out.innerHTML = `<div class="small text-danger">${escapeHtml(data.error || "Query failed.")}</div>`;
      return;
    }
    const matches = (data.matched_reviews || [])
      .map((m) => `<div class="genai-quote-card small">${statusPillHtml(m.sentiment)} <span class="ms-1 text-dark">${escapeHtml(m.review_text)}</span></div>`)
      .join("");
    out.innerHTML = `
      <div class="d-flex justify-content-between align-items-center mb-2">
        <span class="small fw-semibold text-dark">Analytics Answer</span>
        <span class="source-tag">${escapeHtml(data.engine || "")}</span>
      </div>
      <p class="small text-dark mb-2 lh-base">${escapeHtml(data.answer || "")}</p>
      ${matches ? `<div class="d-grid gap-1_5 mt-2">${matches}</div>` : ""}
    `;
  }

  document.getElementById("analyticsAskForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    runAnalyticsAsk(document.getElementById("analyticsQuestionInput")?.value || "");
  });

  document.querySelectorAll(".ask-sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.dataset.q || "";
      document.getElementById("analyticsQuestionInput").value = q;
      runAnalyticsAsk(q);
    });
  });

  // 5. RAG-Based Knowledge Assistant
  async function runRagAsk(question) {
    const out = document.getElementById("ragOutput");
    if (!question.trim()) {
      out.innerHTML = '<div class="small text-danger">Please enter a policy question.</div>';
      return;
    }
    out.innerHTML = '<div class="small text-secondary">Retrieving policy documents...</div>';
    const res = await fetch("/api/genai/rag/", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    if (!res.ok) {
      out.innerHTML = `<div class="small text-danger">${escapeHtml(data.error || "RAG lookup failed.")}</div>`;
      return;
    }
    const cites = (data.citations || [])
      .map(
        (c) => `
        <div class="genai-citation-card">
          <div class="d-flex justify-content-between align-items-center mb-1">
            <span class="small fw-semibold text-dark">${escapeHtml(c.doc_title)} · ${escapeHtml(c.section)}</span>
            <span class="source-tag tabular-nums">Score ${Number(c.relevance_score).toFixed(2)}</span>
          </div>
          <div class="small text-secondary">${escapeHtml(c.excerpt)}</div>
        </div>`
      )
      .join("");
    out.innerHTML = `
      <div class="d-flex justify-content-between align-items-center mb-2">
        <span class="small fw-semibold text-dark">Grounded Policy Answer</span>
        <span class="source-tag">${escapeHtml(data.engine || "")}</span>
      </div>
      <p class="small text-dark mb-3 lh-base">${escapeHtml(data.answer || "")}</p>
      ${cites ? `<div class="small fw-semibold text-secondary mb-1">Retrieved Citations</div><div class="d-grid gap-2">${cites}</div>` : ""}
    `;
  }

  document.getElementById("ragAskForm")?.addEventListener("submit", (e) => {
    e.preventDefault();
    runRagAsk(document.getElementById("ragQuestionInput")?.value || "");
  });

  document.querySelectorAll(".rag-sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.dataset.q || "";
      document.getElementById("ragQuestionInput").value = q;
      runRagAsk(q);
    });
  });

  document.getElementById("addKnowledgeForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = document.getElementById("newDocTitle")?.value.trim() || "";
    const category = document.getElementById("newDocCategory")?.value.trim() || "Policy";
    const content = document.getElementById("newDocContent")?.value.trim() || "";
    const res = await fetch("/api/genai/knowledge-docs/", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken },
      body: JSON.stringify({ title, category, content }),
    });
    if (res.ok) {
      const doc = await res.json();
      const badges = document.getElementById("knowledgeDocBadges");
      if (badges) {
        badges.insertAdjacentHTML("beforeend", `<span class="batch-tag">${escapeHtml(doc.title)} · ${escapeHtml(doc.category)}</span>`);
      }
      e.target.reset();
      showToast(`Indexed policy document: ${doc.title}`);
    } else {
      showToast("Unable to index policy document (title may already exist)");
    }
  });

  // 6. AI Improvement Recommendations
  document.getElementById("runRecsBtn")?.addEventListener("click", async () => {
    const out = document.getElementById("recsOutput");
    out.innerHTML = '<div class="small text-secondary">Synthesizing business recommendations...</div>';
    const res = await fetch("/api/genai/recommendations/");
    const data = await res.json();
    const cards = (data.recommendations || [])
      .map((r) => {
        const cls = r.priority.startsWith("P1") ? "priority-p1" : r.priority.startsWith("P2") ? "priority-p2" : "priority-p3";
        return `
          <div class="genai-rec-card">
            <div class="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-1">
              <span class="fw-semibold small text-dark">${escapeHtml(r.title)}</span>
              <div class="d-flex align-items-center gap-2">
                <span class="source-tag">${escapeHtml(r.department)}</span>
                <span class="priority-badge ${cls}">${escapeHtml(r.priority)}</span>
              </div>
            </div>
            <div class="small text-secondary mb-1"><strong>Evidence:</strong> ${escapeHtml(r.evidence)}</div>
            <div class="small text-dark mb-1"><strong>Action:</strong> ${escapeHtml(r.action_plan)}</div>
            <div class="small text-secondary"><strong>Expected Impact:</strong> ${escapeHtml(r.expected_impact)}</div>
          </div>`;
      })
      .join("");

    out.innerHTML = `
      <div class="d-flex justify-content-between align-items-center mb-2">
        <span class="small fw-semibold text-dark">${escapeHtml(data.summary || "")}</span>
        <span class="source-tag">${escapeHtml(data.engine || "")}</span>
      </div>
      <div class="d-grid gap-2">${cards}</div>
    `;
  });

  if (initialStats) {
    renderCharts(initialStats);
  }
})();

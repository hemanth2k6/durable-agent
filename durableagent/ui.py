"""Minimal self-contained HTML UI for inspecting DurableAgent run timelines."""

from __future__ import annotations

UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DurableAgent — Run Timeline</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0f172a;
      --panel: #111c33;
      --card: #16233f;
      --border: #263659;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
      --purple: #a78bfa;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); display: flex; min-height: 100vh; }
    aside { width: 320px; border-right: 1px solid var(--border); background: var(--panel); padding: 16px; display: flex; flex-direction: column; gap: 12px; }
    main { flex: 1; padding: 24px; overflow-y: auto; }
    h1 { font-size: 18px; margin: 0; display: flex; align-items: center; justify-content: space-between; }
    h2 { font-size: 16px; margin: 0; }
    button { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer; }
    button:hover { border-color: var(--accent); }
    button.primary { background: #0369a1; border-color: #0284c7; }
    button.danger { background: #7f1d1d; border-color: #b91c1c; }
    button.success { background: #14532d; border-color: #16a34a; }
    .runs { display: flex; flex-direction: column; gap: 8px; overflow-y: auto; }
    .run-item { border: 1px solid var(--border); background: var(--card); border-radius: 8px; padding: 10px; cursor: pointer; }
    .run-item.active { border-color: var(--accent); }
    .row { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
    .muted { color: var(--muted); font-size: 12px; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; background: #1e293b; color: var(--text); }
    .status-completed { background: rgba(34,197,94,.2); color: #86efac; }
    .status-running, .status-pending { background: rgba(56,189,248,.2); color: #7dd3fc; }
    .status-waiting_approval { background: rgba(245,158,11,.2); color: #fcd34d; }
    .status-failed, .status-dead_letter, .status-budget_exceeded, .status-rejected { background: rgba(239,68,68,.2); color: #fca5a5; }
    .status-cancelled, .status-skipped { background: rgba(148,163,184,.2); color: #cbd5e1; }
    .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin: 16px 0; }
    .metric { border: 1px solid var(--border); background: var(--panel); border-radius: 8px; padding: 12px; }
    .metric .label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .metric .value { font-size: 20px; font-weight: 600; margin-top: 4px; }
    .timeline { display: flex; flex-direction: column; gap: 12px; border-left: 2px solid var(--border); margin-left: 12px; padding-left: 18px; }
    .step-card { border: 1px solid var(--border); background: var(--panel); border-radius: 8px; padding: 12px; position: relative; }
    .step-card::before { content: ""; position: absolute; left: -25px; top: 18px; width: 10px; height: 10px; border-radius: 50%; background: var(--accent); border: 2px solid var(--bg); }
    .step-card.type-tool::before { background: var(--purple); }
    .type-pill { font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 4px; background: rgba(56,189,248,.15); color: #7dd3fc; }
    .type-pill.tool { background: rgba(167,139,250,.15); color: #ddd6fe; }
    details { margin-top: 8px; border-top: 1px solid var(--border); padding-top: 8px; }
    summary { cursor: pointer; font-size: 12px; color: var(--accent); }
    pre { background: #091020; border: 1px solid var(--border); border-radius: 6px; padding: 10px; overflow-x: auto; font-size: 12px; margin: 6px 0 0; }
    .actions { display: flex; gap: 8px; flex-wrap: wrap; }
    .banner { margin-top: 12px; padding: 10px 12px; border-radius: 6px; border: 1px solid var(--border); background: var(--card); font-size: 13px; }
    .empty { color: var(--muted); padding: 48px 0; text-align: center; }
  </style>
</head>
<body>
  <aside>
    <h1>
      <span>DurableAgent</span>
      <button id="refreshBtn" type="button">Refresh</button>
    </h1>
    <div class="muted">Run Timeline · SSE · Replay · Cost &amp; Latency</div>
    <div id="runsList" class="runs"></div>
  </aside>
  <main id="mainPanel">
    <div class="empty">Select a run from the sidebar to inspect its timeline, step inputs/outputs, cost, and latency.</div>
  </main>

  <script>
    const TERMINAL = new Set(["completed", "failed", "cancelled", "budget_exceeded", "dead_letter"]);
    let selectedRunId = null;
    let eventSource = null;
    let streaming = false;
    let notice = null;

    function el(tag, attrs = {}, children = []) {
      const node = document.createElement(tag);
      for (const [k, v] of Object.entries(attrs)) {
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = v;
        else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, v);
      }
      for (const child of children) {
        if (child !== null && child !== undefined) node.appendChild(child);
      }
      return node;
    }

    function fmtUsd(val) {
      const num = Number(val || 0);
      return "$" + (num < 0.01 && num > 0 ? num.toFixed(6) : num.toFixed(4));
    }

    function fmtMs(ms) {
      if (ms === null || ms === undefined) return "—";
      return ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Number(ms).toFixed(1) + " ms";
    }

    function badge(status) {
      return el("span", { class: "badge status-" + status, text: status });
    }

    function stopStream() {
      if (eventSource) {
        eventSource.close();
        eventSource = null;
      }
      streaming = false;
    }

    async function loadRuns() {
      const resp = await fetch("/runs?limit=50");
      const runs = await resp.json();
      const container = document.getElementById("runsList");
      container.replaceChildren();
      if (!runs.length) {
        container.appendChild(el("div", { class: "muted", text: "No runs yet." }));
        return;
      }
      for (const run of runs) {
        const usage = run.budget_used || {};
        const item = el("div", {
          class: "run-item" + (run.id === selectedRunId ? " active" : ""),
          onclick: () => selectRun(run.id),
        }, [
          el("div", { class: "row" }, [
            el("span", { class: "mono", text: run.id.slice(0, 8) }),
            badge(run.status),
          ]),
          el("div", {
            class: "muted",
            text: `steps ${usage.steps ?? 0} · tokens ${usage.tokens ?? 0} · ${fmtUsd(usage.cost_usd)} · ${Number(usage.elapsed_seconds ?? 0).toFixed(2)}s`,
          }),
        ]);
        container.appendChild(item);
      }
      if (!selectedRunId && runs.length) {
        selectRun(runs[0].id);
      }
    }

    async function selectRun(runId) {
      if (selectedRunId !== runId) {
        stopStream();
        notice = null;
      }
      selectedRunId = runId;
      const resp = await fetch("/runs/" + runId);
      if (!resp.ok) return;
      const run = await resp.json();
      renderRun(run);
      loadRunsQuietHighlight();
    }

    function loadRunsQuietHighlight() {
      document.querySelectorAll(".run-item").forEach((node) => {
        const idText = node.querySelector(".mono")?.textContent || "";
        node.classList.toggle("active", selectedRunId && selectedRunId.startsWith(idText));
      });
    }

    function startStream(runId) {
      stopStream();
      streaming = true;
      eventSource = new EventSource(`/runs/${runId}/events`);
      const refresh = () => selectRun(runId);
      eventSource.addEventListener("run.status", refresh);
      eventSource.addEventListener("step.updated", refresh);
      eventSource.addEventListener("run.done", () => {
        stopStream();
        refresh();
        loadRuns();
      });
      eventSource.onerror = () => {
        stopStream();
        refresh();
      };
    }

    async function postAction(path, body = null) {
      const opts = { method: "POST" };
      if (body !== null) {
        opts.headers = { "Content-Type": "application/json" };
        opts.body = JSON.stringify(body);
      }
      const resp = await fetch(path, opts);
      const data = await resp.json();
      if (!resp.ok) {
        notice = data.detail || "Action failed";
      }
      return { ok: resp.ok, data };
    }

    function renderRun(run) {
      const main = document.getElementById("mainPanel");
      main.replaceChildren();
      const usage = run.budget_used || {};
      const actions = el("div", { class: "actions" });

      if (!TERMINAL.has(run.status)) {
        actions.appendChild(el("button", {
          class: streaming ? "primary" : "",
          text: streaming ? "Stop SSE" : "Live Stream (SSE)",
          onclick: () => {
            if (streaming) { stopStream(); renderRun(run); }
            else { startStream(run.id); renderRun(run); }
          },
        }));
      }

      if (run.status === "waiting_approval") {
        actions.appendChild(el("button", {
          class: "success",
          text: "Approve",
          onclick: async () => {
            const res = await postAction(`/runs/${run.id}/approve`, { actor: "ui-user" });
            if (res.ok) { notice = "Step approved and run re-enqueued."; renderRun(res.data); loadRuns(); }
            else renderRun(run);
          },
        }));
        actions.appendChild(el("button", {
          class: "danger",
          text: "Reject",
          onclick: async () => {
            const res = await postAction(`/runs/${run.id}/reject`, { actor: "ui-user", note: "Rejected in UI" });
            if (res.ok) { notice = "Step rejected and run re-enqueued."; renderRun(res.data); loadRuns(); }
            else renderRun(run);
          },
        }));
      }

      if (TERMINAL.has(run.status)) {
        actions.appendChild(el("button", {
          class: "primary",
          text: "Replay Run",
          onclick: async () => {
            const res = await postAction(`/runs/${run.id}/replay`, { execute_readonly_tools: false });
            if (res.ok) {
              notice = `Replay created: status match=${res.data.matched_status}, output match=${res.data.matched_output}, diffs=${res.data.step_diffs.length}`;
              selectedRunId = res.data.replay_run.id;
              renderRun(res.data.replay_run);
              loadRuns();
            } else renderRun(run);
          },
        }));
      } else {
        actions.appendChild(el("button", {
          class: "danger",
          text: "Cancel",
          onclick: async () => {
            const res = await postAction(`/runs/${run.id}/cancel`);
            if (res.ok) { renderRun(res.data); loadRuns(); }
            else renderRun(run);
          },
        }));
      }

      main.appendChild(el("div", { class: "row" }, [
        el("div", {}, [
          el("div", { class: "row" }, [
            el("h2", { class: "mono", text: run.id }),
            badge(run.status),
          ]),
          el("div", {
            class: "muted mono",
            text: `trace_id: ${run.trace_id || "—"} · takeovers: ${run.lease_takeovers ?? 0}` +
              (run.replayed_from_run_id ? ` · replayed_from: ${run.replayed_from_run_id}` : ""),
          }),
        ]),
        actions,
      ]));

      if (notice) main.appendChild(el("div", { class: "banner", text: notice }));
      if (run.error) main.appendChild(el("div", { class: "banner", text: "Error: " + run.error }));

      main.appendChild(el("div", { class: "metrics-grid" }, [
        el("div", { class: "metric" }, [el("div", { class: "label", text: "Steps" }), el("div", { class: "value", text: String(usage.steps ?? run.steps.length) })]),
        el("div", { class: "metric" }, [el("div", { class: "label", text: "Tokens" }), el("div", { class: "value", text: String(usage.tokens ?? 0) })]),
        el("div", { class: "metric" }, [el("div", { class: "label", text: "Cost" }), el("div", { class: "value", text: fmtUsd(usage.cost_usd) })]),
        el("div", { class: "metric" }, [el("div", { class: "label", text: "Latency" }), el("div", { class: "value", text: Number(usage.elapsed_seconds ?? 0).toFixed(2) + " s" })]),
      ]));

      if (!run.steps || !run.steps.length) {
        main.appendChild(el("div", { class: "empty", text: "No steps recorded yet." }));
        return;
      }

      const timeline = el("div", { class: "timeline" });
      for (const step of run.steps) {
        const label = step.type === "tool" ? (step.input?.name || "tool") : (step.input?.model || "llm");
        const metaParts = [
          `attempt ${step.attempt}`,
          `latency ${fmtMs(step.latency_ms)}`,
        ];
        if (step.cost_usd !== null && step.cost_usd !== undefined) metaParts.push(`cost ${fmtUsd(step.cost_usd)}`);
        if (step.output?.usage?.total_tokens !== undefined) metaParts.push(`tokens ${step.output.usage.total_tokens}`);
        if (step.span_id) metaParts.push(`span ${step.span_id}`);
        if (step.approval_status) metaParts.push(`approval ${step.approval_status}`);

        const card = el("div", { class: "step-card type-" + step.type }, [
          el("div", { class: "row" }, [
            el("div", { class: "row" }, [
              el("span", { class: "mono muted", text: "#" + step.seq }),
              el("span", { class: "type-pill " + step.type, text: step.type.toUpperCase() }),
              el("strong", { class: "mono", text: label }),
              badge(step.status),
            ]),
            el("span", { class: "muted mono", text: metaParts.join(" · ") }),
          ]),
          el("details", { open: "" }, [
            el("summary", { text: "Input" }),
            el("pre", { text: JSON.stringify(step.input, null, 2) }),
          ]),
          el("details", { open: "" }, [
            el("summary", { text: "Output" }),
            el("pre", { text: JSON.stringify(step.output, null, 2) }),
          ]),
        ]);
        timeline.appendChild(card);
      }
      main.appendChild(timeline);
    }

    document.getElementById("refreshBtn").addEventListener("click", () => {
      loadRuns();
      if (selectedRunId) selectRun(selectedRunId);
    });
    loadRuns();
  </script>
</body>
</html>
"""

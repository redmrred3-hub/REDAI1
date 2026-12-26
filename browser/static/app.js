const state = {
  activeMeshPath: null,
  attachedImagePath: null,
  i23dImageFile: null,
  i23dPreviewUrl: null,
  viewports: {},
  outputTab: "summary",
};

function showAlert(msg) {
  const el = document.getElementById("alertBanner");
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("hidden");
  setTimeout(() => el.classList.add("hidden"), 7000);
}

async function api(url, opts = {}) {
  const resp = await fetch(url, opts);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail = typeof data.detail === "object" ? (data.detail.error || JSON.stringify(data.detail)) : (data.detail || resp.statusText);
    showAlert(`Error: ${detail}`);
    throw new Error(detail);
  }
  return data;
}

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function switchSection(sectionId) {
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.section === sectionId);
  });
  document.querySelectorAll(".panel").forEach((p) => {
    p.classList.toggle("active", p.id === `sec-${sectionId}`);
  });
  document.querySelectorAll(".feature-card").forEach((fc) => {
    fc.classList.toggle("active", fc.dataset.featureTarget === sectionId || (sectionId === "dashboard" && fc.dataset.featureTarget === "text3d"));
  });
  Object.values(state.viewports).forEach((v) => v.render());
}

function setActiveMesh(meshPath) {
  if (!meshPath) return;
  state.activeMeshPath = meshPath;
  const matInput = document.getElementById("matMeshPath");
  if (matInput) matInput.value = meshPath;

  const emptyEl = document.getElementById("dashViewportEmpty");
  if (emptyEl) emptyEl.classList.add("hidden");
  const blMeshInfo = document.getElementById("blTransferMeshInfo");
  if (blMeshInfo) blMeshInfo.textContent = `Active Mesh: ${meshPath.split(/[\\/]/).pop()}`;

  const dlUrl = `/api/files/download?path=${encodeURIComponent(meshPath)}`;
  for (const id of ["btnDashDownload", "t23dDownload", "mainPreviewDownload"]) {
    const a = document.getElementById(id);
    if (a) {
      a.href = dlUrl;
      a.classList.remove("hidden");
    }
  }
  if (meshPath.toLowerCase().endsWith(".glb")) {
    Object.values(state.viewports).forEach((vp) => vp.loadGLB(dlUrl).then((stats) => {
      const name = meshPath.split(/[\\/]/).pop();
      document.getElementById("dashMeshStats").textContent = `${name} • ${stats.vertices} verts / ${stats.triangles} tris`;
      document.getElementById("t23dStats").textContent = `${name} • ${stats.vertices} verts / ${stats.triangles} tris`;
      document.getElementById("mainPreviewInfo").textContent = `Loaded ${meshPath} (${stats.vertices} verts, ${stats.triangles} tris)`;
    }).catch(() => {}));
  }
}

function setOutputTab(mode) {
  state.outputTab = mode;
  document.getElementById("btnOutSummary").classList.toggle("active", mode === "summary");
  document.getElementById("btnOutJson").classList.toggle("active", mode === "json");
  const hasOutput = !document.getElementById("outEmptyState").classList.contains("hidden");
  if (hasOutput) return;
  document.getElementById("outSummaryView").classList.toggle("hidden", mode !== "summary");
  document.getElementById("cmdPlanBox").classList.toggle("hidden", mode !== "json");
}

function renderExecutionOutput(res) {
  document.getElementById("outEmptyState").classList.add("hidden");
  document.getElementById("cmdPlanBox").textContent = JSON.stringify(res, null, 2);

  const replyEl = document.getElementById("assistantReplyBox");
  const plan = res.plan || res;
  replyEl.textContent = res.assistant_reply || (res.message || `Analyzed '${plan.task_type || "command"}': ${plan.selected_model || "ready"}`);

  const stepsEl = document.getElementById("executionStepsBox");
  const steps = plan.execution_plan || [];
  stepsEl.innerHTML = steps.map((s) =>
    `<div class="step-row"><span>${escapeHtml(s.stage)}</span><span class="badge-ok">executed</span></div>`
  ).join("");

  const thumb = document.getElementById("assistantRefThumb");
  const refPath = (res.generation && res.generation.reference_image) || (plan.resolved_inputs && plan.resolved_inputs.image_path);
  if (refPath) {
    thumb.src = `/api/files/download?path=${encodeURIComponent(refPath)}`;
    thumb.classList.remove("hidden");
  } else {
    thumb.classList.add("hidden");
  }

  if (Array.isArray(res.suggestions) && res.suggestions.length) {
    const sugWrap = document.getElementById("cmdSuggestions");
    sugWrap.innerHTML = res.suggestions.map((s) => `<button class="chip-btn" type="button" data-prompt="${escapeHtml(s)}">${escapeHtml(s)}</button>`).join("");
    sugWrap.querySelectorAll(".chip-btn").forEach((b) => {
      b.onclick = () => { document.getElementById("cmdInput").value = b.dataset.prompt; };
    });
  }

  setOutputTab(state.outputTab);
}

async function refreshHealth() {
  const h = await api("/api/health");
  const env = String(h.environment || "local").toUpperCase();
  const gpuName = h.hardware.gpu.primary_gpu || "CPU Only";
  const vramFree = h.hardware.gpu.free_vram_gb || 0;
  const vramTotal = h.hardware.gpu.total_vram_gb || 0;
  const vramUsed = h.hardware.gpu.used_vram_gb !== undefined ? h.hardware.gpu.used_vram_gb : Math.max(0, +(vramTotal - vramFree).toFixed(2));

  document.getElementById("envBadge").textContent = `ENV: ${env}`;
  document.getElementById("blenderBadge").textContent = `BLENDER 5.1: ${h.blender.bridge_connected ? "LIVE" : (h.blender.blender_detected ? "DETECTED" : "OFFLINE")}`;
  document.getElementById("sideGpuMeta").textContent = `GPU: ${gpuName}`;
  document.getElementById("sideVramMeta").textContent = vramTotal
    ? `VRAM Used: ${vramUsed}/${vramTotal} GB`
    : `RAM Used: ${h.hardware.memory.ram_used_gb}/${h.hardware.memory.ram_total_gb} GB`;
  document.getElementById("sideBlenderMeta").textContent = `Blender: ${h.blender.bridge_connected ? "Live" : (h.blender.blender_detected ? "5.1 Ready" : "Offline")} • UE 5.8`;

  const blDot = document.getElementById("pillBlenderDot");
  blDot.className = `status-dot ${h.blender.bridge_connected ? "green" : (h.blender.blender_detected ? "amber" : "red")}`;
  const blLiveDot = document.getElementById("blLiveDot");
  const blLiveText = document.getElementById("blLiveText");
  if (blLiveDot && blLiveText) {
    blLiveDot.className = `status-dot ${h.blender.bridge_connected ? "green" : (h.blender.blender_detected ? "amber" : "red")}`;
    blLiveText.textContent = h.blender.bridge_connected
      ? `Live Blender ${h.blender.detected_version || "5.1"} (${h.blender.host}:${h.blender.port})`
      : (h.blender.blender_detected ? `Blender Detected (start bridge on ${h.blender.port})` : `${h.blender.host}:${h.blender.port} Offline`);
  }

  const d = await api("/api/diagnostics").catch(() => null);
  if (d) {
    const hyReady = Boolean(d.shape_checkpoint_exists && h.hardware.gpu.cuda_available);
    document.getElementById("pillHunyuanDot").className = `status-dot ${hyReady ? "green" : (d.shape_checkpoint_exists ? "amber" : "red")}`;
  }

  const gpuGrid = document.getElementById("gpuVisualGrid");
  if (gpuGrid) {
    const dev0 = (h.hardware.gpu.devices || [])[0] || {};
    const allocGb = dev0.allocated_gb !== undefined ? dev0.allocated_gb : 0;
    const resGb = dev0.reserved_gb !== undefined ? dev0.reserved_gb : 0;
    const tiles = [
      ["Primary GPU", gpuName],
      ["CUDA Active", String(h.hardware.gpu.cuda_available)],
      ["VRAM Used / Total", `${vramUsed} / ${vramTotal} GB`],
      ["VRAM Available (Free)", `${vramFree} GB`],
      ["PyTorch Alloc / Reserved", `${allocGb} / ${resGb} GB`],
      ["RAM Used / Total", `${h.hardware.memory.ram_used_gb} / ${h.hardware.memory.ram_total_gb} GB`],
      ["Workspace Disk", `${h.hardware.disk.workspace_used_gb} GB`],
      ["Blender 5.1", h.blender.bridge_connected ? "LIVE" : (h.blender.blender_detected ? "Detected" : "Offline")],
    ];
    gpuGrid.innerHTML = tiles.map(([k, v]) => `<div class="stat-tile"><span class="muted">${escapeHtml(k)}</span><strong>${escapeHtml(v)}</strong></div>`).join("");
  }
  document.getElementById("blenderStatusBox").textContent = JSON.stringify(h.blender, null, 2);
}

async function refreshLibrary() {
  const q = document.getElementById("libSearch").value || "";
  const srcFilterEl = document.getElementById("libFilter");
  const srcType = srcFilterEl ? srcFilterEl.value : "";
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  if (srcType) params.set("source_type", srcType);
  const data = await api(`/api/library?${params.toString()}`);

  const countEl = document.getElementById("libCountPill");
  if (countEl) countEl.textContent = `${data.assets.length} asset${data.assets.length === 1 ? "" : "s"}`;

  const grid = document.getElementById("libraryGrid");
  if (!data.assets.length) {
    grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1;min-height:180px;"><div class="empty-title">No matching assets</div><div class="empty-sub">Generate a 3D model or clear the search filter.</div></div>`;
    return;
  }

  grid.innerHTML = data.assets.map((a) => {
    const meta = a.metadata || {};
    const geo = meta.geometry || {};
    const faces = geo.faces !== undefined ? `${geo.faces} faces` : "-";
    const kb = meta.size_bytes ? `${(meta.size_bytes / 1024).toFixed(1)} KB` : "-";
    const dt = String(a.created_at || "").slice(0, 16).replace("T", " ");
    const tag = a.source_type === "image_to_3d" ? "Image-to-3D" : "3D Maker";
    const thumbHtml = a.preview_path
      ? `<img src="/api/files/download?path=${encodeURIComponent(a.preview_path)}" alt="${escapeHtml(a.name)}" />`
      : `<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M12 2.5L20.5 7.4V16.6L12 21.5L3.5 16.6V7.4L12 2.5Z"/><path d="M12 21.5V12M12 12L20.5 7.4M12 12L3.5 7.4"/></svg>`;

    return `
      <div class="lib-card">
        <div style="display:flex;flex-direction:column;gap:7px;">
          <div class="lib-thumb-wrap">${thumbHtml}</div>
          <div class="lib-head">
            <div class="lib-title" title="${escapeHtml(a.name)}">${escapeHtml(a.name)}</div>
            <span class="lib-badge">${escapeHtml(tag)}</span>
          </div>
          <div class="lib-prompt">${escapeHtml(a.prompt || "Generated 3D Asset")}</div>
          <div class="lib-meta">${escapeHtml(faces)} • ${escapeHtml(kb)} • ${escapeHtml(dt)}</div>
        </div>
        <div class="lib-actions">
          <div class="row-actions" style="gap:5px;">
            <button type="button" class="btn-outline" data-preview-path="${escapeHtml(a.mesh_path)}" style="padding:5px 9px;font-size:0.73rem;">Preview</button>
            <a class="btn-secondary" href="/api/files/download?path=${encodeURIComponent(a.mesh_path)}" target="_blank" style="padding:5px 9px;font-size:0.73rem;">GLB</a>
          </div>
          <button type="button" class="btn-danger-sm" data-delete-id="${escapeHtml(a.asset_id)}" data-asset-name="${escapeHtml(a.name)}">Delete</button>
        </div>
      </div>
    `;
  }).join("");

  grid.querySelectorAll("[data-preview-path]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setActiveMesh(btn.getAttribute("data-preview-path"));
      switchSection("dashboard");
    });
  });

  grid.querySelectorAll("[data-delete-id]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!btn.classList.contains("confirming")) {
        btn.classList.add("confirming");
        btn.textContent = "Confirm?";
        setTimeout(() => {
          if (btn.isConnected) {
            btn.classList.remove("confirming");
            btn.textContent = "Delete";
          }
        }, 3000);
        return;
      }
      const assetId = btn.getAttribute("data-delete-id");
      const assetName = btn.getAttribute("data-asset-name");
      await api(`/api/library/${encodeURIComponent(assetId)}`, { method: "DELETE" });
      showAlert(`Deleted ${assetName} from library.`);
      await refreshLibrary();
    });
  });
}

async function refreshPresetsAndLogs() {
  const mats = await api("/api/materials/presets");
  const sel = document.getElementById("matPreset");
  sel.innerHTML = Object.keys(mats.presets).map((p) => `<option value="${p}">${p}</option>`).join("");
  document.getElementById("paintStatusBox").textContent = JSON.stringify(mats, null, 2);

  const logs = await api("/api/logs?limit=120");
  const logsBox = document.getElementById("logsVisualBox");
  if (logsBox) {
    logsBox.innerHTML = (logs.logs || []).slice().reverse().map((l) =>
      `<div>[${escapeHtml(String(l.timestamp || "").slice(0, 19))}] <strong>${escapeHtml(l.level)}</strong> ${escapeHtml(l.logger)}: ${escapeHtml(l.message)}</div>`
    ).join("") || "No logs yet.";
  }

  const cfg = await api("/api/settings");
  document.getElementById("setSteps").value = cfg.generation?.default_steps ?? 25;
  document.getElementById("setGuidance").value = cfg.generation?.default_guidance ?? 5.0;
  document.getElementById("setOctree").value = String(cfg.generation?.default_octree_resolution ?? 256);
  document.getElementById("setFaces").value = cfg.geometry?.target_max_faces ?? 100000;
  document.getElementById("setBlenderExe").value = cfg.blender?.executable_path ?? "";
}

async function waitForQueuedTask(res, onProgress) {
  if (!res || !res.queued || !res.task || !res.task.task_id) {
    return res;
  }
  const taskId = res.task.task_id;
  const started = Date.now();
  while (true) {
    await new Promise((r) => setTimeout(r, 1400));
    const detail = await api(`/api/tasks/${encodeURIComponent(taskId)}`);
    const elapsedSec = ((Date.now() - started) / 1000).toFixed(1);
    if (onProgress) onProgress(detail, elapsedSec);
    if (detail.status === "completed") {
      return detail.result || {};
    }
    if (detail.status === "failed" || detail.status === "cancelled") {
      const errMsg = detail.error || "Task failed";
      showAlert(`Error: ${errMsg}`);
      throw new Error(errMsg);
    }
  }
}

function showDashboardProgress(detail, elapsedSec) {
  document.getElementById("outEmptyState").classList.add("hidden");
  document.getElementById("outSummaryView").classList.remove("hidden");
  document.getElementById("cmdPlanBox").classList.add("hidden");
  const pct = Math.round(Number(detail.progress || 0));
  document.getElementById("assistantReplyBox").textContent =
    `Running ${detail.description || detail.task_type}...\nProgress: ${pct}% (${detail.stage || "running"}) • ${elapsedSec}s elapsed`;
  document.getElementById("executionStepsBox").innerHTML =
    `<div class="step-row"><span>${escapeHtml(detail.stage || "running")}</span><span class="badge-ok">${pct}%</span></div>`;
}

async function runDashboardCommand() {
  const mode = document.getElementById("cmdModeSelect").value;
  const prompt = document.getElementById("cmdInput").value.trim();

  if (mode === "text3d") {
    const queued = await api("/api/generate/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: prompt || "Create a futuristic military vehicle", allow_procedural_fallback: true, async_mode: true }),
    });
    const res = await waitForQueuedTask(queued, showDashboardProgress);
    renderExecutionOutput({ plan: { task_type: "text_to_3d", selected_model: res.engine, execution_plan: [{ stage: "text_to_3d" }] }, generation: res, assistant_reply: res.message });
    setActiveMesh(res.glb_path || res.mesh_path);
    refreshLibrary();
    return;
  }

  const effPrompt = mode === "inspect" ? (prompt || "Inspect active mesh topology and UVs")
    : mode === "blender" ? (prompt.includes("blender") ? prompt : `Open Blender and ${prompt || "inspect scene"}`)
    : prompt;

  const queued = await api("/api/assistant/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: effPrompt,
      image_path: state.attachedImagePath,
      mesh_path: state.activeMeshPath,
      allow_procedural_fallback: true,
      async_mode: true,
    }),
  });
  const res = await waitForQueuedTask(queued, showDashboardProgress);
  renderExecutionOutput(res);
  const outMesh = res.active_mesh_path || (res.generation && (res.generation.glb_path || res.generation.mesh_path)) || (res.geometry && res.geometry.mesh_path) || (res.texture && res.texture.glb_path);
  if (outMesh) setActiveMesh(outMesh);
  refreshLibrary();
}

window.addEventListener("DOMContentLoaded", () => {
  state.viewports.dash = new RedAIViewport(document.getElementById("dashCanvas"));
  state.viewports.t23d = new RedAIViewport(document.getElementById("t23dCanvas"));
  state.viewports.i23d = new RedAIViewport(document.getElementById("i23dCanvas"));
  state.viewports.main = new RedAIViewport(document.getElementById("mainPreviewCanvas"));

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.section));
  });

  document.querySelectorAll(".feature-card").forEach((card) => {
    card.addEventListener("click", () => switchSection(card.dataset.featureTarget));
  });

  document.getElementById("btnOutSummary").onclick = () => setOutputTab("summary");
  document.getElementById("btnOutJson").onclick = () => setOutputTab("json");

  document.querySelectorAll("#cmdSuggestions .chip-btn").forEach((b) => {
    b.onclick = () => { document.getElementById("cmdInput").value = b.dataset.prompt; };
  });

  async function attachDashboardImageFile(file) {
    if (!file) return;
    const ext = (file.name && file.name.includes(".")) ? "" : ".png";
    const safeFile = ext ? new File([file], `pasted_${Date.now()}${ext}`, { type: file.type || "image/png" }) : file;
    const fd = new FormData();
    fd.append("file", safeFile);
    const uploaded = await api("/api/assets/upload-image", { method: "POST", body: fd });
    state.attachedImagePath = uploaded.image_path;
    document.getElementById("cmdAttachName").textContent = uploaded.filename;
    const thumb = document.getElementById("cmdAttachThumb");
    if (thumb) thumb.src = `/api/files/download?path=${encodeURIComponent(uploaded.image_path)}`;
    document.getElementById("cmdAttachChip").classList.remove("hidden");
  }

  function setImage3DFile(file) {
    if (!file) return;
    const ext = (file.name && file.name.includes(".")) ? "" : ".png";
    const safeFile = ext ? new File([file], `pasted_${Date.now()}${ext}`, { type: file.type || "image/png" }) : file;
    state.i23dImageFile = safeFile;
    if (state.i23dPreviewUrl) URL.revokeObjectURL(state.i23dPreviewUrl);
    state.i23dPreviewUrl = URL.createObjectURL(safeFile);
    const prevImg = document.getElementById("i23dPreviewImg");
    prevImg.src = state.i23dPreviewUrl;
    prevImg.classList.remove("hidden");
    document.getElementById("i23dDropPrompt").classList.add("hidden");
    document.getElementById("btnI23dClear").classList.remove("hidden");
  }

  function clearImage3DFile() {
    state.i23dImageFile = null;
    if (state.i23dPreviewUrl) {
      URL.revokeObjectURL(state.i23dPreviewUrl);
      state.i23dPreviewUrl = null;
    }
    document.getElementById("i23dFile").value = "";
    document.getElementById("i23dPreviewImg").classList.add("hidden");
    document.getElementById("i23dDropPrompt").classList.remove("hidden");
    document.getElementById("btnI23dClear").classList.add("hidden");
  }

  async function readClipboardImage(onImageFile) {
    if (!navigator.clipboard || !navigator.clipboard.read) {
      showAlert("Browser blocked direct clipboard button — press Ctrl+V to paste image.");
      return;
    }
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const imgType = item.types.find((t) => t.startsWith("image/"));
        if (imgType) {
          const blob = await item.getType(imgType);
          const ext = imgType.split("/")[1] || "png";
          await onImageFile(new File([blob], `clipboard_${Date.now()}.${ext}`, { type: imgType }));
          return;
        }
      }
      showAlert("No image found in clipboard. Copy an image first or press Ctrl+V.");
    } catch (_err) {
      showAlert("Clipboard permission needed — click the box and press Ctrl+V to paste.");
    }
  }

  document.getElementById("btnCmdAttachImg").onclick = () => document.getElementById("cmdImageInput").click();
  document.getElementById("btnCmdPasteImg").onclick = () => readClipboardImage(attachDashboardImageFile);
  document.getElementById("cmdImageInput").onchange = async (e) => {
    await attachDashboardImageFile(e.target.files[0]);
  };
  document.getElementById("btnCmdClearImg").onclick = () => {
    state.attachedImagePath = null;
    document.getElementById("cmdImageInput").value = "";
    document.getElementById("cmdAttachChip").classList.add("hidden");
  };

  document.getElementById("btnI23dBrowse").onclick = () => document.getElementById("i23dFile").click();
  document.getElementById("btnI23dPaste").onclick = () => readClipboardImage(setImage3DFile);
  document.getElementById("btnI23dClear").onclick = clearImage3DFile;
  document.getElementById("i23dFile").onchange = (e) => {
    if (e.target.files && e.target.files[0]) setImage3DFile(e.target.files[0]);
  };

  const wireDropZone = (el, onFile) => {
    if (!el) return;
    el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("drag-over"); });
    el.addEventListener("dragleave", () => el.classList.remove("drag-over"));
    el.addEventListener("drop", async (e) => {
      e.preventDefault();
      el.classList.remove("drag-over");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file && file.type.startsWith("image/")) await onFile(file);
    });
  };
  wireDropZone(document.getElementById("cmdDropWrap"), attachDashboardImageFile);
  wireDropZone(document.getElementById("i23dDropZone"), setImage3DFile);

  window.addEventListener("paste", async (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        e.preventDefault();
        const file = item.getAsFile();
        if (!file) return;
        const onImageTab = document.getElementById("sec-image3d").classList.contains("active");
        if (onImageTab) setImage3DFile(file);
        else await attachDashboardImageFile(file);
        return;
      }
    }
  });

  document.getElementById("btnExecuteCmd").onclick = runDashboardCommand;
  document.getElementById("cmdInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runDashboardCommand();
  });

  document.getElementById("btnAnalyzeCmd").onclick = async () => {
    const prompt = document.getElementById("cmdInput").value;
    const plan = await api("/api/understand", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, image_path: state.attachedImagePath, mesh_path: state.activeMeshPath }),
    });
    renderExecutionOutput({ plan, assistant_reply: `Planned task '${plan.task_type}' via ${plan.selected_model}. Enhanced prompt: ${plan.enhanced_prompt || "-"}` });
  };

  document.getElementById("btnQuickText3D").onclick = async () => {
    const prompt = document.getElementById("cmdInput").value || "Create a futuristic military vehicle";
    const queued = await api("/api/generate/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, allow_procedural_fallback: true, async_mode: true }),
    });
    const res = await waitForQueuedTask(queued, showDashboardProgress);
    renderExecutionOutput({ plan: { task_type: "text_to_3d", selected_model: res.engine, execution_plan: [{ stage: "text_to_3d" }] }, generation: res, assistant_reply: res.message });
    setActiveMesh(res.glb_path || res.mesh_path);
    refreshLibrary();
  };

  document.getElementById("btnDashWire").onclick = () => {
    const next = !state.viewports.dash.wireframe;
    state.viewports.dash.wireframe = next;
    state.viewports.main.wireframe = next;
    document.getElementById("btnDashWire").classList.toggle("active", next);
    state.viewports.dash.render();
    state.viewports.main.render();
  };
  document.getElementById("btnDashReset").onclick = () => state.viewports.dash.resetView();
  document.getElementById("btnDashExpand").onclick = () => {
    document.getElementById("dashViewportStage").classList.toggle("viewport-expanded");
    state.viewports.dash.render();
  };

  document.getElementById("btnRefreshHealth").onclick = refreshHealth;
  document.getElementById("btnGpuRefresh").onclick = refreshHealth;
  document.getElementById("btnGpuFreeVram").onclick = async () => {
    const res = await api("/api/gpu/unload", { method: "POST" });
    showAlert(`Unloaded ${res.unloaded_count} model(s) & cleared CUDA cache.`);
    refreshHealth();
  };
  document.getElementById("btnLibRefresh").onclick = refreshLibrary;
  const libSearch = document.getElementById("libSearch");
  if (libSearch) libSearch.addEventListener("keydown", (e) => { if (e.key === "Enter") refreshLibrary(); });
  const libFilter = document.getElementById("libFilter");
  if (libFilter) libFilter.addEventListener("change", refreshLibrary);
  document.getElementById("btnLogsRefresh").onclick = refreshPresetsAndLogs;
  document.getElementById("btnReloadSettings").onclick = refreshPresetsAndLogs;

  document.getElementById("btnSaveSettings").onclick = async () => {
    const res = await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        updates: {
          "generation.default_steps": Number(document.getElementById("setSteps").value),
          "generation.default_guidance": Number(document.getElementById("setGuidance").value),
          "generation.default_octree_resolution": Number(document.getElementById("setOctree").value),
          "geometry.target_max_faces": Number(document.getElementById("setFaces").value),
          "blender.executable_path": document.getElementById("setBlenderExe").value.trim(),
        },
      }),
    });
    const st = document.getElementById("settingsStatusCard");
    st.textContent = `Saved configuration to ${res.saved_to}`;
    st.classList.remove("hidden");
  };

  document.getElementById("btnCreateBackup").onclick = async () => {
    const res = await api("/api/storage/backup", { method: "POST" });
    showAlert(`Backup verified: ${res.backup_path} (${res.file_count} files)`);
  };

  document.getElementById("btnRunText3D").onclick = async () => {
    const outBox = document.getElementById("t23dResult");
    outBox.textContent = "Submitting Text-to-3D job...";
    const queued = await api("/api/generate/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: document.getElementById("t23dPrompt").value,
        style: document.getElementById("t23dStyle").value,
        steps: Number(document.getElementById("t23dSteps").value),
        octree_resolution: Number(document.getElementById("t23dOctree").value),
        seed: Number(document.getElementById("t23dSeed").value),
        enhance_prompt: document.getElementById("t23dEnhance").checked,
        allow_procedural_fallback: document.getElementById("t23dFallback").checked,
        async_mode: true,
      }),
    });
    const res = await waitForQueuedTask(queued, (d, s) => {
      outBox.textContent = `Running Text-to-3D: ${Math.round(d.progress || 0)}% (${d.stage}) • ${s}s`;
    });
    outBox.textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.glb_path || res.mesh_path);
    refreshLibrary();
  };

  document.getElementById("btnRunImage3D").onclick = async () => {
    const fileInput = document.getElementById("i23dFile");
    const chosen = state.i23dImageFile || (fileInput.files && fileInput.files[0]);
    if (!chosen) return showAlert("Upload, drop, or paste a reference image first.");
    const outBox = document.getElementById("i23dResult");
    outBox.textContent = "Uploading image & queuing Hunyuan3D-2.1...";
    const fd = new FormData();
    fd.append("file", chosen);
    fd.append("steps", document.getElementById("i23dSteps").value);
    fd.append("guidance", document.getElementById("i23dGuidance").value);
    fd.append("octree_resolution", document.getElementById("i23dOctree").value);
    fd.append("seed", document.getElementById("i23dSeed").value);
    fd.append("remove_background", document.getElementById("i23dRembg").checked);
    fd.append("project_colors", document.getElementById("i23dProjColor").checked);
    fd.append("async_mode", "true");
    const queued = await api("/api/generate/image", { method: "POST", body: fd });
    const res = await waitForQueuedTask(queued, (d, s) => {
      outBox.textContent = `Running Image-to-3D: ${Math.round(d.progress || 0)}% (${d.stage}) • ${s}s`;
    });
    outBox.textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.glb_path || res.mesh_path);
    refreshLibrary();
  };

  document.getElementById("btnGeoRepair").onclick = async () => {
    if (!state.activeMeshPath) return showAlert("Generate or select a mesh first.");
    const res = await api("/api/geometry/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mesh_path: state.activeMeshPath, optimize: false, generate_uvs: true }),
    });
    document.getElementById("geoOutputBox").textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.mesh_path);
  };

  document.getElementById("btnGeoOptimize").onclick = async () => {
    if (!state.activeMeshPath) return showAlert("Generate or select a mesh first.");
    const res = await api("/api/geometry/process", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mesh_path: state.activeMeshPath, optimize: true, target_faces: 15000, generate_uvs: true }),
    });
    document.getElementById("geoOutputBox").textContent = JSON.stringify(res, null, 2);
    setActiveMesh(res.mesh_path);
  };

  async function runMaterialAction(useCycles = false) {
    const mesh = document.getElementById("matMeshPath").value || state.activeMeshPath;
    if (!mesh) return showAlert("Specify or generate a mesh first.");
    const outBox = document.getElementById("matResultBox");
    const linksBox = document.getElementById("matBakedLinks");
    outBox.textContent = useCycles ? "Baking textures in Blender Cycles..." : "Baking AO/Curvature & packing PBR textures...";
    const bakeMeshEl = document.getElementById("matBakeMesh");
    const queued = await api("/api/materials/apply", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mesh_path: mesh,
        prompt: document.getElementById("matPrompt").value,
        preset: document.getElementById("matPreset").value,
        resolution: Number(document.getElementById("matResolution").value),
        bake_mesh_maps: bakeMeshEl ? bakeMeshEl.checked : true,
        use_blender_cycles: useCycles,
        async_mode: true,
      }),
    });
    const res = await waitForQueuedTask(queued, (d, s) => {
      outBox.textContent = `${useCycles ? "Cycles baking" : "Applying materials"}: ${Math.round(d.progress || 0)}% (${d.stage}) • ${s}s`;
    });
    outBox.textContent = JSON.stringify(res, null, 2);
    if (linksBox && res.texture_maps) {
      linksBox.innerHTML = Object.entries(res.texture_maps).map(([k, p]) =>
        `<a class="btn-outline" href="/api/files/download?path=${encodeURIComponent(p)}" target="_blank" style="padding:4px 9px;font-size:0.72rem;">${escapeHtml(k.toUpperCase())} PNG</a>`
      ).join("");
    }
    if (res.glb_path || res.mesh_path) setActiveMesh(res.glb_path || res.mesh_path);
  }

  document.getElementById("btnApplyMaterial").onclick = () => runMaterialAction(false);
  const cyclesBtn = document.getElementById("btnBakeCycles");
  if (cyclesBtn) cyclesBtn.onclick = () => runMaterialAction(true);

  const importMeshUpload = async (file) => {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await api("/api/assets/upload-mesh", { method: "POST", body: fd });
    setActiveMesh(res.mesh_path);
    document.getElementById("geoOutputBox").textContent = JSON.stringify(res, null, 2);
    document.getElementById("blenderOutput").textContent = JSON.stringify(res, null, 2);
    showAlert(`Imported ${res.filename} into local workspace.`);
    refreshLibrary();
  };

  const prevUploadBtn = document.getElementById("btnPreviewUploadMesh");
  const prevUploadInp = document.getElementById("previewUploadFile");
  if (prevUploadBtn && prevUploadInp) {
    prevUploadBtn.onclick = () => prevUploadInp.click();
    prevUploadInp.onchange = (e) => importMeshUpload(e.target.files[0]);
  }

  document.querySelectorAll("#blPresetChips .chip-btn").forEach((b) => {
    b.onclick = () => { document.getElementById("blenderPrompt").value = b.dataset.blPrompt; };
  });

  const showBundleLink = (bundlePath) => {
    const a = document.getElementById("btnBlDownloadBundle");
    if (!a) return;
    if (bundlePath) {
      a.href = `/api/files/download?path=${encodeURIComponent(bundlePath)}`;
      a.classList.remove("hidden");
    } else {
      a.classList.add("hidden");
    }
  };

  const blMeshBtn = document.getElementById("btnBlUploadMesh");
  const blMeshInp = document.getElementById("blUploadMeshFile");
  if (blMeshBtn && blMeshInp) {
    blMeshBtn.onclick = () => blMeshInp.click();
    blMeshInp.onchange = (e) => importMeshUpload(e.target.files[0]);
  }

  const blBundleBtn = document.getElementById("btnBlImportBundle");
  const blBundleInp = document.getElementById("blBundleFile");
  if (blBundleBtn && blBundleInp) {
    blBundleBtn.onclick = () => blBundleInp.click();
    blBundleInp.onchange = async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      const parsed = JSON.parse(await f.text());
      const res = await api("/api/blender/import-bundle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          bundle: parsed,
          local_mesh_path: state.activeMeshPath,
          execute: document.getElementById("blenderLiveExec").checked,
          confirm_destructive: document.getElementById("blenderConfirmDestructive").checked,
        }),
      });
      document.getElementById("blenderOutput").textContent = JSON.stringify(res, null, 2);
      showBundleLink(res.bundle_path || (res.execution && res.execution.bundle_path));
      refreshHealth();
    };
  }

  const blLaunchBtn = document.getElementById("btnBlenderLaunch");
  if (blLaunchBtn) {
    blLaunchBtn.onclick = async () => {
      const res = await api("/api/blender/launch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ headless: false }),
      });
      document.getElementById("blenderOutput").textContent = JSON.stringify(res, null, 2);
      showAlert(res.already_running ? "Blender 5.1 bridge is already connected." : "Blender 5.1 launched and connected!");
      refreshHealth();
    };
  }

  const blSendBtn = document.getElementById("btnBlenderSendActive");
  if (blSendBtn) {
    blSendBtn.onclick = async () => {
      if (!state.activeMeshPath) return showAlert("Upload a Kaggle .glb or select an asset first.");
      const res = await api("/api/blender/execute", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: "Open Blender and import this model",
          asset_path: state.activeMeshPath,
          execute: true,
        }),
      });
      document.getElementById("blenderOutput").textContent = JSON.stringify(res, null, 2);
      showBundleLink(res.bundle_path || (res.execution && res.execution.bundle_path));
    };
  }

  const blInspectBtn = document.getElementById("btnBlenderInspect");
  if (blInspectBtn) {
    blInspectBtn.onclick = async () => {
      const res = await api("/api/blender/scene", { method: "POST" });
      document.getElementById("blenderStatusBox").textContent = JSON.stringify(res, null, 2);
    };
  }

  document.getElementById("btnBlenderPlan").onclick = async () => {
    const res = await api("/api/blender/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: document.getElementById("blenderPrompt").value,
        asset_path: state.activeMeshPath,
        confirm_destructive: document.getElementById("blenderConfirmDestructive").checked,
      }),
    });
    document.getElementById("blenderOutput").textContent = JSON.stringify(res, null, 2);
  };

  document.getElementById("btnBlenderExec").onclick = async () => {
    const res = await api("/api/blender/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: document.getElementById("blenderPrompt").value,
        asset_path: state.activeMeshPath,
        execute: document.getElementById("blenderLiveExec").checked,
        confirm_destructive: document.getElementById("blenderConfirmDestructive").checked,
      }),
    });
    document.getElementById("blenderOutput").textContent = JSON.stringify(res, null, 2);
    showBundleLink(res.bundle_path || (res.execution && res.execution.bundle_path));
    const prevImg = document.getElementById("blRenderPreview");
    if (prevImg) {
      const results = (res.execution && res.execution.results) || [];
      const renderItem = results.find((r) => r && r.filepath && String(r.filepath).endsWith(".png"));
      if (renderItem) {
        prevImg.src = `/api/files/download?path=${encodeURIComponent(renderItem.filepath)}&t=${Date.now()}`;
        prevImg.classList.remove("hidden");
      } else {
        prevImg.classList.add("hidden");
      }
    }
  };

  refreshHealth();
  refreshLibrary();
  refreshPresetsAndLogs();
  setInterval(() => refreshHealth().catch(() => {}), 4000);
});

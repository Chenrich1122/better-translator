const App = (() => {
  const state = {
    docId: null,
    page: 1,
    pageCount: 0,
    mode: null,
    sentenceTranslation: false,
    currentPageLines: null,
    irMeta: null,
    irBlocks: null,
    irGlosses: new Map(),
    linesPending: false,
    generation: 0,
    uploadSeq: 0,
    streamSeq: 0,
    retrySeq: 0,
    pageStream: null,
    retryStream: null,
    pendingChunkRetries: [],
    failedChunks: new Map(),
    unitDone: new Set(),
    pageStats: null,
    navAbort: null,
    imageAbort: null,
    imageUrl: null,
    zoom: 1.0,
  };

  const $ = (id) => document.getElementById(id);
  const els = {
    welcome: $('welcome'),
    pageViewport: $('pageViewport'),
    pageImage: $('pageImage'),
    pastePanel: $('pastePanel'),
    pasteArea: $('pasteArea'),
    fileInput: $('fileInput'),
    pageNav: $('pageNav'),
    pageIndicator: $('pageIndicator'),
    statusText: $('statusText'),
    progressText: $('progressText'),
    sentenceCheckbox: $('sentenceCheckbox'),
    toast: $('toast'),
    zoomLevel: $('zoomLevel'),
    reOcrBtn: $('reOcrBtn'),
    workspace: $('workspace'),
    splitter: $('splitter'),
  };

  let toastTimer = null;

  function setStatus(text) { els.statusText.textContent = text; }
  function setProgress(text) { els.progressText.textContent = text; }

  function setProgressButton(label, handler) {
    els.progressText.textContent = '';
    const button = document.createElement('button');
    button.className = 'btn small';
    button.textContent = label;
    button.addEventListener('click', handler);
    els.progressText.appendChild(button);
  }

  function showToast(message, type = 'info') {
    els.toast.textContent = message;
    els.toast.className = `toast ${type}`;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => els.toast.classList.add('hidden'), 4000);
  }

  function resetIrState() {
    state.irMeta = null;
    state.irBlocks = null;
    state.irGlosses = new Map();
    state.unitDone = new Set();
  }

  function restoreIrSnapshot(snapshot) {
    if (!snapshot) return false;
    state.irMeta = snapshot.meta;
    state.irBlocks = snapshot.blocks;
    state.irGlosses = new Map(snapshot.glosses);
    state.unitDone = new Set(snapshot.glosses.keys());
    Interlinear.renderIrPage(snapshot.blocks, snapshot.meta);
    snapshot.glosses.forEach((data) => {
      Interlinear.applyBlockGloss(
        data.block_id,
        data.unit_id,
        data.tokens || [],
        data.sentence_zh
      );
    });
    return true;
  }

  function resetPageStats() {
    state.pageStats = {
      chunkTotal: 0,
      chunkDone: 0,
      cachedChunks: 0,
      promptTokens: 0,
      completionTokens: 0,
      elapsedMs: 0,
      finished: false,
    };
  }

  function statusSummary() {
    const stats = state.pageStats;
    if (!stats) return '';
    if (state.failedChunks.size > 0) {
      return `部分块翻译失败（${state.failedChunks.size} 块）`;
    }
    if (!stats.finished) {
      return `翻译中 · ${stats.chunkTotal} 块（缓存 ${stats.cachedChunks}）`;
    }
    return (
      `翻译完成 · ${stats.elapsedMs} ms · 缓存 ${stats.cachedChunks}/${stats.chunkTotal} 块 · ` +
      `tokens ${stats.promptTokens}/${stats.completionTokens}`
    );
  }

  function refreshStatus() {
    setStatus(statusSummary());
    if (state.failedChunks.size > 0) {
      setProgressButton('重试本页', retranslateCurrent);
    } else if (state.pageStats && state.pageStats.finished) {
      setProgress('');
    }
  }

  function applySplitRatio(ratio) {
    const value = Math.min(0.8, Math.max(0.2, Number(ratio) || 0.5));
    els.workspace.style.setProperty('--split', `${value * 100}%`);
    els.splitter.setAttribute('aria-valuenow', String(Math.round(value * 100)));
    return value;
  }

  function applyZoom() {
    const percent = Math.round(state.zoom * 100);
    els.zoomLevel.textContent = `${percent}%`;
    els.pageImage.style.width = `${percent}%`;
    // The anchor overlay is positioned from the image width at click time, so
    // any width change makes it stale. Hide it rather than recomputing.
    Interlinear.clearHighlight();
  }

  function changeZoom(delta) {
    state.zoom = Math.min(3, Math.max(0.5, Math.round((state.zoom + delta) * 100) / 100));
    applyZoom();
  }

  function abortNavigation() {
    if (state.navAbort) {
      state.navAbort.abort();
      state.navAbort = null;
    }
  }

  function abortImage() {
    if (state.imageAbort) {
      state.imageAbort.abort();
      state.imageAbort = null;
    }
  }

  function abortStreams() {
    if (state.pageStream) {
      state.pageStream.controller.abort();
      state.pageStream = null;
    }
    if (state.retryStream) {
      state.retryStream.controller.abort();
      state.retryStream = null;
    }
    state.pendingChunkRetries = [];
  }

  function abortAll() {
    abortNavigation();
    abortImage();
    abortStreams();
  }

  function clearImage() {
    abortImage();
    if (state.imageUrl) {
      URL.revokeObjectURL(state.imageUrl);
      state.imageUrl = null;
    }
    els.pageImage.removeAttribute('src');
    els.pageImage.classList.remove('loaded');
  }

  function updatePageIndicator() {
    els.pageIndicator.textContent = `${state.page} / ${state.pageCount}`;
  }

  function updateOcrBanner(pageLines) {
    if (!pageLines) return;
    if (!pageLines.lines.length) {
      const message = pageLines.source === 'ocr'
        ? '本页没有可识别的文本，可尝试重新识别'
        : '本页没有可显示的文本';
      Interlinear.setOcrBanner(true, message);
    } else if (pageLines.ocr_quality_low) {
      Interlinear.setOcrBanner(true, '本页 OCR 识别质量较低，释义可能有偏差');
    } else {
      Interlinear.setOcrBanner(false);
    }
  }

  async function loadPageImage(docId, page, generation, signal) {
    const blob = await API.getPageImage(docId, page, { signal });
    if (generation !== state.generation || docId !== state.docId || page !== state.page) return;
    if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
    state.imageUrl = URL.createObjectURL(blob);
    els.pageImage.src = state.imageUrl;
    if (els.pageImage.complete && els.pageImage.naturalWidth > 0) {
      els.pageImage.classList.add('loaded');
    }
  }

  function makeContext(docId, page, pageLines, generation) {
    const text = state.mode === 'text' ? els.pasteArea.value : null;
    return { docId, page, pageLines, generation, text };
  }

  function beginLinesLoad(message, status, { hideBanner = true } = {}) {
    const generation = ++state.generation;
    abortAll();
    const controller = new AbortController();
    state.navAbort = controller;
    state.currentPageLines = null;
    state.linesPending = true;
    resetIrState();
    resetPageStats();
    if (hideBanner) Interlinear.setOcrBanner(false);
    Interlinear.showLoading(message, { spinner: state.mode === 'pdf' });
    setStatus(status);
    setProgress('');
    return { generation, controller };
  }

  function finishLinesLoad(pageLines, context, { updateBanner = true } = {}) {
    state.currentPageLines = pageLines;
    state.linesPending = false;
    if (updateBanner) updateOcrBanner(pageLines);
    else Interlinear.setOcrBanner(false);
    // PDF pages render the IR block view and stream block events; paste mode
    // keeps the existing line mirror for incremental rollout.
    if (state.mode !== 'pdf') Interlinear.renderPageLines(pageLines);
    startPageStream(context);
  }

  function startSourceStream(context, body, onEvent, signal) {
    return context.text === null
      ? API.streamIrTranslation(context.docId, context.page, body, onEvent, signal)
      : API.streamTextTranslation({ text: context.text, ...body }, onEvent, signal);
  }

  function requestBody(extra = {}) {
    return {
      granularity: 'phrase',
      sentence_translation: state.sentenceTranslation,
      ...extra,
    };
  }

  function startPageStream(context) {
    abortStreams();
    const controller = new AbortController();
    const seq = ++state.streamSeq;
    state.pageStream = { controller, seq };
    state.failedChunks.clear();
    state.unitDone.clear();
    state.pendingChunkRetries = [];
    resetPageStats();
    runPageStream(controller, seq, context);
  }

  async function runPageStream(controller, seq, context) {
    const body = requestBody({ retry_chunk_ids: null });
    try {
      await startSourceStream(context, body, (event, data) => {
        if (context.generation !== state.generation || seq !== state.streamSeq) return;
        handlePageEvent(event, data, context);
      }, controller.signal);
    } catch (error) {
      if (error.name === 'AbortError') return;
      if (context.generation === state.generation && seq === state.streamSeq) {
        routeError(error);
      }
    } finally {
      if (state.pageStream && state.pageStream.controller === controller) {
        state.pageStream = null;
        Interlinear.setDocumentBusy(false);
        if (context.generation === state.generation) flushChunkRetries(context);
      }
    }
  }

  function handlePageEvent(event, data, context) {
    const irView = context.text === null;
    if (event === 'meta') {
      state.pageStats.chunkTotal = irView
        ? data.unit_count ?? data.chunk_count ?? 0
        : data.chunk_count || 0;
      state.pageStats.cachedChunks = data.cached_chunks || 0;
      if (irView) {
        state.irMeta = data;
        state.irBlocks = Array.isArray(data.blocks) ? data.blocks : [];
        state.irGlosses = new Map();
        state.unitDone.clear();
        state.pageStats.chunkDone = 0;
        Interlinear.renderIrPage(state.irBlocks, data);
        Interlinear.setDocumentBusy(true);
      }
      refreshStatus();
    } else if (event === 'block') {
      state.unitDone.add(String(data.unit_id || data.block_id));
      state.irGlosses.set(String(data.unit_id), data);
      Interlinear.applyBlockGloss(
        data.block_id,
        data.unit_id,
        data.tokens || [],
        data.sentence_zh
      );
      state.pageStats.chunkDone = state.unitDone.size;
      if (state.pageStats.chunkTotal > 0) {
        setProgress(`${state.pageStats.chunkDone}/${state.pageStats.chunkTotal}`);
      }
    } else if (event === 'chunk') {
      data.lines.forEach((line) => Interlinear.applyLineGloss(line));
      state.pageStats.chunkDone += 1;
      setProgress(`${state.pageStats.chunkDone}/${state.pageStats.chunkTotal}`);
    } else if (event === 'block_error') {
      const blockIds = Array.isArray(data.block_ids) ? data.block_ids : [];
      state.failedChunks.set(data.chunk_id, blockIds);
      const retryable = Boolean(data.retryable);
      const onRetry =
        retryable && Number.isInteger(data.chunk_id)
          ? () => retryChunk(data.chunk_id, context)
          : retranslateCurrent;
      Interlinear.markBlockError(
        blockIds,
        `${data.message}（${data.code}）`,
        retryable,
        onRetry
      );
      refreshStatus();
    } else if (event === 'chunk_error') {
      state.failedChunks.set(data.chunk_id, data.line_ids || []);
      Interlinear.markChunkError(
        data.line_ids || [],
        `${data.message}（${data.code}）`,
        Boolean(data.retryable),
        () => retryChunk(data.chunk_id, context)
      );
      refreshStatus();
    } else if (event === 'error') {
      Interlinear.setDocumentBusy(false);
      routeTerminal(data);
    } else if (event === 'done') {
      state.pageStats.elapsedMs = data.elapsed_ms || 0;
      state.pageStats.promptTokens = data.prompt_tokens || 0;
      state.pageStats.completionTokens = data.completion_tokens || 0;
      state.pageStats.cachedChunks = data.cached_chunks ?? state.pageStats.cachedChunks;
      state.pageStats.finished = true;
      Interlinear.setDocumentBusy(false);
      refreshStatus();
    }
  }

  function retryChunk(chunkId, context) {
    if (context.generation !== state.generation) return;
    if (!state.failedChunks.has(chunkId)) return;
    if (state.retryStream && state.retryStream.chunkIds.includes(chunkId)) return;
    if (state.pageStream) {
      if (!state.pendingChunkRetries.includes(chunkId)) {
        state.pendingChunkRetries.push(chunkId);
      }
      showToast('本页仍在翻译，完成后将自动重试该块', 'info');
      return;
    }
    startChunkRetry([chunkId], context);
  }

  function flushChunkRetries(context) {
    if (!state.pendingChunkRetries.length) return;
    const ids = [...new Set(state.pendingChunkRetries)];
    state.pendingChunkRetries = [];
    startChunkRetry(ids, context);
  }

  function startChunkRetry(chunkIds, context) {
    if (context.generation !== state.generation) return;
    if (state.retryStream) {
      const activeIds = state.retryStream.chunkIds;
      chunkIds.forEach((id) => {
        if (!activeIds.includes(id) && !state.pendingChunkRetries.includes(id)) {
          state.pendingChunkRetries.push(id);
        }
      });
      return;
    }
    const controller = new AbortController();
    const seq = ++state.retrySeq;
    state.retryStream = { controller, seq, chunkIds };
    runChunkRetry(controller, seq, chunkIds, context);
  }

  async function runChunkRetry(controller, seq, chunkIds, context) {
    const body = requestBody({ retry_chunk_ids: chunkIds });
    let sawError = false;
    try {
      await startSourceStream(context, body, (event, data) => {
        if (context.generation !== state.generation || seq !== state.retrySeq) return;
        if (event === 'block') {
          state.irGlosses.set(String(data.unit_id), data);
          Interlinear.applyBlockGloss(
            data.block_id,
            data.unit_id,
            data.tokens || [],
            data.sentence_zh
          );
        } else if (event === 'block_error') {
          sawError = true;
          const blockIds = Array.isArray(data.block_ids) ? data.block_ids : [];
          state.failedChunks.set(data.chunk_id, blockIds);
          Interlinear.markBlockError(
            blockIds,
            `${data.message}（${data.code}）`,
            Boolean(data.retryable),
            () => retryChunk(data.chunk_id, context)
          );
        } else if (event === 'chunk') {
          data.lines.forEach((line) => Interlinear.applyLineGloss(line));
          state.failedChunks.delete(data.chunk_id);
        } else if (event === 'chunk_error') {
          sawError = true;
          state.failedChunks.set(data.chunk_id, data.line_ids || []);
          Interlinear.markChunkError(
            data.line_ids || [],
            `${data.message}（${data.code}）`,
            Boolean(data.retryable),
            () => retryChunk(data.chunk_id, context)
          );
        } else if (event === 'done') {
          state.pageStats.promptTokens += data.prompt_tokens || 0;
          state.pageStats.completionTokens += data.completion_tokens || 0;
          if (!sawError) chunkIds.forEach((chunkId) => state.failedChunks.delete(chunkId));
        } else if (event === 'error') {
          routeTerminal(data);
          return;
        }
        refreshStatus();
      }, controller.signal);
    } catch (error) {
      if (error.name === 'AbortError') return;
      if (context.generation === state.generation && seq === state.retrySeq) {
        routeError(error);
      }
    } finally {
      if (state.retryStream && state.retryStream.controller === controller) {
        state.retryStream = null;
        if (context.generation === state.generation) flushChunkRetries(context);
      }
    }
  }

  function routeTerminal(data) {
    state.pendingChunkRetries = [];
    Interlinear.setDocumentBusy(false);
    if (data.code === 'llm_auth' || data.code === 'unauthorized') Settings.open();
    showToast(data.message, 'error');
    setStatus(data.message);
    setProgressButton('重试本页', retranslateCurrent);
  }

  function routeError(error) {
    state.pendingChunkRetries = [];
    Interlinear.setDocumentBusy(false);
    if (
      error.code === 'api_key_missing' ||
      error.code === 'llm_auth' ||
      error.code === 'unauthorized'
    ) {
      Settings.open();
    }
    showToast(error.message, 'error');
    setStatus(error.message);
    setProgressButton('重试本页', retranslateCurrent);
  }

  async function showPage(page) {
    if (!state.docId || state.mode !== 'pdf') return;
    if (page < 1 || page > state.pageCount) return;
    const docId = state.docId;
    state.page = page;
    updatePageIndicator();
    const { generation, controller } = beginLinesLoad(
      `第 ${page} 页加载中…`,
      `第 ${page} 页 · 加载中…`
    );
    els.pageImage.classList.remove('loaded');
    const imageController = new AbortController();
    state.imageAbort = imageController;
    void loadPageImage(docId, page, generation, imageController.signal)
      .catch((error) => {
        if (error.name !== 'AbortError' && generation === state.generation) {
          showToast(`页面图加载失败：${error.message}`, 'error');
        }
      })
      .finally(() => {
        if (state.imageAbort === imageController) state.imageAbort = null;
      });
    try {
      const pageLines = await API.getLines(docId, page, { signal: controller.signal });
      if (generation !== state.generation || docId !== state.docId || page !== state.page) return;
      finishLinesLoad(pageLines, makeContext(docId, page, pageLines, generation));
    } catch (error) {
      if (error.name === 'AbortError') return;
      if (generation === state.generation) {
        state.linesPending = false;
        showToast(error.message, 'error');
        setStatus('提取失败');
        setProgressButton('重试本页', () => showPage(page));
      }
    } finally {
      if (state.navAbort === controller) state.navAbort = null;
    }
  }

  async function openPdfFile(file) {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      showToast('只支持 PDF 文件', 'warning');
      return;
    }
    const uploadSeq = ++state.uploadSeq;
    ++state.generation;
    abortAll();
    state.currentPageLines = null;
    state.linesPending = true;
    resetIrState();
    resetPageStats();
    clearImage();
    Interlinear.setOcrBanner(false);
    Interlinear.showLoading('正在打开 PDF…', { spinner: true });
    setStatus('正在打开 PDF…');
    setProgress('');
    try {
      const info = await API.uploadDocument(file);
      if (uploadSeq !== state.uploadSeq) return;
      state.docId = info.doc_id;
      state.pageCount = info.page_count;
      state.page = 1;
      state.mode = 'pdf';
      state.currentPageLines = null;
      els.welcome.classList.add('hidden');
      els.pastePanel.classList.add('hidden');
      els.pageViewport.classList.remove('hidden');
      els.pageNav.classList.remove('hidden');
      await showPage(1);
    } catch (error) {
      if (uploadSeq === state.uploadSeq) {
        state.linesPending = false;
        showToast(error.message, 'error');
        setStatus('打开失败');
      }
    }
  }

  async function reOcr() {
    if (!state.docId || state.mode !== 'pdf') return;
    if (els.reOcrBtn.disabled) return;
    els.reOcrBtn.disabled = true;
    const previousLines = state.currentPageLines;
    const previousIr = state.irMeta
      ? {
          meta: state.irMeta,
          blocks: state.irBlocks,
          glosses: new Map(state.irGlosses),
        }
      : null;
    const docId = state.docId;
    const page = state.page;
    const { generation, controller } = beginLinesLoad('正在重新识别…', '重新识别中…');
    try {
      const pageLines = await API.getLines(docId, page, {
        forceOcr: true,
        signal: controller.signal,
      });
      if (generation !== state.generation) return;
      finishLinesLoad(pageLines, makeContext(docId, page, pageLines, generation));
    } catch (error) {
      if (error.name === 'AbortError') return;
      if (generation === state.generation) {
        state.linesPending = false;
        state.currentPageLines = previousLines;
        if (restoreIrSnapshot(previousIr)) {
          if (previousLines) updateOcrBanner(previousLines);
        } else if (previousLines) {
          Interlinear.renderPageLines(previousLines);
          updateOcrBanner(previousLines);
        } else {
          Interlinear.clear();
        }
        showToast(error.message, 'error');
        setStatus('重新识别失败');
        setProgressButton('重试重新识别', reOcr);
      }
    } finally {
      if (state.navAbort === controller) state.navAbort = null;
      els.reOcrBtn.disabled = false;
    }
  }

  function enterPasteMode() {
    state.mode = 'text';
    state.docId = null;
    state.page = 1;
    state.pageCount = 0;
    state.currentPageLines = null;
    state.linesPending = true;
    resetIrState();
    ++state.uploadSeq;
    ++state.generation;
    abortAll();
    clearImage();
    Interlinear.setOcrBanner(false);
    Interlinear.showLoading('粘贴文本后点击“翻译这段文本”');
    resetPageStats();
    els.welcome.classList.add('hidden');
    els.pageViewport.classList.add('hidden');
    els.pastePanel.classList.remove('hidden');
    els.pageNav.classList.add('hidden');
    els.pasteArea.focus();
    setStatus('粘贴英文文本后点击“翻译这段文本”');
    setProgress('');
  }

  async function translatePastedText() {
    const text = els.pasteArea.value.trim();
    if (!text) {
      showToast('请先粘贴文本', 'warning');
      return;
    }
    const { generation, controller } = beginLinesLoad(
      '正在提取文本…',
      '正在提取文本…',
      { hideBanner: false }
    );
    try {
      const pageLines = await API.textLines({ text }, { signal: controller.signal });
      if (generation !== state.generation) return;
      finishLinesLoad(
        pageLines,
        makeContext(null, null, pageLines, generation),
        { updateBanner: false }
      );
    } catch (error) {
      if (error.name === 'AbortError') return;
      if (generation === state.generation) {
        state.linesPending = false;
        showToast(error.message, 'error');
        setStatus('翻译失败');
        setProgressButton('重试本页', translatePastedText);
      }
    } finally {
      if (state.navAbort === controller) state.navAbort = null;
    }
  }

  function hasRetranslatableSource() {
    if (state.linesPending) return false;
    if (state.mode === 'pdf') return Boolean(state.docId && state.currentPageLines);
    if (state.mode === 'text') return Boolean(els.pasteArea.value.trim());
    return false;
  }

  function retranslateCurrent() {
    if (state.linesPending) return;
    if (state.mode === 'pdf' && state.docId && state.currentPageLines) {
      startPageStream(
        makeContext(state.docId, state.page, state.currentPageLines, state.generation)
      );
    } else if (state.mode === 'text' && els.pasteArea.value.trim()) {
      translatePastedText();
    }
  }

  function initSplitter() {
    const workspace = els.workspace;
    const splitter = els.splitter;
    splitter.addEventListener('pointerdown', (event) => {
      event.preventDefault();
      splitter.setPointerCapture(event.pointerId);
      const rect = workspace.getBoundingClientRect();
      const onMove = (moveEvent) => {
        const ratio = Math.min(
          0.8,
          Math.max(0.2, (moveEvent.clientX - rect.left) / rect.width)
        );
        workspace.style.setProperty('--split', `${ratio * 100}%`);
        splitter.setAttribute('aria-valuenow', String(Math.round(ratio * 100)));
        Interlinear.clearHighlight();
      };
      const onUp = () => {
        splitter.removeEventListener('pointermove', onMove);
        splitter.removeEventListener('pointerup', onUp);
        Interlinear.clearHighlight();
        const percent = parseFloat(getComputedStyle(workspace).getPropertyValue('--split'));
        Settings.persist({ split_ratio: Math.round((percent / 100) * 100) / 100 });
      };
      splitter.addEventListener('pointermove', onMove);
      splitter.addEventListener('pointerup', onUp);
    });
    splitter.addEventListener('keydown', (event) => {
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      event.preventDefault();
      const current = parseFloat(
        getComputedStyle(workspace).getPropertyValue('--split')
      ) || 50;
      const next = Math.min(
        80,
        Math.max(20, current + (event.key === 'ArrowRight' ? 2 : -2))
      );
      workspace.style.setProperty('--split', `${next}%`);
      splitter.setAttribute('aria-valuenow', String(Math.round(next)));
      Interlinear.clearHighlight();
      Settings.persist({ split_ratio: Math.round(next) / 100 });
    });
  }

  function wireEvents() {
    $('openPdfBtn').addEventListener('click', () => els.fileInput.click());
    $('welcomeOpenBtn').addEventListener('click', () => els.fileInput.click());
    els.fileInput.addEventListener('change', () => {
      const file = els.fileInput.files[0];
      if (file) openPdfFile(file);
      els.fileInput.value = '';
    });
    $('pasteBtn').addEventListener('click', enterPasteMode);
    $('welcomePasteBtn').addEventListener('click', enterPasteMode);
    $('translatePasteBtn').addEventListener('click', () => translatePastedText());
    $('prevPageBtn').addEventListener('click', () => showPage(state.page - 1));
    $('nextPageBtn').addEventListener('click', () => showPage(state.page + 1));
    $('settingsBtn').addEventListener('click', () => Settings.open());
    $('zoomOutBtn').addEventListener('click', () => changeZoom(-0.25));
    $('zoomInBtn').addEventListener('click', () => changeZoom(0.25));
    els.reOcrBtn.addEventListener('click', reOcr);
    els.sentenceCheckbox.addEventListener('change', () => {
      state.sentenceTranslation = els.sentenceCheckbox.checked;
      Settings.persist({ sentence_translation: state.sentenceTranslation });
      if (!hasRetranslatableSource()) return;
      Interlinear.resetGlosses();
      retranslateCurrent();
    });
    document.addEventListener('keydown', (event) => {
      if (event.target.closest('textarea, input, select, #settingsModal, #splitter')) return;
      if (event.key === 'ArrowLeft' && state.mode === 'pdf') showPage(state.page - 1);
      if (event.key === 'ArrowRight' && state.mode === 'pdf') showPage(state.page + 1);
    });
    window.addEventListener('resize', () => Interlinear.clearHighlight());
    window.addEventListener('dragover', (event) => event.preventDefault());
    window.addEventListener('drop', (event) => {
      event.preventDefault();
      const file = event.dataTransfer.files[0];
      if (file) openPdfFile(file);
    });
  }

  async function init() {
    Settings.init({ notify: showToast });
    Interlinear.init();
    els.pageImage.addEventListener('load', () => els.pageImage.classList.add('loaded'));
    els.pageImage.addEventListener('error', () => showToast('页面图加载失败', 'error'));
    initSplitter();
    const settings = await Settings.load();
    state.sentenceTranslation = Boolean(settings.sentence_translation);
    els.sentenceCheckbox.checked = state.sentenceTranslation;
    Settings.applyTheme(settings.theme || 'dark');
    applySplitRatio(settings.split_ratio || 0.5);
    applyZoom();
    wireEvents();
    if (!settings.api_key_set) Settings.open({ firstRun: true });
  }

  return { init, showToast };
})();

App.init().catch((error) => {
  const toast = document.getElementById('toast');
  if (toast) {
    toast.textContent = `初始化失败：${error.message}`;
    toast.className = 'toast error';
  }
});

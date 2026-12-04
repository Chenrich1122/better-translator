const Interlinear = (() => {
  const lineEls = new Map();
  const blockEls = new Map();
  const wordDetailCache = new Map();
  const WORD_CHAR = /[\p{L}\p{N}]/u;
  const BLOCK_TYPES = new Set([
    'title',
    'heading',
    'paragraph',
    'list_item',
    'caption',
    'table',
    'formula',
    'header',
    'footer',
    'footnote',
    'figure',
    'unknown',
  ]);
  const HIGHLIGHT_MS = 2000;
  let hoverBound = false;
  let detailSeq = 0;
  let detailAbort = null;
  let pageWidth = 0;
  let pageMeta = null;
  let blockHighlightTimer = null;
  let busyEl = null;

  function view() { return document.getElementById('translationView'); }
  function card() { return document.getElementById('hoverCard'); }
  function detail() { return document.getElementById('wordDetail'); }
  function detailBody() { return document.getElementById('wordDetailBody'); }

  function detailOpen() {
    const el = detail();
    return Boolean(el && !el.classList.contains('hidden'));
  }

  function hideCard() {
    const el = card();
    if (el) el.classList.add('hidden');
  }

  function hasWordChar(text) { return WORD_CHAR.test(text || ''); }

  function setTokenPunct(token, text) {
    const value = text || '';
    token.classList.toggle('punct', Boolean(value) && !hasWordChar(value));
  }

  function clearDetailOpen() {
    const el = view();
    if (!el) return;
    el.querySelectorAll('.token.detail-open').forEach((token) => {
      token.classList.remove('detail-open');
    });
  }

  function abortWordDetail() {
    if (detailAbort) {
      detailAbort.abort();
      detailAbort = null;
    }
  }

  function closeWordDetail() {
    detailSeq += 1;
    abortWordDetail();
    const el = detail();
    if (el) el.classList.add('hidden');
    const body = detailBody();
    if (body) body.textContent = '';
    clearDetailOpen();
  }

  function clearPdfHighlight() {
    const viewport = document.getElementById('pageViewport');
    if (!viewport) return;
    viewport.querySelectorAll('.pdf-highlight').forEach((el) => el.remove());
  }

  function clearHighlight() {
    if (blockHighlightTimer) {
      clearTimeout(blockHighlightTimer);
      blockHighlightTimer = null;
    }
    const el = view();
    if (el) {
      el.querySelectorAll('.ir-block.block-active').forEach((blockEl) => {
        blockEl.classList.remove('block-active');
      });
    }
    clearPdfHighlight();
  }

  function clearBlockView() {
    if (blockHighlightTimer) {
      clearTimeout(blockHighlightTimer);
      blockHighlightTimer = null;
    }
    blockEls.clear();
    pageMeta = null;
    clearPdfHighlight();
    if (busyEl) {
      busyEl.remove();
      busyEl = null;
    }
    const host = view().querySelector('.page-blocks');
    if (host) host.remove();
  }

  function clear() {
    closeWordDetail();
    lineEls.clear();
    clearBlockView();
    pageWidth = 0;
    view().textContent = '';
    hideCard();
  }

  function createTokenElement(en) {
    const token = document.createElement('div');
    token.className = 'token pending';
    setTokenPunct(token, en);
    token.dataset.en = en;
    token.dataset.zh = '';
    token.dataset.pos = '';
    token.dataset.ipa = '';
    token.dataset.senses = '[]';

    const enEl = document.createElement('span');
    enEl.className = 'token-en';
    enEl.textContent = en;

    const zhEl = document.createElement('span');
    zhEl.className = 'token-zh';
    zhEl.textContent = '…';

    const posEl = document.createElement('span');
    posEl.className = 'token-pos';

    token.append(enEl, zhEl, posEl);
    return { token, zh: zhEl, pos: posEl };
  }

  function showLoading(message, { spinner = false } = {}) {
    clear();
    if (spinner) {
      const container = document.createElement('div');
      container.className = 'loading-state';
      container.setAttribute('role', 'status');
      container.setAttribute('aria-live', 'polite');
      const spinnerEl = document.createElement('span');
      spinnerEl.className = 'spinner';
      spinnerEl.setAttribute('aria-hidden', 'true');
      const text = document.createElement('span');
      text.className = 'loading-text';
      text.textContent = message || '加载中…';
      container.append(spinnerEl, text);
      view().appendChild(container);
      return;
    }
    const container = document.createElement('div');
    container.className = 'skeleton';
    container.setAttribute('aria-label', message || '加载中…');
    for (let row = 0; row < 3; row += 1) {
      const block = document.createElement('div');
      block.className = 'skeleton-row';
      const count = 4 + (row % 3);
      for (let i = 0; i < count; i += 1) {
        const item = createTokenElement('');
        item.zh.textContent = '';
        block.appendChild(item.token);
      }
      container.appendChild(block);
    }
    view().appendChild(container);
  }

  function setDocumentBusy(busy, message = '翻译中…') {
    if (!busy) {
      if (busyEl) {
        busyEl.remove();
        busyEl = null;
      }
      return;
    }
    if (busyEl) return;
    busyEl = document.createElement('div');
    busyEl.className = 'doc-busy';
    busyEl.setAttribute('role', 'status');
    busyEl.setAttribute('aria-live', 'polite');
    const spinnerEl = document.createElement('span');
    spinnerEl.className = 'spinner';
    spinnerEl.setAttribute('aria-hidden', 'true');
    const text = document.createElement('span');
    text.className = 'loading-text';
    text.textContent = message;
    busyEl.append(spinnerEl, text);
    view().prepend(busyEl);
  }

  function setTokenLine(token, lineId, lineText) {
    token.dataset.lineId = String(lineId);
    if (lineText) token.dataset.lineText = lineText;
  }

  function setTokenBlock(token, blockId, unitId, blockText) {
    token.dataset.unitId = String(unitId);
    token.dataset.lineId = String(blockId);
    if (blockText) token.dataset.lineText = blockText;
  }

  function makeGlossToken(gloss, { lineId, lineText, blockId, unitId }) {
    const optional = Boolean(gloss.gloss_optional);
    const item = createTokenElement(gloss.en || '');
    item.token.classList.remove('pending');
    item.token.classList.toggle('no-gloss', optional);
    item.token.dataset.en = gloss.en || '';
    setTokenPunct(item.token, item.token.dataset.en);
    item.token.dataset.zh = optional ? '' : gloss.zh || '';
    item.token.dataset.pos = optional ? '' : gloss.pos || '';
    item.token.dataset.ipa = optional ? '' : gloss.ipa || '';
    item.token.dataset.senses = JSON.stringify(optional ? [] : gloss.senses || []);
    item.token.classList.toggle('clickable', Boolean(gloss.en));
    if (blockId) setTokenBlock(item.token, blockId, unitId, lineText);
    else if (lineId !== undefined && lineId !== null) setTokenLine(item.token, lineId, lineText);
    const enEl = item.token.querySelector('.token-en');
    if (enEl) enEl.textContent = gloss.en || enEl.textContent;
    item.zh.textContent = optional ? '' : gloss.zh || '';
    item.pos.textContent = optional ? '' : gloss.pos || '';
    return item.token;
  }

  function bboxOf(line) {
    const raw = line && Array.isArray(line.bbox) ? line.bbox : [];
    const values = raw.map(Number);
    if (values.length !== 4 || !values.every(Number.isFinite)) return null;
    const [x0, y0, x1, y1] = values;
    if (x1 <= x0) return null;
    return { x0, y0, x1, y1 };
  }

  function linePercents(line, start, span) {
    const bbox = bboxOf(line);
    if (!bbox || !(span > 0)) return { left: 0, width: 100 };
    let left = ((bbox.x0 - start) / span) * 100;
    let width = ((bbox.x1 - bbox.x0) / span) * 100;
    left = Math.max(0, Math.min(100, left));
    width = Math.max(0, Math.min(100 - left, width));
    if (!(width > 0)) width = 100 - left;
    return { left, width };
  }

  function isParagraphBreak(previous, line) {
    const previousBox = bboxOf(previous);
    const lineBox = bboxOf(line);
    if (!previousBox || !lineBox) {
      return (
        previous.paragraph !== null &&
        previous.paragraph !== undefined &&
        line.paragraph !== null &&
        line.paragraph !== undefined &&
        previous.paragraph !== line.paragraph
      );
    }
    const gap = lineBox.y0 - previousBox.y1;
    const height = Math.max(
      previousBox.y1 - previousBox.y0,
      lineBox.y1 - lineBox.y0,
      1
    );
    return gap > height * 1.2;
  }

  function detectColumns(lines, width) {
    if (!(width > 0) || lines.length < 4) return null;
    const entries = lines.map((line) => ({ line, bbox: bboxOf(line) }));
    if (entries.some((entry) => !entry.bbox)) return null;
    const left = entries.filter((entry) => entry.bbox.x1 < width * 0.55);
    const right = entries.filter((entry) => entry.bbox.x0 > width * 0.45);
    if (left.length < 2 || right.length < 2 || left.length + right.length !== lines.length) {
      return null;
    }
    const maxRight = Math.max(...left.map((entry) => entry.bbox.x1));
    const minLeft = Math.min(...right.map((entry) => entry.bbox.x0));
    if (maxRight >= minLeft - width * 0.02) return null;
    const boundary = (maxRight + minLeft) / 2;
    if (!(boundary > 0 && boundary < width)) return null;
    return {
      left: left.map((entry) => entry.line),
      right: right.map((entry) => entry.line),
      boundary,
    };
  }

  function renderPendingTokens(entry) {
    const lineText = entry.line.text || '';
    const source = entry.sourceTokens.length
      ? entry.sourceTokens
      : (lineText ? [lineText] : []);
    entry.en.textContent = '';
    entry.tokens = source.map((en) => {
      const item = createTokenElement(en);
      setTokenLine(item.token, entry.line.id, lineText);
      entry.en.appendChild(item.token);
      return item;
    });
    entry.el.classList.remove('line-error');
    if (entry.sentence) {
      entry.sentence.remove();
      entry.sentence = null;
    }
    if (entry.error) {
      entry.error.remove();
      entry.error = null;
    }
  }

  function buildLine(line, host, start, span) {
    const el = document.createElement('div');
    el.className = 'mirror-line';
    el.dataset.lineId = String(line.id);
    el.dataset.paragraph = line.paragraph == null ? '' : String(line.paragraph);
    if (line.text) el.dataset.lineText = line.text;
    const percent = linePercents(line, start, span);
    el.style.marginLeft = `${percent.left}%`;
    el.style.width = `${Math.max(0, 100 - percent.left)}%`;
    el.dataset.leftPct = String(percent.left);
    el.dataset.widthPct = String(Math.max(0, 100 - percent.left));

    const enEl = document.createElement('div');
    enEl.className = 'mirror-line-en';
    el.append(enEl);

    const entry = {
      line,
      el,
      en: enEl,
      tokens: [],
      sourceTokens: Array.isArray(line.tokens) ? [...line.tokens] : [],
      sentence: null,
      error: null,
    };
    lineEls.set(line.id, entry);
    host.appendChild(el);
    renderPendingTokens(entry);
    return entry;
  }

  function appendColumn(host, lines, start, span) {
    let previous = null;
    for (const line of lines) {
      const entry = buildLine(line, host, start, span);
      if (previous && isParagraphBreak(previous, line)) {
        entry.el.classList.add('paragraph-start');
      }
      previous = line;
    }
  }

  function renderPageLines(pageLines) {
    clear();
    const lines = Array.isArray(pageLines.lines) ? pageLines.lines : [];
    if (!lines.length) {
      const div = document.createElement('div');
      div.className = 'empty-state';
      div.textContent = '本页没有可显示的文本';
      view().appendChild(div);
      return;
    }
    const width = Number(pageLines.width);
    pageWidth = Number.isFinite(width) && width > 0 ? width : 0;

    const columns = detectColumns(lines, pageWidth);
    const mirror = document.createElement('div');
    mirror.className = 'page-mirror';
    if (columns) {
      mirror.classList.add('two-column');
      const leftSpan = columns.boundary;
      const rightSpan = pageWidth - columns.boundary;
      mirror.style.gridTemplateColumns =
        `${(leftSpan / pageWidth) * 100}% ${(rightSpan / pageWidth) * 100}%`;
      const leftEl = document.createElement('div');
      leftEl.className = 'mirror-column';
      leftEl.dataset.column = 'left';
      const rightEl = document.createElement('div');
      rightEl.className = 'mirror-column';
      rightEl.dataset.column = 'right';
      mirror.append(leftEl, rightEl);
      view().appendChild(mirror);
      const leftLines = new Set(columns.left);
      appendColumn(leftEl, lines.filter((line) => leftLines.has(line)), 0, leftSpan);
      appendColumn(
        rightEl,
        lines.filter((line) => !leftLines.has(line)),
        columns.boundary,
        rightSpan
      );
      return;
    }

    view().appendChild(mirror);
    appendColumn(mirror, lines, 0, pageWidth);
    alignParagraphIndents();
  }

  function alignParagraphIndents() {
    const mirror = view().querySelector('.page-mirror');
    if (!mirror) return;
    const mirrorRect = mirror.getBoundingClientRect();
    if (!mirrorRect.width) return;
    let group = [];
    const flush = () => {
      if (group.length < 2) {
        group = [];
        return;
      }
      const first = group[0];
      const content = Array.from(first.el.querySelectorAll('.token')).find((token) =>
        hasWordChar(token.dataset.en)
      );
      if (!content) {
        group = [];
        return;
      }
      const container = first.el.parentElement || mirror;
      const containerRect = container.getBoundingClientRect();
      if (!containerRect.width) {
        group = [];
        return;
      }
      const contentRect = content.getBoundingClientRect();
      const left = Math.min(
        100,
        Math.max(0, ((contentRect.left - containerRect.left) / containerRect.width) * 100)
      );
      const width = Math.max(0, 100 - left);
      for (let index = 1; index < group.length; index += 1) {
        const el = group[index].el;
        el.style.marginLeft = `${left}%`;
        el.style.width = `${width}%`;
        el.dataset.leftPct = String(left);
        el.dataset.widthPct = String(width);
      }
      group = [];
    };
    for (const el of mirror.querySelectorAll('.mirror-line')) {
      const entry = lineEls.get(Number(el.dataset.lineId));
      if (!entry) continue;
      if (!group.length) {
        group = [entry];
        continue;
      }
      const previous = group[group.length - 1];
      const sameParent = el.parentElement === previous.el.parentElement;
      const box = entry.line.bbox;
      const previousBox = previous.line.bbox;
      const gap = box[1] - previousBox[3];
      const height = Math.max(box[3] - box[1], previousBox[3] - previousBox[1], 1);
      const sameParagraph =
        entry.line.paragraph != null && entry.line.paragraph === previous.line.paragraph;
      if (sameParent && (sameParagraph || gap <= height * 1.4)) {
        group.push(entry);
      } else {
        flush();
        group = [entry];
      }
    }
    flush();
  }

  function orderedIrBlocks(blocks) {
    return blocks
      .map((block, index) => ({ block, index }))
      .sort((a, b) => {
        const aOrder = Number(a.block && a.block.reading_order);
        const bOrder = Number(b.block && b.block.reading_order);
        const aValue = Number.isFinite(aOrder) ? aOrder : a.index;
        const bValue = Number.isFinite(bOrder) ? bOrder : b.index;
        if (aValue !== bValue) return aValue - bValue;
        return a.index - b.index;
      })
      .map((item) => item.block);
  }

  function ensureUnitsHost(entry) {
    if (entry.unitsEl) return entry.unitsEl;
    if (entry.original) {
      entry.original.remove();
      entry.original = null;
    }
    entry.unitsEl = document.createElement('div');
    entry.unitsEl.className = 'block-units';
    entry.content.appendChild(entry.unitsEl);
    return entry.unitsEl;
  }

  function renderBlockUnits(entry) {
    if (!entry.unitsEl) return;
    const unitIds = [...entry.unitOrder];
    entry.units.forEach((_, unitId) => {
      if (!unitIds.includes(unitId)) unitIds.push(unitId);
    });
    const complete =
      unitIds.length > 0 &&
      unitIds.every((unitId) => {
        const unit = entry.units.get(unitId);
        return unit && Array.isArray(unit.tokens);
      });
    entry.unitsEl.textContent = '';
    if (!complete) {
      entry.unitsEl.classList.add('hidden');
      if (entry.pendingText) entry.pendingText.classList.remove('hidden');
      entry.el.classList.add('block-pending');
      entry.el.classList.remove('block-ready');
      return;
    }
    entry.unitsEl.classList.remove('hidden');
    if (entry.pendingText) entry.pendingText.classList.add('hidden');
    const fragment = document.createDocumentFragment();
    for (const unitId of unitIds) {
      const unit = entry.units.get(unitId);
      const unitEl = document.createElement('div');
      unitEl.className = 'ir-unit';
      unitEl.dataset.unitId = unitId;
      for (const gloss of unit.tokens || []) {
        unitEl.appendChild(
          makeGlossToken(gloss, {
            blockId: entry.block.block_id,
            unitId,
            lineText: entry.block.text || '',
          })
        );
      }
      fragment.appendChild(unitEl);
    }
    entry.unitsEl.appendChild(fragment);
    entry.el.classList.remove('block-pending');
    entry.el.classList.add('block-ready');
  }

  function updateBlockSentence(entry) {
    if (!entry.sentence) return;
    const sentences = entry.unitOrder
      .map((unitId) => entry.units.get(unitId))
      .filter((unit) => unit && unit.sentence)
      .map((unit) => unit.sentence);
    if (sentences.length) {
      entry.sentence.textContent = sentences.join(' ');
      entry.sentence.classList.remove('hidden');
    } else {
      entry.sentence.textContent = '';
      entry.sentence.classList.add('hidden');
    }
  }

  function buildBlock(block) {
    const type = BLOCK_TYPES.has(block.type) ? block.type : 'unknown';
    const el = document.createElement('div');
    el.className = `ir-block ir-block-${type}`;
    el.dataset.blockId = String(block.block_id);
    el.dataset.blockType = type;
    el.dataset.blockText = block.text || '';
    if (block.anchor_id) el.dataset.anchorId = String(block.anchor_id);
    if (Array.isArray(block.bbox)) el.dataset.bbox = JSON.stringify(block.bbox);

    const content = document.createElement('div');
    content.className = 'ir-block-content';
    let bullet = null;
    if (type === 'list_item') {
      const text = block.text || '';
      if (!/^\s*(?:[•●○◦▪▫◆◇■□‣·∙]|[-–—*])\s+/.test(text)) {
        bullet = document.createElement('span');
        bullet.className = 'block-bullet';
        bullet.setAttribute('aria-hidden', 'true');
        bullet.textContent = '•';
        el.appendChild(bullet);
      }
    }
    el.appendChild(content);

    const unitOrder = Array.isArray(block.unit_ids)
      ? block.unit_ids.filter((unitId) => typeof unitId === 'string')
      : [];
    const entry = {
      block,
      el,
      content,
      bullet,
      unitsEl: null,
      original: null,
      pendingText: null,
      sentence: null,
      error: null,
      units: new Map(),
      unitOrder,
    };

    if (unitOrder.length) {
      if (block.text && block.text.trim()) {
        entry.pendingText = document.createElement('div');
        entry.pendingText.className = 'block-pending-text';
        entry.pendingText.textContent = block.text;
        content.appendChild(entry.pendingText);
      }
      entry.unitsEl = document.createElement('div');
      entry.unitsEl.className = 'block-units hidden';
      content.appendChild(entry.unitsEl);
    } else if (block.text && block.text.trim()) {
      entry.original = document.createElement('div');
      entry.original.className = 'block-original';
      entry.original.textContent = block.text;
      content.appendChild(entry.original);
    }

    entry.sentence = document.createElement('div');
    entry.sentence.className = 'block-sentence hidden';
    content.appendChild(entry.sentence);

    blockEls.set(String(block.block_id), entry);
    renderBlockUnits(entry);
    updateBlockSentence(entry);

    el.addEventListener('click', (event) => {
      if (!(event.target instanceof Element)) return;
      if (event.target.closest('.token') || event.target.closest('button')) return;
      if (event.target.closest('.block-error-bar, .line-error-bar')) return;
      highlightBlock(block.block_id);
    });
    return el;
  }

  function renderIrPage(blocks, meta) {
    clear();
    pageMeta = meta || {};
    const list = (Array.isArray(blocks) ? orderedIrBlocks(blocks) : []).filter((block) => {
      const text = typeof block.text === 'string' ? block.text.trim() : '';
      const unitIds = Array.isArray(block.unit_ids) ? block.unit_ids : [];
      return text.length > 0 || unitIds.length > 0;
    });
    if (!list.length) {
      const div = document.createElement('div');
      div.className = 'empty-state';
      div.textContent = '本页没有可显示的文本';
      view().appendChild(div);
      return;
    }
    const host = document.createElement('div');
    host.className = 'page-blocks';
    list.forEach((block) => host.appendChild(buildBlock(block)));
    view().appendChild(host);
  }

  function applyBlockGloss(blockId, unitId, tokens, sentenceZh) {
    const entry = blockEls.get(String(blockId));
    if (!entry) return false;
    const id = String(unitId);
    ensureUnitsHost(entry);
    if (!entry.unitOrder.includes(id)) entry.unitOrder.push(id);
    entry.units.set(id, {
      tokens: Array.isArray(tokens) ? tokens : [],
      sentence: sentenceZh || '',
    });
    renderBlockUnits(entry);
    updateBlockSentence(entry);
    entry.el.classList.remove('block-error');
    if (entry.error) {
      entry.error.remove();
      entry.error = null;
    }
    return true;
  }

  function markBlockError(blockIds, message, retryable, onRetry) {
    const ids = [...new Set(Array.isArray(blockIds) ? blockIds : [blockIds])];
    let barHost = null;
    ids.forEach((blockId) => {
      const entry = blockEls.get(String(blockId));
      if (!entry) return;
      entry.el.classList.add('block-error');
      if (entry.error) {
        entry.error.remove();
        entry.error = null;
      }
      if (!barHost) barHost = entry;
    });
    const bar = document.createElement('div');
    bar.className = 'block-error-bar';
    const text = document.createElement('span');
    text.textContent = message;
    bar.appendChild(text);
    if (typeof onRetry === 'function') {
      const button = document.createElement('button');
      button.className = 'btn small';
      button.textContent = retryable ? '重试本块' : '重试本页';
      button.addEventListener('click', onRetry);
      bar.appendChild(button);
    }
    if (barHost) {
      barHost.error = bar;
      barHost.el.appendChild(bar);
    } else {
      view().appendChild(bar);
    }
  }

  function showPdfHighlight(entry) {
    const viewport = document.getElementById('pageViewport');
    const image = document.getElementById('pageImage');
    const width = Number(pageMeta && pageMeta.width);
    const bbox = Array.isArray(entry.block.bbox) ? entry.block.bbox.map(Number) : null;
    if (!viewport || !image || !bbox || bbox.length !== 4 || !(width > 0)) return;
    if (!bbox.every(Number.isFinite) || !(image.clientWidth > 0)) return;
    const scale = image.clientWidth / width;
    const [x0, y0, x1, y1] = bbox;
    if (!(x1 > x0) || !(y1 > y0)) return;
    clearPdfHighlight();
    const overlay = document.createElement('div');
    overlay.className = 'pdf-highlight';
    overlay.dataset.highlightBlockId = String(entry.block.block_id);
    overlay.style.left = `${image.offsetLeft + x0 * scale}px`;
    overlay.style.top = `${image.offsetTop + y0 * scale}px`;
    overlay.style.width = `${(x1 - x0) * scale}px`;
    overlay.style.height = `${(y1 - y0) * scale}px`;
    viewport.appendChild(overlay);
    setTimeout(() => overlay.remove(), HIGHLIGHT_MS);
  }

  function highlightBlock(blockId) {
    const entry = blockEls.get(String(blockId));
    if (!entry) return;
    clearHighlight();
    entry.el.classList.add('block-active');
    showPdfHighlight(entry);
    blockHighlightTimer = setTimeout(() => {
      entry.el.classList.remove('block-active');
      blockHighlightTimer = null;
    }, HIGHLIGHT_MS);
  }

  function applyLineGloss(lineGloss) {
    let entry = lineEls.get(lineGloss.id);
    if (!entry) {
      const host = view().querySelector('.page-mirror') || view();
      entry = buildLine(
        { id: lineGloss.id, text: '', tokens: [], bbox: [0, 0, 0, 0], paragraph: null },
        host,
        0,
        pageWidth
      );
    }
    const lineText = entry.el.dataset.lineText || '';
    entry.en.textContent = '';
    entry.tokens = [];
    (lineGloss.tokens || []).forEach((gloss) => {
      const token = makeGlossToken(gloss, {
        lineId: lineGloss.id,
        lineText,
      });
      entry.en.appendChild(token);
      entry.tokens.push(token);
    });
    if (lineGloss.sentence_zh) {
      if (!entry.sentence) {
        entry.sentence = document.createElement('div');
        entry.sentence.className = 'mirror-sentence';
        entry.el.appendChild(entry.sentence);
      }
      entry.sentence.textContent = lineGloss.sentence_zh;
    } else if (entry.sentence) {
      entry.sentence.remove();
      entry.sentence = null;
    }
    entry.el.classList.remove('line-error');
    if (entry.error) {
      entry.error.remove();
      entry.error = null;
    }
    alignParagraphIndents();
  }

  function resetGlosses() {
    closeWordDetail();
    lineEls.forEach((entry) => {
      renderPendingTokens(entry);
    });
    blockEls.forEach((entry) => {
      entry.units.forEach((unit) => {
        unit.tokens = null;
        unit.sentence = '';
      });
      renderBlockUnits(entry);
      updateBlockSentence(entry);
      entry.el.classList.remove('block-error');
      if (entry.error) {
        entry.error.remove();
        entry.error = null;
      }
    });
    alignParagraphIndents();
  }

  function markChunkError(lineIds, message, retryable, onRetry) {
    const ids = [...new Set(lineIds)];
    let barHost = null;
    ids.forEach((lineId) => {
      const entry = lineEls.get(lineId);
      if (!entry) return;
      entry.el.classList.add('line-error');
      if (entry.error) {
        entry.error.remove();
        entry.error = null;
      }
      if (!barHost) barHost = entry;
    });
    if (!barHost) return;
    const bar = document.createElement('div');
    bar.className = 'line-error-bar';
    const text = document.createElement('span');
    text.textContent = message;
    bar.appendChild(text);
    if (retryable && typeof onRetry === 'function') {
      const button = document.createElement('button');
      button.className = 'btn small';
      button.textContent = '重试本块';
      button.addEventListener('click', onRetry);
      bar.appendChild(button);
    }
    barHost.error = bar;
    barHost.el.appendChild(bar);
  }

  function setOcrBanner(visible, message) {
    const banner = document.getElementById('ocrBanner');
    const text = document.getElementById('ocrBannerText');
    if (!banner || !text) return;
    text.textContent = message || '';
    banner.classList.toggle('hidden', !visible);
  }

  function populateCard(el, token) {
    el.textContent = '';
    const head = document.createElement('div');
    head.className = 'hover-head';

    const word = document.createElement('span');
    word.className = 'hover-word';
    word.textContent = token.dataset.en || '';
    head.appendChild(word);

    if (token.dataset.ipa) {
      const ipa = document.createElement('span');
      ipa.className = 'hover-ipa';
      ipa.textContent = token.dataset.ipa;
      head.appendChild(ipa);
    }
    el.appendChild(head);

    const meta = document.createElement('div');
    meta.className = 'hover-meta';
    meta.textContent = token.dataset.pos || '';
    el.appendChild(meta);

    let senses = [];
    try {
      const parsed = JSON.parse(token.dataset.senses || '[]');
      senses = Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      senses = [];
    }
    senses.forEach((sense, index) => {
      const row = document.createElement('div');
      row.className = 'sense-row' + (sense.conf > 80 ? '' : ' dim');
      const dot = document.createElement('span');
      dot.className = 'sense-dot' + (sense.conf > 80 ? ' strong' : '');
      const zh = document.createElement('span');
      zh.textContent = sense.zh || '';
      const conf = document.createElement('span');
      conf.className = 'sense-conf';
      conf.textContent = `${sense.conf}%`;
      row.append(dot, zh, conf);
      if (index === 0) {
        const badge = document.createElement('span');
        badge.className = 'sense-context';
        badge.textContent = '语境义';
        row.appendChild(badge);
      } else {
        row.appendChild(document.createElement('span'));
      }
      el.appendChild(row);
    });

    if (token.classList.contains('clickable')) {
      const hint = document.createElement('div');
      hint.className = 'hover-hint';
      hint.textContent = '点击查看逐词释义';
      el.appendChild(hint);
    }
  }

  function positionCard(el, x, y) {
    const margin = 12;
    const rect = el.getBoundingClientRect();
    let left = x + 16;
    let top = y + 18;
    if (left + rect.width > window.innerWidth - margin) left = x - rect.width - 16;
    if (top + rect.height > window.innerHeight - margin) top = y - rect.height - 16;
    el.style.left = `${Math.max(margin, left)}px`;
    el.style.top = `${Math.max(margin, top)}px`;
  }

  function detailContent(chunkText, lineText) {
    const body = detailBody();
    if (!body) return null;
    body.textContent = '';
    const title = document.createElement('div');
    title.className = 'word-detail-title';
    title.textContent = '逐词释义';
    const word = document.createElement('div');
    word.className = 'word-detail-word';
    word.textContent = chunkText;
    body.append(title, word);
    if (lineText) {
      const line = document.createElement('div');
      line.className = 'word-detail-line';
      line.textContent = lineText;
      body.appendChild(line);
    }
    const content = document.createElement('div');
    content.className = 'word-detail-content';
    body.appendChild(content);
    return content;
  }

  function showDetailStatus(content, message, { error = false, retry = null } = {}) {
    content.textContent = '';
    const status = document.createElement('div');
    status.className = 'word-detail-status' + (error ? ' error' : '');
    status.textContent = message;
    content.appendChild(status);
    if (retry) {
      const button = document.createElement('button');
      button.className = 'btn small word-detail-retry';
      button.textContent = '重试';
      button.addEventListener('click', retry);
      content.appendChild(button);
    }
  }

  function renderDetailRows(content, tokens) {
    content.textContent = '';
    const list = document.createElement('div');
    list.className = 'word-detail-rows';
    tokens.forEach((token) => {
      const row = document.createElement('div');
      row.className = 'word-detail-row';
      const head = document.createElement('div');
      head.className = 'wd-head';
      const en = document.createElement('span');
      en.className = 'wd-en';
      en.textContent = token.en || '';
      const ipa = document.createElement('span');
      ipa.className = 'wd-ipa';
      ipa.textContent = token.ipa || '';
      const pos = document.createElement('span');
      pos.className = 'wd-pos';
      pos.textContent = token.pos || '';
      head.append(en, ipa, pos);
      const zh = document.createElement('div');
      zh.className = 'wd-zh';
      zh.textContent = token.zh || '';
      const senses = document.createElement('div');
      senses.className = 'wd-senses';
      const senseList = Array.isArray(token.senses) ? token.senses : [];
      senseList.forEach((sense) => {
        const item = document.createElement('span');
        item.className = 'wd-sense';
        const zhSense = (sense && sense.zh) || '';
        const conf = sense && sense.conf != null ? ` ${sense.conf}%` : '';
        item.textContent = `${zhSense}${conf}`.trim();
        senses.appendChild(item);
      });
      row.append(head, zh, senses);
      list.appendChild(row);
    });
    content.appendChild(list);
  }

  function startWordRequest(seq, chunkText, content) {
    showDetailStatus(content, '正在查询逐词释义…');
    const controller = new AbortController();
    detailAbort = controller;
    let failed = false;
    let collected = null;
    const retry = () => {
      if (seq !== detailSeq) return;
      startWordRequest(seq, chunkText, content);
    };
    API.streamTextTranslation(
      { text: chunkText, granularity: 'word', sentence_translation: false },
      (event, data) => {
        if (seq !== detailSeq) return;
        if (event === 'chunk') {
          const line = Array.isArray(data.lines) ? data.lines[0] : null;
          if (line && Array.isArray(line.tokens)) collected = line.tokens;
        } else if (event === 'error') {
          failed = true;
          showDetailStatus(content, `查询失败：${data.message || '未知错误'}`, {
            error: true,
            retry,
          });
        } else if (event === 'chunk_error') {
          failed = true;
          showDetailStatus(content, `查询失败：${data.message}（${data.code}）`, {
            error: true,
            retry,
          });
        }
      },
      controller.signal
    ).then(() => {
      if (seq !== detailSeq || failed) return;
      if (Array.isArray(collected) && collected.length) {
        wordDetailCache.set(chunkText, collected);
        renderDetailRows(content, collected);
      } else {
        showDetailStatus(content, '没有查询到单词');
      }
    }).catch((error) => {
      if (error.name === 'AbortError' || seq !== detailSeq) return;
      showDetailStatus(content, `查询失败：${error.message || '未知错误'}`, {
        error: true,
        retry,
      });
    }).finally(() => {
      if (detailAbort === controller) detailAbort = null;
    });
  }

  function openWordDetail(token) {
    if (!token || token.classList.contains('pending')) return;
    const chunkText = token.dataset.en || '';
    if (!chunkText) return;
    if (!detail() || !detailBody()) return;
    const blockEl = token.closest('.ir-block');
    const lineEl = token.closest('.mirror-line');
    const lineText =
      (blockEl && blockEl.dataset.blockText) ||
      (lineEl && lineEl.dataset.lineText) ||
      token.dataset.lineText ||
      '';
    hideCard();
    detailSeq += 1;
    const seq = detailSeq;
    abortWordDetail();
    detail().classList.remove('hidden');
    clearDetailOpen();
    token.classList.add('detail-open');
    const content = detailContent(chunkText, lineText);
    if (!content) return;
    const cached = wordDetailCache.get(chunkText);
    if (cached) {
      renderDetailRows(content, cached);
      return;
    }
    if (!hasWordChar(chunkText)) {
      showDetailStatus(content, '该块没有可查询的单词');
      return;
    }
    startWordRequest(seq, chunkText, content);
  }

  function clearWordDetailCache() {
    wordDetailCache.clear();
  }

  function init() {
    if (hoverBound) return;
    hoverBound = true;
    document.addEventListener('mouseover', (event) => {
      if (detailOpen()) return;
      const token = event.target.closest('.token');
      if (!token || token.classList.contains('pending')) return;
      const el = card();
      populateCard(el, token);
      el.classList.remove('hidden');
      positionCard(el, event.clientX, event.clientY);
    });
    document.addEventListener('mouseout', (event) => {
      const token = event.target.closest('.token');
      if (!token) return;
      const related = event.relatedTarget;
      if (related instanceof Node && token.contains(related)) return;
      hideCard();
    });
    document.addEventListener('click', (event) => {
      if (!(event.target instanceof Element)) return;
      if (event.target.closest('#wordDetailClose')) {
        closeWordDetail();
        return;
      }
      const token = event.target.closest('.token');
      if (token) {
        openWordDetail(token);
        return;
      }
      const el = detail();
      if (!el || el.classList.contains('hidden')) return;
      const path = typeof event.composedPath === 'function' ? event.composedPath() : [];
      if (!el.contains(event.target) && !path.includes(el)) closeWordDetail();
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && detailOpen()) closeWordDetail();
    });
    window.addEventListener('resize', () => {
      if (detailOpen()) closeWordDetail();
    });
    window.addEventListener('scroll', (event) => {
      const el = detail();
      if (el && event.target instanceof Node && el.contains(event.target)) return;
      if (detailOpen()) closeWordDetail();
    }, true);
    window.addEventListener('scroll', hideCard, true);
  }

  return {
    init,
    clear,
    showLoading,
    renderPageLines,
    renderIrPage,
    setDocumentBusy,
    applyLineGloss,
    applyBlockGloss,
    resetGlosses,
    markChunkError,
    markBlockError,
    highlightBlock,
    clearHighlight,
    clearBlockView,
    setOcrBanner,
    clearWordDetailCache,
  };
})();

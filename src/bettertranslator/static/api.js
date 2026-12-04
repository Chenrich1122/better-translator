const API_TOKEN = new URLSearchParams(window.location.hash.slice(1)).get('token') || '';

const API = {
  _headers(extra = {}) {
    return { 'X-BT-Token': API_TOKEN, ...extra };
  },

  async _error(response) {
    let detail = response.statusText;
    let code = 'http_error';
    try {
      const data = await response.json();
      if (Array.isArray(data.detail)) {
        detail = '请求参数无效';
      } else if (typeof data.detail === 'string') {
        detail = data.detail;
      }
      if (typeof data.code === 'string') code = data.code;
    } catch (_) {}
    const error = new Error(detail);
    error.code = code;
    error.status = response.status;
    return error;
  },

  async json(url, options = {}) {
    const response = await fetch(url, {
      ...options,
      headers: this._headers(options.headers),
    });
    if (!response.ok) throw await this._error(response);
    if (response.status === 204) return null;
    return response.json();
  },

  getSettings() { return this.json('/api/settings'); },

  updateSettings(payload) {
    return this.json('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  testConnection() { return this.json('/api/settings/test', { method: 'POST' }); },
  clearCache() { return this.json('/api/cache/clear', { method: 'POST' }); },

  async uploadDocument(file) {
    const form = new FormData();
    form.append('file', file);
    return this.json('/api/documents/upload', { method: 'POST', body: form });
  },

  getLines(docId, page, { forceOcr = false, signal } = {}) {
    const query = forceOcr ? '?force_ocr=true' : '';
    return this.json(`/api/documents/${docId}/pages/${page}/lines${query}`, { signal });
  },

  async getPageImage(docId, page, { scale = 2, signal } = {}) {
    const response = await fetch(
      `/api/documents/${docId}/pages/${page}/image?scale=${scale}`,
      { headers: this._headers(), signal }
    );
    if (!response.ok) throw await this._error(response);
    return response.blob();
  },

  textLines(body, { signal } = {}) {
    return this.json('/api/text/lines', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });
  },

  streamTranslation(docId, page, body, onEvent, signal) {
    return this._stream(
      `/api/documents/${docId}/pages/${page}/translate`, body, onEvent, signal
    );
  },

  streamIrTranslation(docId, page, body, onEvent, signal) {
    return this._stream(
      `/api/documents/${docId}/pages/${page}/translate/ir`, body, onEvent, signal
    );
  },

  streamTextTranslation(body, onEvent, signal) {
    return this._stream('/api/text/translate', body, onEvent, signal);
  },

  async _stream(url, body, onEvent, signal) {
    const response = await fetch(url, {
      method: 'POST',
      headers: this._headers({
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      }),
      body: JSON.stringify(body),
      signal,
    });
    if (!response.ok) throw await this._error(response);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let sawTerminal = false;
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        buffer = buffer.replace(/\r\n/g, '\n');
        let index;
        while ((index = buffer.indexOf('\n\n')) >= 0) {
          const raw = buffer.slice(0, index);
          buffer = buffer.slice(index + 2);
          const parsed = this._emit(raw);
          if (!parsed) continue;
          if (parsed.invalid) {
            const error = new Error(parsed.data.message);
            error.code = parsed.data.code;
            throw error;
          }
          if (parsed.event === 'done' || parsed.event === 'error') sawTerminal = true;
          onEvent(parsed.event, parsed.data);
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) {
        const parsed = this._emit(buffer);
        if (parsed && parsed.invalid) {
          const error = new Error(parsed.data.message);
          error.code = parsed.data.code;
          throw error;
        }
        if (parsed) {
          if (parsed.event === 'done' || parsed.event === 'error') sawTerminal = true;
          onEvent(parsed.event, parsed.data);
        }
      }
      if (!sawTerminal && !(signal && signal.aborted)) {
        const error = new Error('连接提前结束，请重试');
        error.code = 'stream_eof';
        throw error;
      }
    } catch (error) {
      try {
        await reader.cancel();
      } catch (_) {}
      throw error;
    } finally {
      reader.releaseLock();
    }
  },

  _emit(raw) {
    let event = 'message';
    const dataLines = [];
    for (const line of raw.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
    }
    const data = dataLines.join('\n');
    if (!data) return null;
    try {
      return { event, data: JSON.parse(data) };
    } catch (_) {
      return {
        invalid: true,
        event: 'error',
        data: { code: 'bad_sse', message: '返回数据格式错误，请重试' },
      };
    }
  },
};

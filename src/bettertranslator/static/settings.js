const Settings = (() => {
  let current = null;
  let els = null;
  let queue = Promise.resolve();
  let notify = () => {};

  function bind() {
    els = {
      modal: document.getElementById('settingsModal'),
      apiKeyInput: document.getElementById('apiKeyInput'),
      themeSelect: document.getElementById('themeSelect'),
      status: document.getElementById('settingsStatus'),
      save: document.getElementById('saveSettingsBtn'),
      close: document.getElementById('closeSettingsBtn'),
      test: document.getElementById('testConnectionBtn'),
      clear: document.getElementById('clearCacheBtn'),
    };
    els.save.addEventListener('click', () => save().catch(() => {}));
    els.close.addEventListener('click', close);
    els.test.addEventListener('click', testConnection);
    els.clear.addEventListener('click', clearCache);
    els.themeSelect.addEventListener('change', () => applyTheme(els.themeSelect.value));
    els.modal.addEventListener('click', (event) => {
      if (event.target === els.modal) close();
    });
    els.modal.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') close();
    });
  }

  function init(options = {}) {
    notify = typeof options.notify === 'function' ? options.notify : notify;
    if (!els) bind();
  }

  async function load() {
    current = await API.getSettings();
    return current;
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme || 'dark';
  }

  function initialTheme() {
    return (current && current.theme) || 'dark';
  }

  function open({ firstRun = false } = {}) {
    if (!current) current = {};
    els.apiKeyInput.value = '';
    els.apiKeyInput.placeholder = current.api_key_set
      ? '已配置（留空保持不变）'
      : 'sk-...';
    els.themeSelect.value = current.theme || 'dark';
    els.status.textContent = firstRun ? '首次使用：请填写 DeepSeek API Key' : '';
    els.modal.classList.remove('hidden');
    (firstRun ? els.apiKeyInput : els.modal).focus();
  }

  function close() {
    els.modal.classList.add('hidden');
    applyTheme(initialTheme());
  }

  function enqueue(payload) {
    const run = queue.catch(() => {}).then(() => API.updateSettings(payload));
    queue = run.catch(() => {});
    return run;
  }

  async function save() {
    const key = els.apiKeyInput.value.trim();
    if (!current.api_key_set && !key) {
      els.status.textContent = '请填写 API Key';
      throw new Error('请填写 API Key');
    }
    const payload = { theme: els.themeSelect.value };
    if (key) payload.api_key = key;
    try {
      const updated = await enqueue(payload);
      current = updated;
      applyTheme(updated.theme);
      els.status.textContent = '已保存';
      window.dispatchEvent(new CustomEvent('bt:settings-updated', { detail: updated }));
      return updated;
    } catch (error) {
      els.status.textContent = `保存失败：${error.message}`;
      throw error;
    }
  }

  async function testConnection() {
    const key = els.apiKeyInput.value.trim();
    if (!current.api_key_set && !key) {
      els.status.textContent = '请先填写 API Key';
      return;
    }
    els.status.textContent = '正在测试连接…';
    try {
      if (key) current = await enqueue({ api_key: key });
      await API.testConnection();
      els.status.textContent = '连接成功 ✓';
    } catch (error) {
      els.status.textContent = `连接失败：${error.message}`;
    }
  }

  async function clearCache() {
    if (!window.confirm('确定清空本地翻译缓存吗？')) return;
    try {
      await API.clearCache();
      if (
        typeof Interlinear !== 'undefined' &&
        typeof Interlinear.clearWordDetailCache === 'function'
      ) {
        Interlinear.clearWordDetailCache();
      }
      els.status.textContent = '缓存已清空（已渲染内容保留）';
    } catch (error) {
      els.status.textContent = `清空失败：${error.message}`;
    }
  }

  async function persist(partial) {
    try {
      current = await enqueue(partial);
      return current;
    } catch (error) {
      notify(`设置保存失败：${error.message}`, 'error');
      return null;
    }
  }

  return { init, load, open, close, save, applyTheme, persist };
})();

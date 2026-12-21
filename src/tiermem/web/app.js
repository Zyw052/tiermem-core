/* ==========================================================================
   TierMem Strata Console · application
   A bilingual (zh/en), dependency-free workbench for the TierMem memory core.
   Talks to the same-origin REST API; when the API is unreachable it runs in
   a clearly-labelled read-only demo mode so the interface stays explorable.
   ========================================================================== */
(function () {
  "use strict";

  /* ---------- i18n ---------- */
  var CATALOG = window.TM_I18N || {
    DICT: { zh: {}, en: {} },
    LANGS: ["zh", "en"],
    LANG_HTML: { zh: "zh-CN", en: "en" }
  };
  var LANG_KEY = "tiermem.lang";
  var THEME_KEY = "tiermem.theme";

  var lang = "zh";
  try {
    var storedLang = localStorage.getItem(LANG_KEY);
    if (storedLang && CATALOG.DICT[storedLang]) {
      lang = storedLang;
    } else if ((navigator.language || "").toLowerCase().indexOf("zh") === 0) {
      lang = "zh";
    } else {
      lang = "en";
    }
  } catch (_e) {
    lang = "zh";
  }

  function t(key, vars) {
    var dict = CATALOG.DICT[lang] || {};
    var text = dict[key];
    if (text == null) text = (CATALOG.DICT.en || {})[key];
    if (text == null) return key;
    if (vars) {
      text = text.replace(/\{(\w+)\}/g, function (match, name) {
        return Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : match;
      });
    }
    return text;
  }

  function bi(zhText, enText) {
    return lang === "zh" ? zhText : enText;
  }

  function hasKey(key) {
    var dict = CATALOG.DICT[lang] || {};
    return dict[key] != null;
  }

  function tOr(key, fallback) {
    return hasKey(key) ? t(key) : (fallback != null ? String(fallback) : key);
  }

  function applyStaticI18n(root) {
    var scope = root || document;
    each(scope.querySelectorAll("[data-i18n]"), function (node) {
      node.textContent = t(node.getAttribute("data-i18n"));
    });
    each(scope.querySelectorAll("[data-i18n-title]"), function (node) {
      node.setAttribute("title", t(node.getAttribute("data-i18n-title")));
    });
    each(scope.querySelectorAll("[data-i18n-aria]"), function (node) {
      node.setAttribute("aria-label", t(node.getAttribute("data-i18n-aria")));
    });
    each(scope.querySelectorAll("[data-i18n-placeholder]"), function (node) {
      node.setAttribute("placeholder", t(node.getAttribute("data-i18n-placeholder")));
    });
  }

  function syncLangSwitch() {
    each(document.querySelectorAll("#langSwitch button"), function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-lang") === lang ? "true" : "false");
    });
  }

  function setLanguage(next) {
    if (!CATALOG.DICT[next] || next === lang) return;
    lang = next;
    try { localStorage.setItem(LANG_KEY, next); } catch (_e) { /* private mode */ }
    document.documentElement.lang = (CATALOG.LANG_HTML && CATALOG.LANG_HTML[next]) || next;
    document.title = t("app.title");
    applyStaticI18n(document);
    syncLangSwitch();
    renderRail();
    renderRailFoot();
    var titleNode = $("#pageTitle");
    if (titleNode && VIEW_DEFS[state.view]) titleNode.textContent = t(VIEW_DEFS[state.view].title);
    renderView();
  }

  /* ---------- theme ---------- */
  function currentTheme() {
    return document.documentElement.getAttribute("data-theme") || "dark";
  }

  function setTheme(theme, persist) {
    document.documentElement.setAttribute("data-theme", theme === "light" ? "light" : "dark");
    if (persist) {
      try { localStorage.setItem(THEME_KEY, theme); } catch (_e) { /* private mode */ }
    }
  }

  function initTheme() {
    var stored = null;
    try { stored = localStorage.getItem(THEME_KEY); } catch (_e) { stored = null; }
    if (stored === "light" || stored === "dark") {
      setTheme(stored, false);
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
      setTheme("light", false);
    }
  }

  function toggleTheme() {
    setTheme(currentTheme() === "dark" ? "light" : "dark", true);
  }

  /* ---------- state ---------- */
  var state = {
    view: "overview",
    params: new URLSearchParams(),
    status: null,
    config: null,
    health: "loading",
    demo: false,
    authRequired: false,
    renderToken: 0,
    pendingCandidates: null
  };

  var VIEW_DEFS = {
    overview: { icon: "layers", title: "nav.overview", render: viewOverview },
    memories: { icon: "database", title: "nav.memories", render: viewMemories },
    recall: { icon: "search", title: "nav.recall", render: viewRecall },
    graph: { icon: "graph", title: "nav.graph", render: viewGraph },
    guardrails: { icon: "shield", title: "nav.guardrails", render: viewGuardrails },
    candidates: { icon: "inbox", title: "nav.candidates", render: viewCandidates },
    context: { icon: "sliders", title: "nav.context", render: viewContext },
    directory: { icon: "folder", title: "nav.directory", render: viewDirectory },
    activity: { icon: "clock", title: "nav.activity", render: viewActivity },
    settings: { icon: "settings", title: "nav.settings", render: viewSettings }
  };

  /* ---------- tiny dom / format helpers ---------- */
  function $(selector, root) {
    return (root || document).querySelector(selector);
  }

  function $$(selector, root) {
    return Array.prototype.slice.call((root || document).querySelectorAll(selector));
  }

  function each(list, fn) {
    Array.prototype.forEach.call(list || [], fn);
  }

  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (ch) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch];
    });
  }

  function icon(name, cls) {
    return '<svg class="ic' + (cls ? " " + cls : "") + '" aria-hidden="true"><use href="#i-' + name + '"></use></svg>';
  }

  function fmtNum(value) {
    var n = Number(value);
    if (!isFinite(n)) return "0";
    return n.toLocaleString(lang === "zh" ? "zh-CN" : "en-US");
  }

  function fmtBytes(bytes) {
    var n = Number(bytes) || 0;
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + " KB";
    if (n < 1024 * 1024 * 1024) return (n / (1024 * 1024)).toFixed(1) + " MB";
    return (n / (1024 * 1024 * 1024)).toFixed(2) + " GB";
  }

  function toDate(value) {
    if (value == null || value === "") return null;
    if (typeof value === "number") {
      if (!isFinite(value) || value <= 0) return null;
      return new Date(value > 1e12 ? value : value * 1000);
    }
    var d = new Date(value);
    return isNaN(d.getTime()) ? null : d;
  }

  function fmtTime(value) {
    var d = toDate(value);
    if (!d) return t("common.never");
    return d.toLocaleString(lang === "zh" ? "zh-CN" : "en-US", {
      year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit"
    });
  }

  function fmtDate(value) {
    var d = toDate(value);
    if (!d) return t("common.never");
    return d.toLocaleDateString(lang === "zh" ? "zh-CN" : "en-US", {
      year: "numeric", month: "2-digit", day: "2-digit"
    });
  }

  function ago(value) {
    var d = toDate(value);
    if (!d) return t("common.never");
    var seconds = Math.max(0, (Date.now() - d.getTime()) / 1000);
    if (seconds < 60) return bi(Math.round(seconds) + " 秒前", Math.round(seconds) + "s ago");
    if (seconds < 3600) return bi(Math.round(seconds / 60) + " 分钟前", Math.round(seconds / 60) + "m ago");
    if (seconds < 86400) return bi(Math.round(seconds / 3600) + " 小时前", Math.round(seconds / 3600) + "h ago");
    return bi(Math.round(seconds / 86400) + " 天前", Math.round(seconds / 86400) + "d ago");
  }

  function fmtDuration(ms) {
    var n = Number(ms) || 0;
    if (n < 1000) return n + " ms";
    return (n / 1000).toFixed(2) + " s";
  }

  function shortId(id, size) {
    var text = String(id || "");
    var n = size || 10;
    return text.length > n + 2 ? text.slice(0, n) + "…" : text;
  }

  function parseTags(value) {
    return String(value || "")
      .split(/[,，\s]+/)
      .map(function (tag) { return tag.trim(); })
      .filter(Boolean);
  }

  function clamp(n, low, high) {
    return Math.max(low, Math.min(high, n));
  }

  function pct(part, whole) {
    var w = Number(whole) || 0;
    if (w <= 0) return 0;
    return clamp((Number(part) || 0) / w * 100, 0, 100);
  }

  function debounce(fn, wait) {
    var timer = null;
    return function () {
      var args = arguments;
      var self = this;
      clearTimeout(timer);
      timer = setTimeout(function () { fn.apply(self, args); }, wait);
    };
  }

  function numOrNull(value) {
    if (value === "" || value == null) return null;
    var n = Number(value);
    return isFinite(n) ? n : null;
  }

  /* ---------- api ---------- */
  function ApiError(message, status, body) {
    this.name = "ApiError";
    this.message = message || t("error.generic");
    this.status = status || 0;
    this.body = body || null;
  }
  ApiError.prototype = Object.create(Error.prototype);
  ApiError.prototype.constructor = ApiError;

  async function api(path, opts) {
    opts = opts || {};
    var method = String(opts.method || "GET").toUpperCase();
    if (state.demo) return demoRequest(path, method, opts);
    var headers = Object.assign({ Accept: "application/json" }, opts.headers || {});
    if (method !== "GET" && method !== "HEAD") {
      headers["X-Tiermem-Requested-With"] = "XMLHttpRequest";
    }
    var res;
    try {
      res = await fetch(path, Object.assign({}, opts, {
        method: method,
        headers: headers,
        credentials: "same-origin"
      }));
    } catch (cause) {
      throw new ApiError(t("error.network"), 0, null);
    }
    var text = await res.text();
    var data = null;
    if (text) {
      try { data = JSON.parse(text); } catch (_e) { data = null; }
    }
    if (res.status === 401) {
      state.authRequired = true;
      var banner = $("#authBanner");
      if (banner) banner.hidden = false;
      throw new ApiError(t("error.unauthorized"), 401, data);
    }
    if (!res.ok) {
      var message = data && (data.error || data.message);
      throw new ApiError(message || t("error.http", { status: res.status }), res.status, data);
    }
    return data;
  }

  async function apiText(path, opts) {
    opts = opts || {};
    var method = String(opts.method || "GET").toUpperCase();
    if (state.demo) return demoTextRequest(path, method, opts);
    var headers = Object.assign({}, opts.headers || {});
    if (method !== "GET" && method !== "HEAD") {
      headers["X-Tiermem-Requested-With"] = "XMLHttpRequest";
    }
    var res;
    try {
      res = await fetch(path, Object.assign({}, opts, {
        method: method,
        headers: headers,
        credentials: "same-origin"
      }));
    } catch (cause) {
      throw new ApiError(t("error.network"), 0, null);
    }
    var text = await res.text();
    if (res.status === 401) {
      state.authRequired = true;
      var banner = $("#authBanner");
      if (banner) banner.hidden = false;
      throw new ApiError(t("error.unauthorized"), 401, null);
    }
    if (!res.ok) {
      var message = t("error.http", { status: res.status });
      try {
        var parsed = JSON.parse(text);
        if (parsed && (parsed.error || parsed.message)) message = parsed.error || parsed.message;
      } catch (_e) { /* not json */ }
      throw new ApiError(message, res.status, null);
    }
    return {
      text: text,
      contentType: res.headers.get("content-type") || "",
      filename: filenameFromDisposition(res.headers.get("content-disposition") || "")
    };
  }

  function filenameFromDisposition(value) {
    var match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(String(value || ""));
    return match ? decodeURIComponent(match[1]) : "";
  }

  async function downloadFile(path, fallbackName) {
    if (state.demo) {
      toast(bi("演示模式不会下载真实文件。", "Demo mode does not download real files."), "warn");
      return;
    }
    try {
      var res = await fetch(path, { credentials: "same-origin", headers: { Accept: "*/*" } });
      if (res.status === 401) {
        state.authRequired = true;
        var banner = $("#authBanner");
        if (banner) banner.hidden = false;
        throw new ApiError(t("error.unauthorized"), 401, null);
      }
      if (!res.ok) throw new ApiError(t("error.http", { status: res.status }), res.status, null);
      var blob = await res.blob();
      var name = filenameFromDisposition(res.headers.get("content-disposition") || "") || fallbackName || "download";
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = name;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(function () { URL.revokeObjectURL(url); }, 4000);
    } catch (err) {
      toast(err.message || t("error.generic"), "error");
    }
  }

  /* ---------- toasts ---------- */
  function toast(message, kind) {
    var host = $("#toasts");
    if (!host) return;
    var node = document.createElement("div");
    node.className = "toast" + (kind === "error" ? " toast-err" : kind === "warn" ? " toast-warn" : "");
    node.innerHTML = icon(kind === "error" || kind === "warn" ? "alert" : "check") + "<span>" + esc(message) + "</span>";
    host.appendChild(node);
    requestAnimationFrame(function () { node.classList.add("show"); });
    setTimeout(function () {
      node.classList.remove("show");
      setTimeout(function () { node.remove(); }, 340);
    }, 3600);
  }

  /* ---------- layered surfaces (drawer / modal) ---------- */
  var layerFocus = { drawer: null, modal: null };
  var drawerTimer = null;
  var modalTimer = null;
  var modalCancelHook = null;

  function openDrawer(opts) {
    var root = $("#drawerLayer");
    if (!root) return;
    opts = opts || {};
    clearTimeout(drawerTimer);
    root.hidden = false;
    root.innerHTML =
      '<div class="drawer-scrim" data-layer-close></div>' +
      '<aside class="drawer" role="dialog" aria-modal="true" aria-labelledby="drawerTitle">' +
        '<header class="drawer-head">' +
          '<div class="drawer-head-text">' +
            '<div class="drawer-title" id="drawerTitle">' + esc(opts.title || "") + "</div>" +
            (opts.sub ? '<div class="drawer-sub">' + esc(opts.sub) + "</div>" : "") +
          "</div>" +
          '<button type="button" class="icon-btn" data-layer-close aria-label="' + esc(t("a11y.close")) + '">' + icon("x") + "</button>" +
        "</header>" +
        '<div class="drawer-body">' + (opts.body || "") + "</div>" +
        (opts.foot ? '<footer class="drawer-foot">' + opts.foot + "</footer>" : "") +
      "</aside>";
    layerFocus.drawer = document.activeElement;
    requestAnimationFrame(function () { root.classList.add("open"); });
    setTimeout(function () {
      var focusable = root.querySelector(".drawer-body input, .drawer-body textarea, .drawer-body select, .drawer-foot .btn-primary, .drawer-foot button");
      if (focusable) focusable.focus();
    }, 70);
    if (typeof opts.onMount === "function") opts.onMount(root);
  }

  function closeDrawer() {
    var root = $("#drawerLayer");
    if (!root || root.hidden) return;
    root.classList.remove("open");
    clearTimeout(drawerTimer);
    drawerTimer = setTimeout(function () {
      root.hidden = true;
      root.innerHTML = "";
      if (layerFocus.drawer && layerFocus.drawer.focus) layerFocus.drawer.focus();
      layerFocus.drawer = null;
    }, 340);
  }

  function openModal(opts) {
    var root = $("#modalLayer");
    if (!root) return;
    opts = opts || {};
    clearTimeout(modalTimer);
    modalCancelHook = null;
    root.hidden = false;
    root.innerHTML =
      '<div class="modal-scrim" data-layer-close></div>' +
      '<div class="modal" role="dialog" aria-modal="true" aria-labelledby="modalTitle">' +
        '<div class="modal-head"><div class="modal-title" id="modalTitle">' + esc(opts.title || "") + "</div>" +
          '<div class="grow"></div><button type="button" class="icon-btn" data-layer-close aria-label="' + esc(t("a11y.close")) + '">' + icon("x") + "</button></div>" +
        '<div class="modal-body">' + (opts.body || "") + "</div>" +
        (opts.foot ? '<div class="modal-foot">' + opts.foot + "</div>" : "") +
      "</div>";
    layerFocus.modal = document.activeElement;
    requestAnimationFrame(function () { root.classList.add("open"); });
    setTimeout(function () {
      var focusable = root.querySelector(".modal-foot .btn-primary, .modal-foot button, .modal-body input, .modal-body textarea");
      if (focusable) focusable.focus();
    }, 70);
    if (typeof opts.onMount === "function") opts.onMount(root);
  }

  function closeModal() {
    var root = $("#modalLayer");
    if (!root || root.hidden) return;
    var hook = modalCancelHook;
    modalCancelHook = null;
    root.classList.remove("open");
    clearTimeout(modalTimer);
    modalTimer = setTimeout(function () {
      root.hidden = true;
      root.innerHTML = "";
      if (layerFocus.modal && layerFocus.modal.focus) layerFocus.modal.focus();
      layerFocus.modal = null;
    }, 220);
    if (hook) hook();
  }

  function confirmDialog(opts) {
    opts = opts || {};
    return new Promise(function (resolve) {
      var settled = false;
      function settle(value) {
        if (settled) return;
        settled = true;
        modalCancelHook = null;
        closeModal();
        resolve(value);
      }
      openModal({
        title: opts.title || t("common.confirm"),
        body: opts.body || "",
        foot:
          '<button type="button" class="btn" data-modal-cancel>' + esc(t("common.cancel")) + "</button>" +
          '<button type="button" class="btn ' + (opts.danger ? "btn-danger" : "btn-primary") + '" data-modal-ok>' +
          esc(opts.confirm || t("common.confirm")) + "</button>",
        onMount: function (root) {
          var cancel = root.querySelector("[data-modal-cancel]");
          var ok = root.querySelector("[data-modal-ok]");
          if (cancel) cancel.addEventListener("click", function () { settle(false); });
          if (ok) ok.addEventListener("click", function () { settle(true); });
        }
      });
      modalCancelHook = function () {
        if (settled) return;
        settled = true;
        resolve(false);
      };
    });
  }

  /* ---------- rail ---------- */
  function navGroups() {
    return [
      { label: "nav.group.console", items: ["overview", "memories", "recall"] },
      { label: "nav.group.governance", items: ["graph", "guardrails", "candidates", "context"] },
      { label: "nav.group.system", items: ["directory", "activity", "settings"] }
    ];
  }

  function navItem(id) {
    var def = VIEW_DEFS[id];
    if (!def) return "";
    var active = state.view === id;
    var count = null;
    if (id === "memories" && state.status && state.status.stats) count = state.status.stats.total;
    if (id === "candidates" && state.pendingCandidates != null) count = state.pendingCandidates;
    return '<a class="nav-item' + (active ? " active" : "") + '" href="#/' + id + '"' +
      (active ? ' aria-current="page"' : "") + ">" +
      icon(def.icon) +
      "<span>" + esc(t(def.title)) + "</span>" +
      (count != null ? '<span class="nav-count">' + esc(fmtNum(count)) + "</span>" : "") +
      "</a>";
  }

  function renderRail() {
    var nav = $("#railNav");
    if (!nav) return;
    nav.innerHTML = navGroups().map(function (group) {
      return '<div class="nav-group">' +
        '<div class="nav-label">' + esc(t(group.label)) + "</div>" +
        group.items.map(navItem).join("") +
        "</div>";
    }).join("");
  }

  function renderRailFoot() {
    var foot = $("#railFoot");
    if (!foot) return;
    var dotClass = "dot-idle";
    var label = t("common.loading");
    if (state.health === "online") {
      dotClass = "dot-ok";
      var mode = state.status && state.status.embedding && state.status.embedding.enabled
        ? bi("语义检索", "semantic recall")
        : bi("关键词检索", "keyword recall");
      label = t("overview.health.online") + " · " + mode;
    } else if (state.health === "demo") {
      dotClass = "dot-warn";
      label = bi("演示数据 · 未连接服务", "Demo data · service offline");
    } else if (state.health === "auth") {
      dotClass = "dot-warn";
      label = t("auth.title");
    } else if (state.health === "offline") {
      dotClass = "dot-err";
      label = t("overview.health.offline");
    }
    var build = "TIERMEM CORE";
    if (state.status) {
      build = "v" + state.status.version + " · " + (state.status.stats && state.status.stats.fts5 ? "FTS5" : "LIKE") +
        (state.status.config && state.status.config.v3_acl_mode ? " · ACL " + state.status.config.v3_acl_mode : "");
    }
    foot.innerHTML =
      '<div class="rail-health"><span class="dot ' + dotClass + '"></span>' +
      '<span class="rail-health-text">' + esc(label) + "</span></div>" +
      '<div class="rail-build">' + esc(build) + "</div>";
  }

  function closeRail() {
    var rail = $("#rail");
    var scrim = $("#railScrim");
    var toggle = $("#btnRail");
    if (rail) rail.classList.remove("open");
    if (scrim) scrim.hidden = true;
    if (toggle) toggle.setAttribute("aria-expanded", "false");
  }

  function toggleRail() {
    var rail = $("#rail");
    var scrim = $("#railScrim");
    var toggle = $("#btnRail");
    if (!rail) return;
    var open = !rail.classList.contains("open");
    rail.classList.toggle("open", open);
    if (scrim) scrim.hidden = !open;
    if (toggle) toggle.setAttribute("aria-expanded", open ? "true" : "false");
  }

  /* ---------- router ---------- */
  function parseRoute() {
    var raw = String(location.hash || "").replace(/^#\/?/, "");
    var parts = raw.split("?");
    var name = parts[0] || "overview";
    if (!VIEW_DEFS[name]) name = "overview";
    var params = new URLSearchParams(parts[1] || "");
    return { view: name, params: params };
  }

  function navigate(view, params) {
    var search = new URLSearchParams();
    if (params) {
      Object.keys(params).forEach(function (key) {
        if (params[key] != null && params[key] !== "") search.set(key, params[key]);
      });
    }
    var qs = search.toString();
    location.hash = "#/" + view + (qs ? "?" + qs : "");
  }

  function replaceParams(view, params) {
    var search = new URLSearchParams(params || {});
    var qs = search.toString();
    var next = "#/" + view + (qs ? "?" + qs : "");
    if (location.hash !== next) {
      history.replaceState(null, "", next);
      state.params = new URLSearchParams(search);
    }
  }

  function onRouteChange() {
    var route = parseRoute();
    state.view = route.view;
    state.params = route.params;
    var title = $("#pageTitle");
    var crumb = $("#crumb");
    if (title) title.textContent = t(VIEW_DEFS[state.view].title);
    if (crumb) crumb.textContent = "TierMem";
    renderRail();
    closeRail();
    renderView();
  }

  async function renderView() {
    var root = $("#view");
    if (!root) return;
    var token = ++state.renderToken;
    var def = VIEW_DEFS[state.view];
    root.innerHTML = viewLoading();
    try {
      await def.render(root, state.params, token);
    } catch (err) {
      if (token !== state.renderToken) return;
      root.innerHTML = pageHead({
        eyebrow: "app.brandSub",
        desc: viewDesc(state.view)
      }) + errorState(err, function () { renderView(); });
    }
  }

  function viewDesc(viewName) {
    var map = {
      overview: "overview.desc",
      memories: "memories.desc",
      recall: "recall.desc",
      graph: "graph.desc",
      guardrails: "guardrails.desc",
      candidates: "candidates.desc",
      context: "context.desc",
      directory: "directory.desc",
      activity: "activity.desc",
      settings: "settings.desc"
    };
    return map[viewName] || "";
  }

  function isStale(token) {
    return token !== state.renderToken;
  }

  /* ---------- shared presentational helpers ---------- */
  var codeSeq = 0;
  var fieldSeq = 0;

  function viewLoading() {
    return '<div class="skeleton" aria-busy="true">' +
      '<div class="sk-line w-40"></div><div class="sk-line w-80"></div>' +
      '<div class="sk-card"></div><div class="sk-line w-60"></div></div>';
  }

  function spinnerRow(label) {
    return '<div class="loading-row"><span class="spinner"></span><span>' + esc(label || t("common.loading")) + "</span></div>";
  }

  function emptyState(opts) {
    opts = opts || {};
    return '<div class="empty">' +
      '<div class="empty-icon">' + icon(opts.icon || "inbox") + "</div>" +
      '<div class="empty-title">' + esc(opts.title || t("common.noResults")) + "</div>" +
      (opts.desc ? '<div class="empty-desc">' + esc(opts.desc) + "</div>" : "") +
      (opts.action || "") +
      "</div>";
  }

  function errorState(err) {
    var status = err && err.status;
    var message = err && err.message ? err.message : t("error.generic");
    return '<div class="error-box">' + icon("alert") +
      '<div class="grow"><strong>' + esc(t("error.title")) + "</strong>" +
      "<div>" + esc(message) + "</div>" +
      (status ? '<div class="hint-inline mono">HTTP ' + esc(status) + "</div>" : "") +
      '<button type="button" class="btn btn-sm" data-retry>' + icon("refresh") + esc(t("common.retry")) + "</button>" +
      "</div></div>";
  }

  function pageHead(opts) {
    opts = opts || {};
    return '<header class="view-head">' +
      '<div class="view-head-main">' +
        '<div class="eyebrow">' + esc(t(opts.eyebrow || "app.brandSub")) + "</div>" +
        (opts.title ? '<h2 class="view-title">' + esc(opts.title) + "</h2>" : "") +
        (opts.desc ? '<p class="view-desc">' + esc(t(opts.desc)) + "</p>" : "") +
      "</div>" +
      (opts.actions ? '<div class="view-actions">' + opts.actions + "</div>" : "") +
      "</header>";
  }

  function panel(opts) {
    opts = opts || {};
    return '<section class="panel' + (opts.cls ? " " + opts.cls : "") + '">' +
      '<header class="panel-head">' +
        (opts.index ? '<span class="panel-index">' + esc(opts.index) + "</span>" : "") +
        '<h2 class="panel-title">' + (opts.icon ? icon(opts.icon) : "") + esc(opts.title || "") + "</h2>" +
        (opts.sub ? '<span class="panel-sub">' + esc(opts.sub) + "</span>" : "") +
        '<div class="grow"></div>' +
        (opts.actions ? '<div class="panel-actions">' + opts.actions + "</div>" : "") +
      "</header>" +
      '<div class="panel-body' + (opts.flush ? " flush" : "") + '">' + (opts.body || "") + "</div>" +
      "</section>";
  }

  function chip(label, cls, ic) {
    return '<span class="chip ' + (cls || "") + '">' + (ic ? icon(ic) : "") + esc(label) + "</span>";
  }

  function scopeChip(scope) {
    var key = String(scope || "").toLowerCase();
    var map = {
      global: ["chip-global", "globe"],
      project: ["chip-project", "folder"],
      agent: ["chip-agent", "cpu"]
    };
    var entry = map[key];
    if (!entry) return chip(key || t("common.unknown"), "chip-quiet");
    return chip(t("scope." + key), entry[0], entry[1]);
  }

  function severityChip(severity) {
    var key = String(severity || "hard").toLowerCase();
    var map = { hard: "chip-hard", soft: "chip-soft", info: "chip-info" };
    var label = ["hard", "soft", "info"].indexOf(key) >= 0 ? t("severity." + key) : key;
    return chip(label, map[key] || "chip-quiet", "shield");
  }

  function candidateStatusChip(status) {
    var key = String(status || "").toLowerCase();
    var map = { pending: "chip-warn", approved: "chip-ok", rejected: "chip-danger" };
    var label = ["pending", "approved", "rejected"].indexOf(key) >= 0 ? t("candStatus." + key) : key;
    return chip(label, map[key] || "chip-quiet", "inbox");
  }

  function statusChip(status, kind) {
    var key = String(status || "").toLowerCase();
    var cls = key === "active" || key === "ok" || key === "enabled" ? "chip-ok"
      : key === "inactive" || key === "disabled" || key === "archived" ? "chip-quiet"
      : key === "error" || key === "failed" ? "chip-danger" : "chip-info";
    return chip(key || t("common.unknown"), cls, kind || "dot");
  }

  function tagChips(tags, max) {
    var list = Array.isArray(tags) ? tags : parseTags(tags);
    var shown = max && list.length > max ? list.slice(0, max) : list;
    return shown.map(function (tag) { return chip(tag, "chip-tag", "tag"); }).join("") +
      (max && list.length > max ? chip("+" + (list.length - max), "chip-quiet") : "");
  }

  function kvList(entries) {
    var rows = (entries || []).filter(Boolean).map(function (entry) {
      var value = entry[3] ? String(entry[1]) : esc(entry[1]);
      return '<div class="kv"><span class="kv-k">' + esc(entry[0]) + '</span>' +
        '<span class="kv-v' + (entry[2] ? " mono" : "") + '">' + value + "</span></div>";
    });
    if (!rows.length) return '<div class="hint-inline">' + esc(t("common.none")) + "</div>";
    return '<div class="kv-list">' + rows.join("") + "</div>";
  }

  function codeBlock(text, opts) {
    opts = opts || {};
    var id = "code-" + (++codeSeq);
    return '<pre class="code' + (opts.tall ? " tall" : "") + '" id="' + id + '">' + esc(text) + "</pre>" +
      (opts.copy === false ? "" :
        '<div class="code-actions"><button type="button" class="btn btn-sm btn-ghost" data-copy-target="' + id + '">' +
        icon("copy") + esc(t("common.copy")) + "</button></div>");
  }

  function notice(kind, iconName, html) {
    return '<div class="notice' + (kind ? " notice-" + kind : "") + '">' + icon(iconName || "info") +
      "<div>" + html + "</div></div>";
  }

  function meterRow(label, value, max, color, valueText) {
    var width = pct(value, max || 1).toFixed(1);
    return '<div class="meter"><span class="meter-label">' + esc(label) + "</span>" +
      '<span class="meter-track"><span class="meter-fill" style="width:' + width + "%;background:" + color + '"></span></span>' +
      '<span class="meter-val">' + esc(valueText == null ? value : valueText) + "</span></div>";
  }

  function fieldHtml(opts) {
    var id = opts.id || "f-" + (++fieldSeq);
    var control = String(opts.control || "").replace(/%ID%/g, id);
    return '<div class="field' + (opts.span ? " span-2" : "") + '">' +
      '<label for="' + id + '">' + esc(opts.label || "") +
      (opts.required ? ' <span class="label-req">*</span>' : "") + "</label>" +
      control +
      (opts.hint ? '<div class="help">' + esc(opts.hint) + "</div>" : "") +
      "</div>";
  }

  function formValues(form) {
    var out = {};
    each(form.elements, function (input) {
      if (!input.name) return;
      if (input.type === "checkbox") out[input.name] = input.checked;
      else if (input.type === "radio") { if (input.checked) out[input.name] = input.value; }
      else out[input.name] = input.value;
    });
    return out;
  }

  function setBtnBusy(btn, busy, busyLabel) {
    if (!btn) return;
    if (busy) {
      if (btn._label == null) btn._label = btn.innerHTML;
      btn.disabled = true;
      btn.innerHTML = '<span class="spinner"></span>' + esc(busyLabel || t("common.loading"));
    } else {
      btn.disabled = false;
      if (btn._label != null) { btn.innerHTML = btn._label; btn._label = null; }
    }
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        var area = document.createElement("textarea");
        area.value = text;
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        document.execCommand("copy");
        area.remove();
      }
      toast(t("common.copied"));
    } catch (_e) {
      toast(t("common.copyFailed"), "error");
    }
  }

  function tabsBar(tabs, current, baseHref) {
    return '<div class="tabs" role="tablist">' + tabs.map(function (tab) {
      var active = tab.id === current;
      return '<a class="tab' + (active ? " active" : "") + '" role="tab" aria-selected="' + (active ? "true" : "false") +
        '" href="' + baseHref + tab.id + '">' +
        (tab.icon ? icon(tab.icon) : "") + esc(t(tab.label)) +
        (tab.count != null ? ' <span class="tab-count">' + esc(tab.count) + "</span>" : "") +
        "</a>";
    }).join("") + "</div>";
  }

  function tabParam(params, ids, fallback) {
    var value = params.get("tab");
    return ids.indexOf(value) >= 0 ? value : fallback;
  }

  function tableHtml(columns, rows, opts) {
    opts = opts || {};
    if (!rows || !rows.length) {
      return emptyState(opts.empty || { title: t("common.noResults"), icon: "inbox" });
    }
    return '<div class="table-wrap"><table class="table' + (opts.compact ? " table-compact" : "") + '">' +
      "<thead><tr>" + columns.map(function (col) {
        return "<th" + (col.cls ? ' class="' + col.cls + '"' : "") + ">" + esc(col.label) + "</th>";
      }).join("") + "</tr></thead><tbody>" +
      rows.map(function (row) {
        return "<tr>" + columns.map(function (col) {
          var content = col.render ? col.render(row) : esc(row[col.key]);
          return "<td" + (col.cls ? ' class="' + col.cls + '"' : "") + ">" + content + "</td>";
        }).join("") + "</tr>";
      }).join("") + "</tbody></table></div>";
  }

  function statPill(label, value) {
    return '<span class="stat-pill">' + esc(label) + " <b>" + esc(value) + "</b></span>";
  }

  function memoItem(item) {
    var tags = tagChips(item.tags || [], 4);
    var flags = "";
    if (item.valid_until) flags += chip(t("mem.historical"), "chip-quiet", "clock");
    if (item.archived) flags += chip(t("mem.archived"), "chip-quiet", "folder");
    var importance = clamp(Number(item.importance || 0), 0, 1);
    return '<div class="memo" tabindex="0" role="button" data-memo-id="' + esc(item.id) +
      '" aria-label="' + esc(t("mem.open")) + '">' +
      '<div class="memo-main">' +
        '<div class="memo-text">' + esc(item.text) + "</div>" +
        '<div class="memo-meta">' + scopeChip(item.scope) +
          (item.project ? chip(item.project, "chip-quiet", "folder") : "") +
          (item.agent ? chip(item.agent, "chip-quiet", "cpu") : "") +
          tags + flags +
          '<span class="memo-time">' + esc(ago(item.updated_at || item.created_at)) + "</span>" +
          '<span class="memo-id">' + esc(shortId(item.id, 14)) + "</span>" +
        "</div>" +
      "</div>" +
      '<div class="memo-side">' +
        '<div class="importance" title="importance">' +
          '<span class="importance-track"><span class="importance-fill" style="display:block;width:' + (importance * 100).toFixed(0) + '%"></span></span>' +
          "<span>" + importance.toFixed(2) + "</span></div>" +
        (item.has_embedding ? chip(t("mem.embedded"), "chip-quiet", "spark") : "") +
        '<button type="button" class="icon-btn icon-btn-danger" data-memo-delete="' + esc(item.id) +
          '" aria-label="' + esc(t("common.delete")) + '">' + icon("trash") + "</button>" +
      "</div>" +
      "</div>";
  }

  function bindMemoList(root, byId, onChanged) {
    each(root.querySelectorAll("[data-memo-id]"), function (node) {
      if (node._bound) return;
      node._bound = true;
      var open = function () {
        openMemoryDetail(byId[node.getAttribute("data-memo-id")], onChanged);
      };
      node.addEventListener("click", function (event) {
        if (event.target.closest("[data-memo-delete]")) return;
        open();
      });
      node.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(); }
      });
    });
    each(root.querySelectorAll("[data-memo-delete]"), function (btn) {
      if (btn._bound) return;
      btn._bound = true;
      btn.addEventListener("click", function (event) {
        event.stopPropagation();
        var id = btn.getAttribute("data-memo-delete");
        confirmDialog({
          title: t("mem.deleteConfirmTitle"),
          body: '<p>' + esc(t("mem.deleteConfirmBody")) + '</p><div class="hint-inline mono" style="margin-top:8px">' + esc(id) + "</div>",
          confirm: t("common.delete"),
          danger: true
        }).then(async function (ok) {
          if (!ok) return;
          try {
            await api("/api/memories/" + encodeURIComponent(id), { method: "DELETE" });
            toast(t("mem.deleted"));
            if (typeof onChanged === "function") onChanged();
          } catch (err) { toast(err.message, "error"); }
        });
      });
    });
  }

  /* ---------- overview ---------- */
  async function viewOverview(root, params, token) {
    var head = pageHead({
      eyebrow: "overview.eyebrow",
      desc: "overview.desc",
      actions: '<button type="button" class="btn" data-action="open-memories">' +
        icon("database") + esc(t("nav.memories")) + "</button>"
    });
    try {
      var results = await Promise.all([
        api("/api/status"),
        api("/api/graph").catch(function () { return null; }),
        api("/api/lint").catch(function () { return null; }),
        api("/api/memories?scope=all&limit=5").catch(function () { return null; }),
        api("/api/guardrails?include_inactive=1").catch(function () { return null; }),
        api("/api/buffer/status").catch(function () { return null; })
      ]);
      if (isStale(token)) return;
      var status = results[0];
      state.status = status;
      state.health = state.demo ? "demo" : "online";
      renderRailFoot();
      root.innerHTML = head + renderOverview(status, results[1], results[2], results[3], results[4], results[5]);
      var go = root.querySelector('[data-action="open-memories"]');
      if (go) go.addEventListener("click", function () { navigate("memories"); });
      var recentAll = root.querySelector('[data-action="recent-all"]');
      if (recentAll) recentAll.addEventListener("click", function () { navigate("memories"); });
      var openDir = root.querySelector('[data-action="open-directory"]');
      if (openDir) openDir.addEventListener("click", function () { navigate("directory"); });
      var recentById = {};
      ((results[3] && results[3].items) || []).forEach(function (item) { recentById[item.id] = item; });
      bindMemoList(root, recentById, function () { renderView(); });
    } catch (err) {
      if (isStale(token)) return;
      root.innerHTML = head + errorState(err);
    }
  }

  function renderOverview(status, graph, lint, recent, guards, buffer) {
    var stats = status.stats || {};
    var byScope = stats.by_scope || {};
    var guardrailItems = (guards && (guards.guardrails || guards.items)) || [];
    var activeGuardrails = graph && graph.guardrail_counts
      ? Number(graph.guardrail_counts.active || 0)
      : guardrailItems.filter(function (g) { return g.status === "active" && !g.valid_until; }).length;
    var guardrailHits = guardrailItems.reduce(function (sum, g) { return sum + (Number(g.hit_count) || 0); }, 0);
    var kpis = [
      { label: t("overview.kpi.total"), value: fmtNum(stats.total), sub: t("overview.kpi.totalSub"), tone: "tone-signal" },
      { label: t("overview.kpi.active"), value: fmtNum(stats.active), sub: t("overview.kpi.activeSub") },
      { label: t("overview.kpi.historical"), value: fmtNum(stats.historical), sub: t("overview.kpi.historicalSub") },
      { label: t("overview.kpi.edges"), value: fmtNum(stats.kg_edges), sub: t("overview.kpi.edgesSub") },
      { label: t("overview.kpi.guardrails"), value: fmtNum(activeGuardrails), sub: t("overview.kpi.guardrailsSub", { n: fmtNum(guardrailHits) }) },
      { label: t("overview.kpi.db"), value: fmtBytes(stats.db_size), sub: stats.fts5 ? t("overview.kpi.dbSub") : t("overview.kpi.dbSubOff") }
    ];
    var kpiHtml = '<div class="kpis">' + kpis.map(function (kpi) {
      return '<div class="kpi' + (kpi.tone ? " " + kpi.tone : "") + '">' +
        '<div class="kpi-label">' + esc(kpi.label) + "</div>" +
        '<div class="kpi-value">' + esc(kpi.value) + "</div>" +
        '<div class="kpi-sub">' + esc(kpi.sub) + "</div></div>";
    }).join("") + "</div>";

    var strata = panel({
      index: "01",
      title: t("overview.panel.strata"),
      sub: t("overview.panel.strataSub"),
      body: strataBar(byScope) +
        '<div class="stat-strip" style="margin-top:14px">' +
        statPill(t("overview.meta.projects"), fmtNum(stats.projects)) +
        statPill(t("overview.meta.agents"), fmtNum(stats.agents)) +
        statPill(t("overview.meta.latest"), stats.latest ? ago(stats.latest) : t("common.never")) +
        "</div>"
    });

    var mixValues = graph && graph.guardrail_counts && graph.guardrail_counts.by_severity
      ? graph.guardrail_counts.by_severity
      : guardrailItems.reduce(function (acc, g) {
        var key = String(g.severity || "hard").toLowerCase();
        acc[key] = (acc[key] || 0) + 1;
        return acc;
      }, {});
    var mixMax = Math.max(1, Number(mixValues.hard || 0), Number(mixValues.soft || 0), Number(mixValues.info || 0));
    var guardPanel = panel({
      index: "02",
      title: t("overview.panel.guardrails"),
      sub: t("overview.panel.guardrailsSub"),
      body: (guardrailItems.length || graph) ?
        '<div class="meters">' +
        meterRow(t("severity.hard"), Number(mixValues.hard || 0), mixMax, "var(--danger)") +
        meterRow(t("severity.soft"), Number(mixValues.soft || 0), mixMax, "var(--copper)") +
        meterRow(t("severity.info"), Number(mixValues.info || 0), mixMax, "var(--sky)") +
        "</div>" +
        '<div class="hr"></div>' +
        kvList([
          [t("overview.guardrail.total"), graph && graph.guardrail_counts ? graph.guardrail_counts.total : guardrailItems.length],
          [t("overview.guardrail.active"), activeGuardrails],
          [bi("累计命中", "Total hits"), fmtNum(guardrailHits)]
        ]) :
        emptyState({ title: t("overview.guardrail.none"), icon: "shield" })
    });

    var recentItems = (recent && recent.items) || [];
    var recentPanel = panel({
      index: "03",
      title: t("overview.panel.recent"),
      actions: '<button type="button" class="btn btn-sm btn-ghost" data-action="recent-all">' +
        esc(t("overview.panel.recentAction")) + icon("arrow-right") + "</button>",
      flush: true,
      body: recentItems.length
        ? '<div class="memo-list">' + recentItems.map(memoItem).join("") + "</div>"
        : emptyState({ title: t("mem.emptyTitle"), desc: t("mem.emptyDesc"), icon: "database" })
    });

    var lintRows = lint ? [
      ["overview.lint.orphans", lint.orphan_entity_count],
      ["overview.lint.long", lint.long_prose_memory_count],
      ["overview.lint.missing", lint.missing_source_ref_count],
      ["overview.lint.stale", lint.stale_guardrail_count],
      ["overview.lint.dupes", lint.duplicate_entity_candidate_count]
    ] : [];
    var lintTotal = lintRows.reduce(function (sum, row) { return sum + (Number(row[1]) || 0); }, 0);
    var lintPanel = panel({
      index: "04",
      title: t("overview.panel.lint"),
      body: !lint
        ? emptyState({ title: t("error.title"), icon: "alert" })
        : lintTotal === 0
          ? notice("signal", "check", "<strong>" + esc(t("overview.lint.clean")) + "</strong>")
          : '<div class="stack-sm">' + lintRows.map(function (row) {
            return '<div class="between"><span class="row-tight">' +
              icon(Number(row[1]) ? "alert" : "check") +
              "<span>" + esc(t(row[0])) + "</span></span>" +
              chip(String(row[1] || 0), Number(row[1]) ? "chip-warn" : "chip-quiet") + "</div>";
          }).join("") + "</div>" +
          '<div class="form-actions"><button type="button" class="btn btn-sm" data-action="open-directory">' +
          icon("folder") + esc(t("overview.lint.open")) + "</button></div>"
    });

    var identity = status.identity || {};
    var config = status.config || {};
    var bufferCount = buffer && buffer.buffer_count != null ? fmtNum(buffer.buffer_count) : "—";
    var runtimePanel = panel({
      index: "05",
      title: t("overview.panel.runtime"),
      body: kvList([
        [t("overview.runtime.version"), status.version || "—"],
        [t("overview.runtime.embedding"), status.embedding && status.embedding.enabled ? t("overview.runtime.embeddingOn") : t("overview.runtime.embeddingOff")],
        [t("overview.runtime.fts"), stats.fts5 ? t("common.on") : t("common.off")],
        [t("overview.runtime.acl"), config.v3_acl_mode || "off"],
        [t("overview.runtime.buffer"), bufferCount],
        [t("overview.runtime.identity"), (identity.tenant_id || "—") + " · " + (identity.agent_id || "—")]
      ])
    });

    return kpiHtml +
      '<div class="grid grid-2">' + strata + guardPanel + "</div>" +
      '<div class="grid grid-2 section-gap">' + recentPanel + "</div>" +
      '<div class="grid grid-3 section-gap">' + lintPanel + runtimePanel + "</div>";
  }

  function strataBar(byScope) {
    byScope = byScope || {};
    var entries = [
      { key: "global", color: "var(--gold)" },
      { key: "project", color: "var(--sky)" },
      { key: "agent", color: "var(--jade)" }
    ];
    var total = entries.reduce(function (sum, entry) { return sum + (Number(byScope[entry.key]) || 0); }, 0);
    var x = 0;
    var rects = entries.map(function (entry) {
      var width = total > 0 ? (Number(byScope[entry.key]) || 0) / total * 100 : (entry.key === "agent" ? 100 : 0);
      var rect = width > 0
        ? '<rect x="' + x.toFixed(3) + '" y="0" width="' + width.toFixed(3) + '" height="14" fill="' + entry.color + '"></rect>'
        : "";
      x += width;
      return rect;
    }).join("");
    return '<div class="strata">' +
      '<svg class="strata-svg" viewBox="0 0 100 14" preserveAspectRatio="none" role="img" aria-label="scope distribution">' +
      rects + "</svg>" +
      '<div class="strata-legend">' + entries.map(function (entry) {
        return "<span><i class=\"strata-swatch\" style=\"background:" + entry.color + '"></i>' +
          esc(t("scope." + entry.key)) + " <b>" + fmtNum(byScope[entry.key] || 0) + "</b></span>";
      }).join("") + "</div></div>";
  }

  /* ---------- memories ---------- */
  async function viewMemories(root, params, token) {
    var filters = {
      q: params.get("q") || "",
      scope: ["all", "global", "project", "agent"].indexOf(params.get("scope")) >= 0 ? params.get("scope") : "all",
      project: params.get("project") || "",
      agent: params.get("agent") || "",
      historical: params.get("historical") === "1"
    };
    var head = pageHead({
      eyebrow: "memories.eyebrow",
      desc: "memories.desc",
      actions: '<button type="button" class="btn btn-primary" data-action="add-memory">' +
        icon("plus") + esc(t("mem.add")) + "</button>"
    });
    var query = new URLSearchParams();
    if (filters.q) query.set("query", filters.q);
    query.set("scope", filters.scope);
    if (filters.project) query.set("project", filters.project);
    if (filters.agent) query.set("agent", filters.agent);
    if (filters.historical) query.set("include_historical", "1");
    query.set("limit", "50");
    query.set("offset", "0");

    try {
      var data = await api("/api/memories?" + query.toString());
      if (isStale(token)) return;
      var items = data.items || [];
      var total = Number(data.total || items.length);
      var byId = {};
      items.forEach(function (item) { byId[item.id] = item; });
      var body =
        '<div class="toolbar">' +
          '<form class="row grow" data-filter-form style="flex:1 1 auto">' +
            '<div class="inline-search"><svg class="ic"><use href="#i-search"></use></svg>' +
              '<input class="input" name="q" value="' + esc(filters.q) + '" placeholder="' + esc(t("mem.searchPlaceholder")) + '">' +
            "</div>" +
            '<select class="select" name="scope" aria-label="' + esc(t("common.scope")) + '">' +
              ["all", "global", "project", "agent"].map(function (key) {
                return '<option value="' + key + '"' + (filters.scope === key ? " selected" : "") + ">" + esc(t("scope." + key)) + "</option>";
              }).join("") +
            "</select>" +
            '<input class="input input-mono" name="project" value="' + esc(filters.project) + '" placeholder="' + esc(t("common.project")) + '" style="max-width:140px">' +
            '<input class="input input-mono" name="agent" value="' + esc(filters.agent) + '" placeholder="' + esc(t("common.agent")) + '" style="max-width:140px">' +
            '<label class="check"><input type="checkbox" name="historical"' + (filters.historical ? " checked" : "") + ">" +
              esc(t("mem.includeHistorical")) + "</label>" +
            '<button type="submit" class="btn btn-sm">' + icon("filter") + esc(t("common.apply")) + "</button>" +
            '<button type="button" class="btn btn-sm btn-ghost" data-filter-reset>' + esc(t("common.reset")) + "</button>" +
          "</form>" +
          '<span class="count-pill accent">' + esc(t("mem.totalCount", { n: fmtNum(total) })) + "</span>" +
        "</div>" +
        (items.length
          ? '<div class="memo-list" id="memoList">' + items.map(memoItem).join("") + "</div>" +
            '<div class="list-foot"><span class="hint-inline">' +
              esc(t("mem.showing", { shown: fmtNum(items.length), total: fmtNum(total) })) + "</span>" +
              '<button type="button" class="btn btn-sm" data-load-more' + (items.length >= total ? " disabled" : "") + ">" +
              icon("chevron-down") + esc(t("mem.loadMore")) + "</button></div>"
          : emptyState({
            icon: "database",
            title: filters.q || filters.project || filters.agent ? t("mem.emptySearch") : t("mem.emptyTitle"),
            desc: filters.q || filters.project || filters.agent ? t("mem.emptySearchDesc") : t("mem.emptyDesc"),
            action: '<button type="button" class="btn" data-action="add-memory">' + icon("plus") + esc(t("mem.add")) + "</button>"
          }));

      root.innerHTML = head + panel({ title: t("nav.memories"), flush: true, body: body });

      bindMemoList(root, byId, function () { renderView(); });
      var form = root.querySelector("[data-filter-form]");
      if (form) {
        form.addEventListener("submit", function (event) {
          event.preventDefault();
          var values = formValues(form);
          navigate("memories", {
            q: values.q, scope: values.scope, project: values.project,
            agent: values.agent, historical: values.historical ? "1" : ""
          });
        });
      }
      var reset = root.querySelector("[data-filter-reset]");
      if (reset) reset.addEventListener("click", function () { navigate("memories"); });
      each(root.querySelectorAll('[data-action="add-memory"]'), function (btn) {
        btn.addEventListener("click", function () { openMemoryForm(function () { renderView(); }); });
      });
      var more = root.querySelector("[data-load-more]");
      if (more) {
        more.addEventListener("click", async function () {
          setBtnBusy(more, true, t("common.loading"));
          var next = new URLSearchParams(query);
          next.set("offset", String(items.length));
          try {
            var page = await api("/api/memories?" + next.toString());
            var pageItems = page.items || [];
            pageItems.forEach(function (item) { byId[item.id] = item; });
            var list = $("#memoList");
            if (list) list.insertAdjacentHTML("beforeend", pageItems.map(memoItem).join(""));
            items = items.concat(pageItems);
            total = Number(page.total || total);
            var foot = root.querySelector(".list-foot .hint-inline");
            if (foot) foot.textContent = t("mem.showing", { shown: fmtNum(items.length), total: fmtNum(total) });
            if (!pageItems.length || items.length >= total) { more.disabled = true; }
            bindMemoList(root, byId, function () { renderView(); });
          } catch (err) {
            toast(err.message, "error");
          } finally {
            setBtnBusy(more, false);
          }
        });
      }
    } catch (err) {
      if (isStale(token)) return;
      root.innerHTML = head + errorState(err);
    }
  }

  function openMemoryForm(onSaved) {
    var body =
      '<form data-memory-form class="form-grid">' +
        fieldHtml({
          label: t("mem.form.text"), required: true, span: true,
          hint: t("mem.form.textHint"),
          control: '<textarea class="textarea" id="%ID%" name="text" rows="5" placeholder="' +
            esc(t("mem.form.textPlaceholder")) + '"></textarea>'
        }) +
        fieldHtml({
          label: t("common.scope"),
          hint: t("mem.form.scopeHint"),
          control: '<select class="select" id="%ID%" name="scope">' +
            ["agent", "project", "global"].map(function (key) {
              return '<option value="' + key + '">' + esc(t("scope." + key)) + "</option>";
            }).join("") + "</select>"
        }) +
        fieldHtml({ label: t("common.project"), control: '<input class="input input-mono" id="%ID%" name="project" placeholder="project-id">' }) +
        fieldHtml({ label: t("common.agent"), control: '<input class="input input-mono" id="%ID%" name="agent" placeholder="agent-id">' }) +
        fieldHtml({ label: t("mem.form.tags"), control: '<input class="input tag-input" id="%ID%" name="tags" placeholder="ops, production">' }) +
        fieldHtml({ label: t("mem.form.dedupeKey"), hint: t("mem.form.dedupeHint"), control: '<input class="input input-mono" id="%ID%" name="dedupe_key">' }) +
        fieldHtml({ label: t("mem.form.related"), control: '<input class="input input-mono" id="%ID%" name="related_to">' }) +
        fieldHtml({ label: t("mem.form.entity"), control: '<input class="input input-mono" id="%ID%" name="entity">' }) +
        fieldHtml({ label: t("mem.form.attr"), control: '<input class="input input-mono" id="%ID%" name="attr">' }) +
        fieldHtml({ label: t("mem.form.val"), control: '<input class="input input-mono" id="%ID%" name="val">' }) +
        fieldHtml({ label: t("mem.form.sourceRef"), control: '<input class="input input-mono" id="%ID%" name="source_ref">' }) +
        fieldHtml({ label: t("mem.form.importance"), control: '<input class="input" id="%ID%" name="importance" type="number" min="0" max="1" step="0.05" value="0.5">' }) +
        fieldHtml({ label: t("mem.form.ttl"), control: '<input class="input" id="%ID%" name="ttl_days" type="number" min="0" step="1">' }) +
      "</form>";

    openDrawer({
      title: t("mem.add"),
      sub: t("memories.eyebrow"),
      body: body,
      foot: '<button type="button" class="btn" data-cancel>' + esc(t("common.cancel")) + "</button>" +
        '<button type="button" class="btn btn-primary" data-save>' + icon("save") + esc(t("mem.form.save")) + "</button>",
      onMount: function (root) {
        var form = root.querySelector("[data-memory-form]");
        var save = root.querySelector("[data-save]");
        root.querySelector("[data-cancel]").addEventListener("click", closeDrawer);
        save.addEventListener("click", async function () {
          var values = formValues(form);
          if (!values.text || !values.text.trim()) {
            toast(t("mem.form.requiredText"), "warn");
            var area = form.querySelector('[name="text"]');
            if (area) area.focus();
            return;
          }
          var payload = {
            text: values.text.trim(),
            scope: values.scope,
            tags: parseTags(values.tags)
          };
          if (values.project) payload.project = values.project.trim();
          if (values.agent) payload.agent = values.agent.trim();
          if (values.dedupe_key) payload.dedupe_key = values.dedupe_key.trim();
          if (values.related_to) payload.related_to = parseTags(values.related_to);
          if (values.entity) payload.entity = values.entity.trim();
          if (values.attr) payload.attr = values.attr.trim();
          if (values.val) payload.val = values.val.trim();
          if (values.source_ref) payload.source_ref = values.source_ref.trim();
          if (values.importance !== "") {
            var importance = numOrNull(values.importance);
            if (importance != null) payload.importance = clamp(importance, 0, 1);
          }
          var ttl = numOrNull(values.ttl_days);
          if (ttl != null) payload.ttl_days = ttl;
          setBtnBusy(save, true, t("common.saving"));
          try {
            var result = await api("/api/memories", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload)
            });
            toast(result && result.action === "updated" ? t("mem.updated") : t("mem.created"));
            closeDrawer();
            if (typeof onSaved === "function") onSaved(result);
          } catch (err) {
            toast(err.message, "error");
            setBtnBusy(save, false);
          }
        });
      }
    });
  }

  function openMemoryDetail(item, onChanged) {
    if (!item) return;
    var flags = [];
    if (item.valid_until) flags.push(chip(t("mem.historical"), "chip-quiet", "clock"));
    if (item.archived) flags.push(chip(t("mem.archived"), "chip-quiet", "folder"));
    var body =
      '<div class="stack-sm">' +
        '<div class="pre-wrap" style="font-size:var(--fs-md);line-height:1.65">' + esc(item.text) + "</div>" +
        '<div class="chip-row">' + scopeChip(item.scope) +
          (item.project ? chip(item.project, "chip-quiet", "folder") : "") +
          (item.agent ? chip(item.agent, "chip-quiet", "cpu") : "") +
          tagChips(item.tags || []) + flags.join("") +
          (item.has_embedding ? chip(t("mem.embedded"), "chip-quiet", "spark") : "") +
        "</div>" +
      "</div>" +
      '<div class="detail-block"><div class="detail-title">' + esc(t("mem.detailMeta")) + "</div>" +
        kvList([
          [t("common.id"), item.id, true],
          [t("common.createdAt"), fmtTime(item.created_at)],
          [t("common.updatedAt"), fmtTime(item.updated_at)],
          [bi("访问次数", "Access count"), fmtNum(item.access_count)],
          [t("mem.revision", { n: item.revision || 1 })],
          [t("common.user"), item.user_id || "—"],
          [t("common.tenant"), item.tenant_id || "—"],
          [t("settings.defaults.project"), item.project || "—"],
          [t("settings.defaults.agent"), item.agent || "—"],
          [t("mem.form.entity"), item.entity || "—"],
          [t("mem.form.attr"), item.attr || "—"],
          [t("mem.form.val"), item.val || "—"],
          [t("mem.form.sourceRef"), item.source_ref || "—"],
          [t("mem.form.dedupeKey"), item.dedupe_key || "—"],
          [t("mem.form.ttl"), item.ttl_days != null ? item.ttl_days : "—"],
          [t("guardrails.validFrom"), item.valid_from ? fmtTime(item.valid_from) : "—"],
          [t("guardrails.validUntil"), item.valid_until ? fmtTime(item.valid_until) : "—"],
          [t("common.kind"), item.layer || "L1"],
          [t("common.source"), item.visibility || "team"]
        ]) +
      "</div>" +
      '<div class="detail-block"><div class="detail-title">' + esc(t("mem.metaJson")) + "</div>" +
        codeBlock(JSON.stringify(item.meta || {}, null, 2), { tall: true }) +
      "</div>";

    openDrawer({
      title: t("mem.detailTitle"),
      sub: item.id,
      body: body,
      foot: '<button type="button" class="btn btn-sm" data-copy-text>' + icon("copy") + esc(t("mem.copyText")) + "</button>" +
        '<button type="button" class="btn btn-sm" data-copy-id>' + icon("copy") + esc(t("mem.copyId")) + "</button>" +
        '<div class="grow"></div>' +
        '<button type="button" class="btn btn-sm btn-danger" data-delete>' + icon("trash") + esc(t("common.delete")) + "</button>",
      onMount: function (root) {
        root.querySelector("[data-copy-text]").addEventListener("click", function () { copyText(item.text); });
        root.querySelector("[data-copy-id]").addEventListener("click", function () { copyText(item.id); });
        root.querySelector("[data-delete]").addEventListener("click", function () {
          confirmDialog({
            title: t("mem.deleteConfirmTitle"),
            body: '<p>' + esc(t("mem.deleteConfirmBody")) + '</p><div class="hint-inline mono" style="margin-top:8px">' + esc(item.id) + "</div>",
            confirm: t("common.delete"),
            danger: true
          }).then(async function (ok) {
            if (!ok) return;
            try {
              await api("/api/memories/" + encodeURIComponent(item.id), { method: "DELETE" });
              toast(t("mem.deleted"));
              closeDrawer();
              if (typeof onChanged === "function") onChanged();
            } catch (err) { toast(err.message, "error"); }
          });
        });
      }
    });
  }

  /* ---------- recall ---------- */
  async function viewRecall(root, params, token) {
    var head = pageHead({ eyebrow: "recall.eyebrow", desc: "recall.desc" });
    var form =
      '<form data-recall-form class="form-grid">' +
        fieldHtml({
          label: t("recall.form.query"), required: true, span: true,
          control: '<textarea class="textarea" id="%ID%" name="query" rows="3" placeholder="' +
            esc(t("recall.form.queryPlaceholder")) + '"></textarea>'
        }) +
        fieldHtml({
          label: t("common.scope"),
          control: '<select class="select" id="%ID%" name="scope">' +
            ["agent", "project", "global"].map(function (key) {
              return '<option value="' + key + '">' + esc(t("scope." + key)) + "</option>";
            }).join("") + "</select>"
        }) +
        fieldHtml({ label: t("common.project"), control: '<input class="input input-mono" id="%ID%" name="project">' }) +
        fieldHtml({ label: t("common.agent"), control: '<input class="input input-mono" id="%ID%" name="agent">' }) +
        fieldHtml({ label: t("recall.form.limit"), control: '<input class="input" id="%ID%" name="limit" type="number" min="1" max="100" value="6">' }) +
        fieldHtml({ label: t("recall.form.maxItems"), control: '<input class="input" id="%ID%" name="max_items" type="number" min="1" max="100">' }) +
        fieldHtml({ label: t("recall.form.maxChars"), control: '<input class="input" id="%ID%" name="max_chars" type="number" min="1" max="1000000">' }) +
        fieldHtml({
          label: t("common.filter"),
          control: '<label class="check"><input type="checkbox" id="%ID%" name="include_historical">' +
            esc(t("recall.form.includeHistorical")) + "</label>"
        }) +
        '<div class="span-2 form-actions"><button type="submit" class="btn btn-primary">' +
          icon("search") + esc(t("recall.run")) + "</button></div>" +
      "</form>";

    root.innerHTML = head + panel({ index: "01", title: t("nav.recall"), body: form }) +
      '<div id="recallResults" class="section-gap">' +
        emptyState({ icon: "search", title: t("recall.emptyTitle"), desc: t("recall.emptyDesc") }) +
      "</div>";

    var formEl = root.querySelector("[data-recall-form]");
    var submit = formEl.querySelector('[type="submit"]');
    formEl.addEventListener("submit", async function (event) {
      event.preventDefault();
      var values = formValues(formEl);
      if (!values.query || !values.query.trim()) {
        toast(t("common.required"), "warn");
        return;
      }
      var payload = {
        query: values.query.trim(),
        scope: values.scope,
        limit: clamp(Number(values.limit) || 6, 1, 100)
      };
      if (values.project) payload.project = values.project.trim();
      if (values.agent) payload.agent = values.agent.trim();
      var maxItems = numOrNull(values.max_items);
      var maxChars = numOrNull(values.max_chars);
      if (maxItems != null) payload.max_items = maxItems;
      if (maxChars != null) payload.max_chars = maxChars;
      payload.include_historical = !!values.include_historical;
      setBtnBusy(submit, true, t("recall.running"));
      try {
        var data = await api("/api/recall", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        var host = $("#recallResults");
        if (host) host.innerHTML = renderRecallResults(data);
      } catch (err) {
        var host2 = $("#recallResults");
        if (host2) host2.innerHTML = errorState(err);
      } finally {
        setBtnBusy(submit, false);
      }
    });
  }

  function renderRecallResults(data) {
    data = data || {};
    var hits = data.hits || [];
    var budget = data.budget || {};
    var acl = data.acl || {};
    var filtered = data.filtered_out || {};
    var maxByDim = {};
    hits.forEach(function (hit) {
      var breakdown = hit.score_breakdown || {};
      Object.keys(breakdown).forEach(function (key) {
        maxByDim[key] = Math.max(maxByDim[key] || 0, Math.abs(Number(breakdown[key]) || 0));
      });
    });
    var flags = chip(t("recall.results", { n: hits.length }), "chip-signal", "search");
    flags += data.embedding ? chip(t("recall.embeddingUsed"), "chip-ok", "spark") : chip(t("recall.embeddingOff"), "chip-quiet", "terminal");
    if (data.vector_fallback) flags += chip(t("recall.vectorFallback"), "chip-warn", "alert");
    flags += chip(t("recall.aclMode") + ": " + (acl.mode || "off"), "chip-info", "lock");

    var filteredRows = Object.keys(filtered).filter(function (key) { return Number(filtered[key]) > 0; })
      .map(function (key) { return [key, fmtNum(filtered[key])]; });

    var budgetPanel = panel({
      index: "02",
      title: t("recall.budget"),
      body: '<div class="meters">' +
          meterRow(t("common.total"), Number(budget.used_items) || 0, Math.max(1, Number(budget.max_items) || 1), "var(--signal)", (budget.used_items || 0) + " / " + (budget.max_items == null ? "∞" : budget.max_items)) +
          meterRow(t("common.chars"), Number(budget.used_chars) || 0, Math.max(1, Number(budget.max_chars) || 1), "var(--sky)", fmtNum(budget.used_chars || 0) + " / " + (budget.max_chars == null ? "∞" : fmtNum(budget.max_chars))) +
        "</div>" +
        '<div class="hr"></div>' +
        kvList([
          [bi("已用", "Used"), t("recall.budgetUsed", { items: budget.used_items || 0, chars: fmtNum(budget.used_chars || 0) })],
          [bi("被截断", "Truncated"), t("recall.budgetTruncated", { items: budget.truncated_items || 0, chars: budget.truncated_chars || 0 })],
          [t("common.source"), (budget.item_source || "request") + " / " + (budget.char_source || "none")]
        ])
    });

    var aclPanel = panel({
      index: "03",
      title: t("recall.aclMode"),
      body: kvList([
        [t("common.status"), acl.mode || "off"],
        [t("common.agent"), acl.agent_id || "—"],
        [t("common.limit"), (acl.max_layer || "L2") + " · " + (acl.scopes || []).join(", ")],
        [bi("已登记智能体", "Known agent"), acl.known_agent ? t("common.yes") : t("common.no")],
        [t("common.kind"), (acl.read_only ? t("common.disabled") : t("common.enabled")) + " · " + (acl.can_propose ? bi("可提交", "propose") : bi("只读", "read"))],
        [t("recall.aclFiltered"), fmtNum(acl.filtered || 0)],
        [t("recall.aclWould"), fmtNum(acl.would_filter || 0)]
      ]) +
        (filteredRows.length
          ? '<div class="detail-block"><div class="detail-title">' + esc(t("recall.filtered")) + "</div>" +
            kvList(filteredRows) + "</div>"
          : "")
    });

    var hitsHtml;
    if (!hits.length) {
      hitsHtml = emptyState({ icon: "search", title: t("recall.noHitsTitle"), desc: t("recall.noHitsDesc") });
    } else {
      hitsHtml = hits.map(function (hit, index) {
        return hitCard(hit, index, maxByDim);
      }).join("");
    }

    return '<div class="stack">' +
      '<div class="chip-row">' + flags + "</div>" +
      '<div class="grid grid-2">' + budgetPanel + aclPanel + "</div>" +
      '<div>' + hitsHtml + "</div>" +
      "</div>";
  }

  function hitCard(hit, index, maxByDim) {
    var breakdown = hit.score_breakdown || {};
    var dims = ["lex", "cos", "decay", "importance", "access_boost", "kg_boost"];
    var colorMap = {
      lex: "var(--signal)", cos: "var(--sky)", decay: "var(--copper)",
      importance: "var(--jade)", access_boost: "var(--gold)", kg_boost: "var(--violet)"
    };
    var meters = dims.filter(function (key) { return breakdown[key] != null; }).map(function (key) {
      var value = Number(breakdown[key]) || 0;
      return meterRow(t("recall.breakdown." + key), value, Math.max(0.0001, maxByDim[key] || 0), colorMap[key], value.toFixed(3));
    }).join("");
    return '<div class="hit">' +
      '<div class="hit-head">' +
        '<span class="hit-rank">#' + (index + 1) + "</span>" +
        '<span class="hit-score">' + (Number(hit.score) || 0).toFixed(4) + "</span>" +
        '<div class="grow"></div>' + scopeChip(hit.scope) +
        (hit.project ? chip(hit.project, "chip-quiet", "folder") : "") +
        (hit.agent ? chip(hit.agent, "chip-quiet", "cpu") : "") +
      "</div>" +
      '<div class="hit-body">' +
        "<div>" +
          '<div class="hit-text">' + esc(hit.text) + "</div>" +
          '<div class="hit-meta">' +
            tagChips(hit.tags || [], 5) +
            "<span>" + esc(fmtTime(hit.updated_at || hit.created_at)) + "</span>" +
            "<span>·</span><span>" + esc(t("common.id")) + " " + esc(shortId(hit.id, 12)) + "</span>" +
          "</div>" +
        "</div>" +
        '<div class="hit-meters"><div class="meters">' + meters + "</div></div>" +
      "</div></div>";
  }

  /* ---------- knowledge graph ---------- */
  var GRAPH_KIND_COLORS = {
    person: "var(--sky)", agent: "var(--violet)", service: "var(--jade)",
    project: "var(--gold)", tool: "var(--copper)", database: "var(--rose)",
    concept: "var(--signal)", unknown: "var(--muted)"
  };

  function graphKindColor(kind) {
    return GRAPH_KIND_COLORS[String(kind || "unknown").toLowerCase()] || "var(--muted)";
  }

  async function viewGraph(root, params, token) {
    var head = pageHead({
      eyebrow: "graph.eyebrow",
      desc: "graph.desc",
      actions: '<button type="button" class="btn btn-primary" data-action="add-fact">' +
        icon("plus") + esc(t("graph.addFact")) + "</button>"
    });
    try {
      var data = await api("/api/graph");
      if (isStale(token)) return;
      var selectedKey = params.get("node") || "";
      root.innerHTML = head + panel({
        flush: true,
        title: t("nav.graph"),
        actions: '<span class="count-pill" data-graph-nodes>' + esc(t("graph.nodes", { n: data.nodes ? data.nodes.length : 0 })) + "</span>" +
          '<span class="count-pill" data-graph-edges>' + esc(t("graph.edges", { n: data.edges ? data.edges.length : 0 })) + "</span>",
        body: '<div class="toolbar">' +
            '<div class="inline-search"><svg class="ic"><use href="#i-search"></use></svg>' +
              '<input class="input" data-graph-filter placeholder="' + esc(t("graph.filterPlaceholder")) + '"></div>' +
            '<button type="button" class="btn btn-sm btn-ghost" data-graph-reset>' + icon("refresh") + esc(t("graph.reset")) + "</button>" +
          "</div>" +
          '<div class="graph-layout">' +
            '<div class="graph-canvas" data-graph-canvas>' +
              '<svg class="graph-svg" viewBox="0 0 900 520" preserveAspectRatio="xMidYMid meet" role="img"></svg>' +
              '<div class="graph-zoom">' +
                '<button type="button" class="icon-btn" data-zoom-in aria-label="' + esc(t("graph.zoomIn")) + '">' + icon("plus") + "</button>" +
                '<button type="button" class="icon-btn" data-zoom-out aria-label="' + esc(t("graph.zoomOut")) + '">' + icon("minus") + "</button>" +
              "</div>" +
              '<div class="graph-hint">' + esc(t("graph.hint")) + "</div>" +
            "</div>" +
            '<aside class="graph-side" data-graph-side></aside>' +
          "</div>"
      });
      each(root.querySelectorAll('[data-action="add-fact"]'), function (btn) {
        btn.addEventListener("click", function () { openFactForm(function () { renderView(); }); });
      });
      initGraph(root, data, selectedKey);
    } catch (err) {
      if (isStale(token)) return;
      root.innerHTML = head + errorState(err);
    }
  }

  function initGraph(root, data, selectedKey) {
    var nodes = (data.nodes || []).slice();
    var edges = (data.edges || []).slice();
    var canvas = root.querySelector("[data-graph-canvas]");
    var svg = canvas.querySelector(".graph-svg");
    var side = root.querySelector("[data-graph-side]");
    var filterInput = root.querySelector("[data-graph-filter]");
    var reset = root.querySelector("[data-graph-reset]");
    var scale = 1;
    var tx = 0;
    var ty = 0;
    var selected = selectedKey || "";
    var capped = false;

    side.innerHTML = emptyState({ icon: "graph", title: t("graph.sideEmpty"), desc: "" });

    function visibleData() {
      var filter = String(filterInput.value || "").trim().toLowerCase();
      var filteredNodes = nodes.filter(function (node) {
        if (!filter) return true;
        return String(node.canonical_key || "").toLowerCase().indexOf(filter) >= 0 ||
          String(node.name || "").toLowerCase().indexOf(filter) >= 0 ||
          String(node.kind || "").toLowerCase().indexOf(filter) >= 0;
      });
      var kept = {};
      filteredNodes.forEach(function (node) { kept[node.canonical_key] = true; });
      var filteredEdges = edges.filter(function (edge) {
        var inSet = kept[edge.src_entity] && kept[edge.dst_entity];
        if (!inSet) return false;
        if (!filter) return true;
        return String(edge.relation || "").toLowerCase().indexOf(filter) >= 0 ||
          String(edge.fact || "").toLowerCase().indexOf(filter) >= 0 ||
          String(edge.src_entity || "").toLowerCase().indexOf(filter) >= 0 ||
          String(edge.dst_entity || "").toLowerCase().indexOf(filter) >= 0;
      });
      capped = filteredNodes.length > 130;
      if (capped) {
        filteredNodes = filteredNodes.slice().sort(function (a, b) {
          return (Number(b.degree) || 0) - (Number(a.degree) || 0);
        }).slice(0, 130);
      }
      return { nodes: filteredNodes, edges: filteredEdges, capped: capped };
    }

    function layout(list, edgeList) {
      var width = 900;
      var height = 520;
      var positions = {};
      var n = list.length;
      list.forEach(function (node, index) {
        var angle = (index / Math.max(1, n)) * Math.PI * 2;
        var radius = Math.min(width, height) * 0.34;
        positions[node.canonical_key] = {
          x: width / 2 + Math.cos(angle) * radius * (0.75 + (index % 5) * 0.09),
          y: height / 2 + Math.sin(angle) * radius * (0.75 + (index % 3) * 0.12),
          vx: 0, vy: 0
        };
      });
      var keys = Object.keys(positions);
      if (keys.length > 1) {
        for (var iter = 0; iter < 150; iter++) {
          var cooling = 1 - iter / 160;
          for (var i = 0; i < keys.length; i++) {
            for (var j = i + 1; j < keys.length; j++) {
              var a = positions[keys[i]];
              var b = positions[keys[j]];
              var dx = a.x - b.x;
              var dy = a.y - b.y;
              var dist2 = dx * dx + dy * dy || 0.01;
              var dist = Math.sqrt(dist2);
              var force = Math.min(9000 / dist2, 24) * cooling;
              var fx = (dx / dist) * force;
              var fy = (dy / dist) * force;
              a.vx += fx; a.vy += fy;
              b.vx -= fx; b.vy -= fy;
            }
          }
          edgeList.forEach(function (edge) {
            var a = positions[edge.src_entity];
            var b = positions[edge.dst_entity];
            if (!a || !b) return;
            var dx = b.x - a.x;
            var dy = b.y - a.y;
            var dist = Math.sqrt(dx * dx + dy * dy) || 0.01;
            var force = (dist - 96) * 0.028 * cooling;
            var fx = (dx / dist) * force;
            var fy = (dy / dist) * force;
            a.vx += fx; a.vy += fy;
            b.vx -= fx; b.vy -= fy;
          });
          keys.forEach(function (key) {
            var p = positions[key];
            p.vx += (width / 2 - p.x) * 0.012;
            p.vy += (height / 2 - p.y) * 0.012;
            p.x += clamp(p.vx, -8, 8);
            p.y += clamp(p.vy, -8, 8);
            p.vx *= 0.62;
            p.vy *= 0.62;
            p.x = clamp(p.x, 46, width - 46);
            p.y = clamp(p.y, 40, height - 40);
          });
        }
      }
      return positions;
    }

    var current = { nodes: [], edges: [], positions: {} };

    function draw() {
      var visible = visibleData();
      var positions = layout(visible.nodes, visible.edges);
      current = { nodes: visible.nodes, edges: visible.edges, positions: positions };
      if (!visible.nodes.length) {
        svg.innerHTML = '<g></g><foreignObject x="0" y="0" width="900" height="520">' +
          '<div xmlns="http://www.w3.org/1999/xhtml" class="graph-empty">' +
          "<div><strong>" + esc(t("graph.emptyTitle")) + "</strong><div>" + esc(t("graph.emptyDesc")) + "</div></div>" +
          "</div></foreignObject>";
        return;
      }
      var edgeHtml = visible.edges.map(function (edge, index) {
        var a = positions[edge.src_entity];
        var b = positions[edge.dst_entity];
        if (!a || !b) return "";
        var incident = selected && (edge.src_entity === selected || edge.dst_entity === selected);
        var cls = "graph-edge" + (incident ? " highlight" : selected ? " dimmed" : "");
        return '<line class="' + cls + '" data-edge-index="' + index + '" x1="' + a.x.toFixed(1) + '" y1="' + a.y.toFixed(1) +
          '" x2="' + b.x.toFixed(1) + '" y2="' + b.y.toFixed(1) + '"><title>' +
          esc(edge.src_entity + " · " + edge.relation + " · " + edge.dst_entity) + "</title></line>";
      }).join("");

      var nodeHtml = visible.nodes.map(function (node) {
        var position = positions[node.canonical_key];
        var degree = Number(node.degree) || 0;
        var radius = 6 + Math.min(degree, 10) * 1.1;
        var isSelected = node.canonical_key === selected;
        var neighbor = selected && visible.edges.some(function (edge) {
          return (edge.src_entity === selected && edge.dst_entity === node.canonical_key) ||
            (edge.dst_entity === selected && edge.src_entity === node.canonical_key);
        });
        var cls = "graph-node" + (isSelected ? " selected" : neighbor ? " neighbor" : selected ? " dimmed" : "");
        var label = shortId(node.name || node.canonical_key, 18);
        return '<g class="' + cls + '" data-node-key="' + esc(node.canonical_key) + '" transform="translate(' +
          position.x.toFixed(1) + "," + position.y.toFixed(1) + ')">' +
          "<title>" + esc(node.canonical_key) + "</title>" +
          '<circle r="' + radius.toFixed(1) + '" fill="' + graphKindColor(node.kind) + '"></circle>' +
          '<text y="' + (-radius - 5).toFixed(1) + '" text-anchor="middle">' + esc(label) + "</text></g>";
      }).join("");

      svg.innerHTML = '<g class="graph-viewport" transform="translate(' + tx.toFixed(1) + "," + ty.toFixed(1) + ") scale(" + scale.toFixed(3) + ')">' +
        edgeHtml + nodeHtml + "</g>";

      each(svg.querySelectorAll(".graph-node"), function (nodeEl) {
        nodeEl.addEventListener("click", function (event) {
          event.stopPropagation();
          selectNode(nodeEl.getAttribute("data-node-key"));
        });
      });
      var hintEl = canvas.querySelector(".graph-hint");
      if (hintEl) hintEl.textContent = t("graph.hint") + (capped ? " · " + bi("仅显示度数最高的 130 个节点", "showing top 130 nodes by degree") : "");
    }

    function applyTransform() {
      var viewport = svg.querySelector(".graph-viewport");
      if (viewport) viewport.setAttribute("transform", "translate(" + tx.toFixed(1) + "," + ty.toFixed(1) + ") scale(" + scale.toFixed(3) + ")");
    }

    function nodeByKey(key) {
      for (var i = 0; i < nodes.length; i++) if (nodes[i].canonical_key === key) return nodes[i];
      return null;
    }

    function selectNode(key) {
      selected = key || "";
      draw();
      if (!selected) {
        side.innerHTML = emptyState({ icon: "graph", title: t("graph.sideEmpty") });
        return;
      }
      var node = nodeByKey(selected) || { canonical_key: selected, name: selected, kind: "unknown" };
      side.innerHTML =
        '<div class="graph-side-head">' +
          '<div class="graph-side-title">' + esc(node.name || node.canonical_key) + "</div>" +
          '<div class="graph-side-sub">' + esc(node.canonical_key) + " · " + esc(node.kind || "unknown") + "</div>" +
        "</div>" +
        '<div class="graph-side-body">' +
          (node.summary ? '<div class="graph-side-section"><h4>' + esc(t("graph.summary")) + "</h4><div>" + esc(node.summary) + "</div></div>" : "") +
          '<div class="graph-side-section"><h4>' + esc(t("common.detail")) + "</h4>" +
            kvList([
              [t("graph.kind"), node.kind || "unknown"],
              [t("graph.status"), node.status || "active"],
              [t("graph.access"), fmtNum(node.access_count)],
              [t("graph.tenant"), node.tenant_id || (state.status && state.status.identity ? state.status.identity.tenant_id : "—")]
            ]) + "</div>" +
          '<div class="graph-side-section" data-impact-host>' + spinnerRow(t("graph.loadingImpact")) + "</div>" +
          '<div class="graph-side-section" data-guardrail-host></div>' +
          '<div class="graph-side-section"><h4>' + esc(t("graph.sources")) + "</h4>" +
            (node.source_ref ? '<div class="graph-item">' + esc(node.source_ref) + "</div>" : '<div class="graph-item">' + esc(t("graph.noSources")) + "</div>") +
          "</div>" +
        "</div>";
      loadImpact(selected, 1);
      loadEntityGuardrails(selected);
    }

    async function loadImpact(key, depth) {
      var host = side.querySelector("[data-impact-host]");
      if (!host) return;
      host.innerHTML = spinnerRow(t("graph.loadingImpact"));
      try {
        var impact = await api("/api/kg/impact/" + encodeURIComponent(key) + "?depth=" + depth);
        if (!host.isConnected) return;
        var neighbors = (impact.nodes || []).filter(function (node) { return node.canonical_key !== key; });
        var incidentEdges = (impact.edges || []).filter(function (edge) {
          return edge.src_entity === key || edge.dst_entity === key;
        });
        host.innerHTML = "<h4>" + esc(t("graph.impact")) + "</h4>" +
          '<div class="row-tight" style="margin-bottom:8px">' +
            [1, 2].map(function (d) {
              return '<button type="button" class="btn btn-sm' + (d === depth ? " btn-primary" : "") + '" data-depth="' + d + '">' +
                esc(t(d === 1 ? "graph.depth1" : "graph.depth2")) + "</button>";
            }).join("") +
          "</div>" +
          '<div class="chip-row" style="margin-bottom:8px">' +
            chip(t("graph.inbound") + " " + fmtNum(impact.inbound_count), "chip-info", "arrow-right") +
            chip(t("graph.outbound") + " " + fmtNum(impact.outbound_count), "chip-quiet", "arrow-right") +
          "</div>" +
          (neighbors.length
            ? neighbors.map(function (node) {
              return '<div class="graph-item"><span class="rel">d' + (node.depth || 1) + "</span> " +
                esc(node.name || node.canonical_key) + "</div>";
            }).join("")
            : '<div class="graph-item">' + esc(t("graph.neighbors")) + ": " + esc(t("common.none")) + "</div>") +
          "<h4 style=\"margin-top:10px\">" + esc(t("graph.edgesTitle")) + "</h4>" +
          (incidentEdges.length
            ? incidentEdges.map(function (edge) {
              var other = edge.src_entity === key ? edge.dst_entity : edge.src_entity;
              return '<div class="graph-item"><span class="rel">' + esc(edge.relation || "relates_to") + "</span> " +
                esc(other) + (edge.fact ? "<br><span class=\"muted\">" + esc(edge.fact) + "</span>" : "") + "</div>";
            }).join("")
            : '<div class="graph-item">' + esc(t("graph.noEdges")) + "</div>");
        each(host.querySelectorAll("[data-depth]"), function (btn) {
          btn.addEventListener("click", function () { loadImpact(key, Number(btn.getAttribute("data-depth")) || 1); });
        });
      } catch (err) {
        if (host.isConnected) host.innerHTML = "<h4>" + esc(t("graph.impact")) + "</h4>" + errorState(err);
      }
    }

    async function loadEntityGuardrails(key) {
      var host = side.querySelector("[data-guardrail-host]");
      if (!host) return;
      try {
        var result = await api("/api/guardrails?entity=" + encodeURIComponent(key));
        if (!host.isConnected) return;
        var list = result.guardrails || result.items || [];
        host.innerHTML = "<h4>" + esc(t("graph.guardrails")) + "</h4>" +
          (list.length
            ? list.map(function (guardrail) {
              return '<div class="graph-item">' + severityChip(guardrail.severity) + " " + esc(guardrail.rule) + "</div>";
            }).join("")
            : '<div class="graph-item">' + esc(t("graph.noGuardrails")) + "</div>");
      } catch (err) {
        if (host.isConnected) host.innerHTML = "<h4>" + esc(t("graph.guardrails")) + "</h4>" + errorState(err);
      }
    }

    filterInput.addEventListener("input", debounce(function () { draw(); }, 180));
    reset.addEventListener("click", function () {
      filterInput.value = "";
      selected = "";
      scale = 1; tx = 0; ty = 0;
      draw();
      side.innerHTML = emptyState({ icon: "graph", title: t("graph.sideEmpty") });
    });

    var zoomIn = root.querySelector("[data-zoom-in]");
    var zoomOut = root.querySelector("[data-zoom-out]");
    function zoom(factor) {
      scale = clamp(scale * factor, 0.35, 3);
      applyTransform();
    }
    if (zoomIn) zoomIn.addEventListener("click", function () { zoom(1.2); });
    if (zoomOut) zoomOut.addEventListener("click", function () { zoom(1 / 1.2); });

    canvas.addEventListener("wheel", function (event) {
      event.preventDefault();
      var rect = canvas.getBoundingClientRect();
      var sx = (event.clientX - rect.left) / rect.width * 900;
      var sy = (event.clientY - rect.top) / rect.height * 520;
      var factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
      var next = clamp(scale * factor, 0.35, 3);
      tx = sx - (sx - tx) * (next / scale);
      ty = sy - (sy - ty) * (next / scale);
      scale = next;
      applyTransform();
    }, { passive: false });

    var drag = null;
    canvas.addEventListener("pointerdown", function (event) {
      if (event.target.closest(".graph-node")) return;
      drag = { x: event.clientX, y: event.clientY, tx: tx, ty: ty };
      canvas.classList.add("dragging");
      if (canvas.setPointerCapture) canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", function (event) {
      if (!drag) return;
      var rect = canvas.getBoundingClientRect();
      tx = drag.tx + (event.clientX - drag.x) / rect.width * 900;
      ty = drag.ty + (event.clientY - drag.y) / rect.height * 520;
      applyTransform();
    });
    function endDrag() { drag = null; canvas.classList.remove("dragging"); }
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    draw();
    if (selected) selectNode(selected);
  }

  function openFactForm(onSaved) {
    var body =
      '<form data-fact-form class="form-grid">' +
        fieldHtml({ label: t("graph.fact.src"), required: true, control: '<input class="input input-mono" id="%ID%" name="src">' }) +
        fieldHtml({ label: t("graph.fact.dst"), required: true, control: '<input class="input input-mono" id="%ID%" name="dst">' }) +
        fieldHtml({ label: t("graph.fact.relation"), required: true, control: '<input class="input input-mono" id="%ID%" name="relation" placeholder="depends_on">' }) +
        fieldHtml({ label: t("graph.fact.fact"), required: true, span: true, control: '<textarea class="textarea" id="%ID%" name="fact" rows="3"></textarea>' }) +
        fieldHtml({ label: t("graph.fact.sourceRef"), control: '<input class="input input-mono" id="%ID%" name="source_ref">' }) +
        fieldHtml({ label: t("graph.fact.confidence"), control: '<input class="input" id="%ID%" name="confidence" type="number" min="0" max="1" step="0.05" value="0.8">' }) +
        fieldHtml({ label: t("graph.fact.srcKind"), control: '<input class="input input-mono" id="%ID%" name="src_kind" placeholder="service">' }) +
        fieldHtml({ label: t("graph.fact.dstKind"), control: '<input class="input input-mono" id="%ID%" name="dst_kind" placeholder="database">' }) +
      "</form>";
    openDrawer({
      title: t("graph.factTitle"),
      sub: t("graph.eyebrow"),
      body: body,
      foot: '<button type="button" class="btn" data-cancel>' + esc(t("common.cancel")) + "</button>" +
        '<button type="button" class="btn btn-primary" data-save>' + icon("save") + esc(t("graph.fact.save")) + "</button>",
      onMount: function (root) {
        var form = root.querySelector("[data-fact-form]");
        var save = root.querySelector("[data-save]");
        root.querySelector("[data-cancel]").addEventListener("click", closeDrawer);
        save.addEventListener("click", async function () {
          var values = formValues(form);
          if (!values.src.trim() || !values.dst.trim() || !values.relation.trim() || !values.fact.trim()) {
            toast(t("graph.fact.required"), "warn");
            return;
          }
          var payload = {
            src: values.src.trim(), dst: values.dst.trim(),
            relation: values.relation.trim(), fact: values.fact.trim()
          };
          if (values.source_ref) payload.source_ref = values.source_ref.trim();
          var confidence = numOrNull(values.confidence);
          if (confidence != null) payload.confidence = clamp(confidence, 0, 1);
          if (values.src_kind) payload.src_kind = values.src_kind.trim();
          if (values.dst_kind) payload.dst_kind = values.dst_kind.trim();
          setBtnBusy(save, true, t("common.saving"));
          try {
            await api("/api/kg/note_fact", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload)
            });
            toast(t("graph.fact.saved"));
            closeDrawer();
            if (typeof onSaved === "function") onSaved();
          } catch (err) {
            toast(err.message, "error");
            setBtnBusy(save, false);
          }
        });
      }
    });
  }

  /* ---------- guardrails ---------- */
  function isGuardrailActive(guardrail) {
    if (String(guardrail.status || "active").toLowerCase() !== "active") return false;
    if (guardrail.valid_until) return false;
    if (guardrail.valid_from && new Date(guardrail.valid_from).getTime() > Date.now()) return false;
    return true;
  }

  async function viewGuardrails(root, params, token) {
    var entity = params.get("entity") || "";
    var inactive = params.get("inactive") === "1";
    var head = pageHead({
      eyebrow: "guardrails.eyebrow",
      desc: "guardrails.desc",
      actions: '<button type="button" class="btn btn-primary" data-action="add-guardrail">' +
        icon("plus") + esc(t("guardrails.add")) + "</button>"
    });
    var query = new URLSearchParams();
    if (entity) query.set("entity", entity);
    if (inactive) query.set("include_inactive", "1");
    try {
      var data = await api("/api/guardrails?" + query.toString());
      if (isStale(token)) return;
      var items = data.guardrails || data.items || [];
      var activeCount = items.filter(isGuardrailActive).length;

      var listPanel = panel({
        title: t("nav.guardrails"),
        actions: chip(t("guardrails.active") + " " + fmtNum(activeCount), "chip-ok", "shield") +
          chip(t("guardrails.total") + " " + fmtNum(items.length), "chip-quiet"),
        flush: true,
        body:
          '<div class="toolbar">' +
            '<form class="row grow" data-guardrail-filter style="flex:1 1 auto">' +
              '<div class="inline-search"><svg class="ic"><use href="#i-search"></use></svg>' +
                '<input class="input" name="entity" value="' + esc(entity) + '" placeholder="' + esc(t("guardrails.form.entity")) + '">' +
              "</div>" +
              '<label class="check"><input type="checkbox" name="inactive"' + (inactive ? " checked" : "") + ">" +
                esc(t("guardrails.includeInactive")) + "</label>" +
              '<button type="submit" class="btn btn-sm">' + icon("filter") + esc(t("common.apply")) + "</button>" +
            "</form>" +
          "</div>" +
          (items.length
            ? tableHtml([
              {
                label: t("guardrails.form.rule"),
                render: function (guardrail) {
                  return '<div class="row-tight">' + severityChip(guardrail.severity) +
                    '<span class="cell-main">' + esc(guardrail.rule) + "</span></div>" +
                    '<div class="memo-meta">' +
                      scopeChip(guardrail.scope) +
                      (guardrail.entity ? chip(guardrail.entity, "chip-quiet", "graph") : "") +
                      (guardrail.project ? chip(guardrail.project, "chip-quiet", "folder") : "") +
                      (guardrail.evidence_ref ? '<span class="memo-id">' + esc(shortId(guardrail.evidence_ref, 30)) + "</span>" : "") +
                    "</div>";
                }
              },
              {
                label: bi("命中", "Hits"),
                cls: "cell-mono",
                render: function (guardrail) {
                  return fmtNum(guardrail.hit_count) + "<br>" +
                    '<span class="faint">' + esc(guardrail.last_hit_at ? ago(guardrail.last_hit_at) : t("common.never")) + "</span>";
                }
              },
              {
                label: t("common.status"),
                cls: "cell-mono",
                render: function (guardrail) {
                  return statusChip(isGuardrailActive(guardrail) ? "active" : (guardrail.status || "inactive")) +
                    "<br><span class=\"faint\">" + esc(fmtDate(guardrail.valid_from)) + "</span>";
                }
              }
            ], items, { compact: true })
            : emptyState({
              icon: "shield",
              title: entity ? t("guardrails.emptySearch") : t("guardrails.emptyTitle"),
              desc: entity ? "" : t("guardrails.emptyDesc")
            }))
      });

      var checkPanel = panel({
        title: t("guardrails.checkTitle"),
        sub: t("guardrails.checkDesc"),
        body:
          '<form class="form-grid" data-check-form>' +
            fieldHtml({ label: t("guardrails.form.project"), control: '<input class="input input-mono" id="%ID%" name="project">' }) +
            fieldHtml({ label: t("guardrails.form.entity"), control: '<input class="input input-mono" id="%ID%" name="entity">' }) +
            fieldHtml({
              label: t("guardrails.form.scope"),
              control: '<select class="select" id="%ID%" name="scope">' +
                ['<option value="">' + esc(t("common.any")) + "</option>",
                 ["global", "project", "agent", "entity"].map(function (key) {
                   return '<option value="' + key + '">' + esc(key) + "</option>";
                 }).join("")].join("") + "</select>"
            }) +
            '<div class="span-2 form-actions"><button type="submit" class="btn">' +
              icon("play") + esc(t("guardrails.checkRun")) + "</button></div>" +
          "</form>" +
          '<div data-check-result class="section-gap"></div>'
      });

      root.innerHTML = head + '<div class="grid grid-2">' + listPanel + checkPanel + "</div>";

      each(root.querySelectorAll('[data-action="add-guardrail"]'), function (btn) {
        btn.addEventListener("click", function () { openGuardrailForm(function () { renderView(); }); });
      });
      var filterForm = root.querySelector("[data-guardrail-filter]");
      filterForm.addEventListener("submit", function (event) {
        event.preventDefault();
        var values = formValues(filterForm);
        navigate("guardrails", { entity: values.entity, inactive: values.inactive ? "1" : "" });
      });
      var checkForm = root.querySelector("[data-check-form]");
      checkForm.addEventListener("submit", function (event) {
        event.preventDefault();
        var values = formValues(checkForm);
        var host = root.querySelector("[data-check-result]");
        var btn = checkForm.querySelector('[type="submit"]');
        runInto(host, btn, t("common.loading"), function () {
          return api("/api/guardrails/check", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ project: values.project, entity: values.entity, scope: values.scope })
          });
        }, function (result) {
          var hits = result.guardrails || result.hits || [];
          return '<div class="chip-row" style="margin-bottom:10px">' +
            chip(t("guardrails.checkMatched", { n: hits.length }), hits.length ? "chip-warn" : "chip-ok", "shield") +
            "</div>" +
            (hits.length
              ? hits.map(function (guardrail) {
                return '<div class="candidate-card"><div class="row-tight">' + severityChip(guardrail.severity) +
                  '<span class="cell-main">' + esc(guardrail.rule) + "</span></div>" +
                  '<div class="memo-meta">' + scopeChip(guardrail.scope) +
                  (guardrail.entity ? chip(guardrail.entity, "chip-quiet", "graph") : "") +
                  chip(t("guardrails.hits", { n: guardrail.hit_count }), "chip-quiet", "dot") + "</div></div>";
              }).join("")
              : emptyState({ icon: "shield", title: t("guardrails.checkNone") }));
        });
      });
    } catch (err) {
      if (isStale(token)) return;
      root.innerHTML = head + errorState(err);
    }
  }

  function openGuardrailForm(onSaved) {
    var body =
      '<form data-guardrail-form class="form-grid">' +
        fieldHtml({
          label: t("guardrails.form.rule"), required: true, span: true,
          control: '<textarea class="textarea" id="%ID%" name="rule" rows="4" placeholder="' +
            esc(t("guardrails.form.rulePlaceholder")) + '"></textarea>'
        }) +
        fieldHtml({
          label: t("guardrails.form.scope"),
          control: '<select class="select" id="%ID%" name="scope">' +
            ["", "global", "project", "entity", "agent"].map(function (key) {
              return '<option value="' + key + '">' + esc(key || t("common.any")) + "</option>";
            }).join("") + "</select>"
        }) +
        fieldHtml({
          label: t("guardrails.form.severity"),
          control: '<select class="select" id="%ID%" name="severity">' +
            ["hard", "soft", "info"].map(function (key) {
              return '<option value="' + key + '">' + esc(t("severity." + key)) + "</option>";
            }).join("") + "</select>"
        }) +
        fieldHtml({ label: t("guardrails.form.entity"), control: '<input class="input input-mono" id="%ID%" name="entity">' }) +
        fieldHtml({ label: t("guardrails.form.project"), control: '<input class="input input-mono" id="%ID%" name="project">' }) +
        fieldHtml({ label: t("guardrails.form.evidence"), control: '<input class="input input-mono" id="%ID%" name="evidence_ref">' }) +
        fieldHtml({ label: t("guardrails.form.validFrom"), control: '<input class="input" id="%ID%" name="valid_from" type="datetime-local">' }) +
      "</form>";
    openDrawer({
      title: t("guardrails.add"),
      sub: t("guardrails.eyebrow"),
      body: body,
      foot: '<button type="button" class="btn" data-cancel>' + esc(t("common.cancel")) + "</button>" +
        '<button type="button" class="btn btn-primary" data-save>' + icon("save") + esc(t("guardrails.form.save")) + "</button>",
      onMount: function (root) {
        var form = root.querySelector("[data-guardrail-form]");
        var save = root.querySelector("[data-save]");
        root.querySelector("[data-cancel]").addEventListener("click", closeDrawer);
        save.addEventListener("click", async function () {
          var values = formValues(form);
          if (!values.rule.trim()) {
            toast(t("guardrails.requiredRule"), "warn");
            return;
          }
          var payload = { rule: values.rule.trim(), severity: values.severity };
          if (values.scope) payload.scope = values.scope;
          if (values.entity) payload.entity = values.entity.trim();
          if (values.project) payload.project = values.project.trim();
          if (values.evidence_ref) payload.evidence_ref = values.evidence_ref.trim();
          if (values.valid_from) payload.valid_from = new Date(values.valid_from).toISOString();
          setBtnBusy(save, true, t("common.saving"));
          try {
            await api("/api/guardrails", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload)
            });
            toast(t("guardrails.saved"));
            closeDrawer();
            if (typeof onSaved === "function") onSaved();
          } catch (err) {
            toast(err.message, "error");
            setBtnBusy(save, false);
          }
        });
      }
    });
  }

  /* ---------- candidates ---------- */
  async function viewCandidates(root, params, token) {
    var status = ["pending", "approved", "rejected", "all"].indexOf(params.get("status")) >= 0
      ? params.get("status") : "pending";
    var head = pageHead({
      eyebrow: "candidates.eyebrow",
      desc: "candidates.desc",
      actions: '<button type="button" class="btn btn-primary" data-action="propose">' +
        icon("plus") + esc(t("candidates.propose")) + "</button>"
    });
    var tabs = tabsBar([
      { id: "pending", label: "candStatus.pending", icon: "inbox" },
      { id: "approved", label: "candStatus.approved", icon: "check" },
      { id: "rejected", label: "candStatus.rejected", icon: "x" },
      { id: "all", label: "candStatus.all", icon: "layers" }
    ], status, "#/candidates?status=");
    var query = new URLSearchParams({ status: status, limit: "50", offset: "0" });
    try {
      var data = await api("/api/candidates?" + query.toString());
      if (isStale(token)) return;
      state.pendingCandidates = status === "pending" ? Number(data.total || 0) : state.pendingCandidates;
      renderRail();
      var items = data.candidates || [];
      var total = Number(data.total || items.length);
      root.innerHTML = head +
        '<div class="panel">' + tabs +
          '<div class="panel-body" data-candidate-list>' +
            (items.length
              ? items.map(candidateCard).join("")
              : emptyState({
                icon: "inbox",
                title: status === "pending" ? t("candidates.emptyTitle") : t("candidates.emptySearch"),
                desc: status === "pending" ? t("candidates.emptyDesc") : ""
              })) +
          "</div>" +
          (total > items.length
            ? '<div class="list-foot"><span class="hint-inline">' +
              esc(t("mem.showing", { shown: items.length, total: total })) + "</span>" +
              '<button type="button" class="btn btn-sm" data-more>' + icon("chevron-down") + esc(t("common.more")) + "</button></div>"
            : "") +
        "</div>";
      bindCandidateActions(root, items);
      var propose = root.querySelector('[data-action="propose"]');
      if (propose) propose.addEventListener("click", function () { openCandidateForm(function () { renderView(); }); });
      var more = root.querySelector("[data-more]");
      if (more) {
        more.addEventListener("click", async function () {
          setBtnBusy(more, true);
          var next = new URLSearchParams(query);
          next.set("offset", String(items.length));
          try {
            var page = await api("/api/candidates?" + next.toString());
            var host = root.querySelector("[data-candidate-list]");
            var extra = page.candidates || [];
            if (host) host.insertAdjacentHTML("beforeend", extra.map(candidateCard).join(""));
            items = items.concat(extra);
            bindCandidateActions(root, items);
            if (items.length >= Number(page.total || total)) more.disabled = true;
          } catch (err) { toast(err.message, "error"); }
          finally { setBtnBusy(more, false); }
        });
      }
    } catch (err) {
      if (isStale(token)) return;
      if (err.status === 503) {
        root.innerHTML = head + '<div class="panel">' + tabs +
          '<div class="panel-body">' + emptyState({
            icon: "inbox",
            title: t("candidates.disabledTitle"),
            desc: t("candidates.disabledDesc")
          }) + "</div></div>";
      } else if (err.status === 403) {
        root.innerHTML = head + '<div class="panel">' + tabs +
          '<div class="panel-body">' + emptyState({
            icon: "lock",
            title: t("error.forbidden"),
            desc: t("candidates.forbiddenDesc")
          }) + "</div></div>";
      } else {
        root.innerHTML = head + errorState(err);
      }
    }
  }

  function candidateCard(candidate) {
    return '<div class="candidate-card" data-candidate-id="' + esc(candidate.candidate_id) + '">' +
      '<div class="candidate-text">' + esc(candidate.text || (candidate.proposal && candidate.proposal.text) || "") + "</div>" +
      '<div class="chip-row">' +
        candidateStatusChip(candidate.status) +
        scopeChip(candidate.scope) +
        (candidate.project ? chip(candidate.project, "chip-quiet", "folder") : "") +
        (candidate.agent ? chip(candidate.agent, "chip-quiet", "cpu") : "") +
        (candidate.family ? chip(candidate.family, "chip-info", "spark") : "") +
        chip(t("candidates.version", { n: candidate.version || 1 }), "chip-quiet") +
      "</div>" +
      '<div class="memo-meta">' +
        "<span>" + esc(t("candidates.createdBy")) + ": " + esc(candidate.created_by || "—") + "</span>" +
        "<span>·</span><span>" + esc(fmtTime(candidate.created_at)) + "</span>" +
        (candidate.decided_by ? "<span>·</span><span>" + esc(t("candidates.decidedBy")) + ": " + esc(candidate.decided_by) + "</span>" : "") +
        (candidate.decided_at ? "<span>·</span><span>" + esc(fmtTime(candidate.decided_at)) + "</span>" : "") +
      "</div>" +
      (candidate.reason ? '<div class="hint-inline">' + esc(t("candidates.reason")) + ": " + esc(candidate.reason) + "</div>" : "") +
      (candidate.decision_reason ? '<div class="hint-inline">' + esc(t("candidates.decisionReason")) + ": " + esc(candidate.decision_reason) + "</div>" : "") +
      ((candidate.evidence_refs || []).length
        ? '<div class="chip-row">' + candidate.evidence_refs.map(function (ref) {
          var label = typeof ref === "string" ? ref : (ref.source_id || ref.source_type || JSON.stringify(ref));
          return chip(label, "chip-quiet", "link");
        }).join("") + "</div>"
        : "") +
      (candidate.status === "pending"
        ? '<div class="candidate-actions">' +
          '<button type="button" class="btn btn-sm btn-primary" data-approve>' + icon("check") + esc(t("candidates.approve")) + "</button>" +
          '<button type="button" class="btn btn-sm btn-danger" data-reject>' + icon("x") + esc(t("candidates.reject")) + "</button>" +
          "</div>"
        : "") +
      "</div>";
  }

  function bindCandidateActions(root, items) {
    var byId = {};
    items.forEach(function (item) { byId[item.candidate_id] = item; });
    each(root.querySelectorAll("[data-candidate-id]"), function (card) {
      if (card._bound) return;
      card._bound = true;
      var candidate = byId[card.getAttribute("data-candidate-id")];
      var approve = card.querySelector("[data-approve]");
      var reject = card.querySelector("[data-reject]");
      if (approve) approve.addEventListener("click", function () { openCandidateReview(candidate, "approve"); });
      if (reject) reject.addEventListener("click", function () { openCandidateReview(candidate, "reject"); });
    });
  }

  function openCandidateReview(candidate, decision) {
    if (!candidate) return;
    openModal({
      title: t("candidates.reviewTitle"),
      body: '<p>' + esc(decision === "approve" ? t("candidates.reviewApprove") : t("candidates.reviewReject")) + "</p>" +
        '<div class="candidate-text" style="margin:10px 0 12px;font-size:var(--fs-sm)">' + esc(candidate.text) + "</div>" +
        '<label class="label" for="reviewReason">' + esc(t("candidates.reviewReason")) + "</label>" +
        '<textarea class="textarea" id="reviewReason" rows="3"></textarea>',
      foot: '<button type="button" class="btn" data-modal-cancel>' + esc(t("common.cancel")) + "</button>" +
        '<button type="button" class="btn ' + (decision === "approve" ? "btn-primary" : "btn-danger") + '" data-modal-ok>' +
        esc(decision === "approve" ? t("candidates.approve") : t("candidates.reject")) + "</button>",
      onMount: function (root) {
        root.querySelector("[data-modal-cancel]").addEventListener("click", closeModal);
        var ok = root.querySelector("[data-modal-ok]");
        ok.addEventListener("click", async function () {
          var reason = root.querySelector("#reviewReason").value;
          setBtnBusy(ok, true, t("common.saving"));
          try {
            await api("/api/candidates/" + encodeURIComponent(candidate.candidate_id) + "/review", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ decision: decision, reason: reason, expected_version: candidate.version })
            });
            toast(t("candidates.reviewed"));
            closeModal();
            renderView();
          } catch (err) {
            toast(err.message, "error");
            setBtnBusy(ok, false);
          }
        });
      }
    });
  }

  function openCandidateForm(onSaved) {
    var body =
      '<form data-candidate-form class="form-grid">' +
        fieldHtml({
          label: t("candidates.form.text"), required: true, span: true,
          control: '<textarea class="textarea" id="%ID%" name="text" rows="5"></textarea>'
        }) +
        fieldHtml({
          label: t("candidates.form.scope"),
          control: '<select class="select" id="%ID%" name="scope">' +
            ["agent", "project", "global"].map(function (key) {
              return '<option value="' + key + '">' + esc(t("scope." + key)) + "</option>";
            }).join("") + "</select>"
        }) +
        fieldHtml({ label: t("candidates.form.tags"), control: '<input class="input tag-input" id="%ID%" name="tags">' }) +
        fieldHtml({ label: t("candidates.form.dedupeKey"), control: '<input class="input input-mono" id="%ID%" name="dedupe_key">' }) +
        fieldHtml({ label: t("candidates.form.reason"), span: true, control: '<input class="input" id="%ID%" name="reason">' }) +
        fieldHtml({ label: t("candidates.form.evidence"), span: true, control: '<input class="input input-mono" id="%ID%" name="evidence">' }) +
      "</form>";
    openDrawer({
      title: t("candidates.proposeTitle"),
      sub: t("candidates.eyebrow"),
      body: body,
      foot: '<button type="button" class="btn" data-cancel>' + esc(t("common.cancel")) + "</button>" +
        '<button type="button" class="btn btn-primary" data-save>' + icon("inbox") + esc(t("candidates.form.submit")) + "</button>",
      onMount: function (root) {
        var form = root.querySelector("[data-candidate-form]");
        var save = root.querySelector("[data-save]");
        root.querySelector("[data-cancel]").addEventListener("click", closeDrawer);
        save.addEventListener("click", async function () {
          var values = formValues(form);
          if (!values.text.trim()) {
            toast(t("candidates.requiredText"), "warn");
            return;
          }
          var payload = { text: values.text.trim(), scope: values.scope, tags: parseTags(values.tags) };
          if (values.dedupe_key) payload.dedupe_key = values.dedupe_key.trim();
          if (values.reason) payload.reason = values.reason.trim();
          var evidence = parseTags(values.evidence);
          if (evidence.length) payload.evidence_refs = evidence;
          setBtnBusy(save, true, t("common.saving"));
          try {
            await api("/api/candidates", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload)
            });
            toast(t("candidates.proposed"));
            closeDrawer();
            if (typeof onSaved === "function") onSaved();
          } catch (err) {
            toast(err.message, "error");
            setBtnBusy(save, false);
          }
        });
      }
    });
  }

  /* ---------- context lab ---------- */
  async function runInto(host, btn, busyLabel, loader, render) {
    if (!host) return;
    host.innerHTML = spinnerRow(busyLabel || t("common.loading"));
    if (btn) setBtnBusy(btn, true, busyLabel);
    try {
      var data = await loader();
      host.innerHTML = render(data);
    } catch (err) {
      host.innerHTML = errorState(err);
    } finally {
      if (btn) setBtnBusy(btn, false);
    }
  }

  async function viewContext(root, params, token) {
    var tab = tabParam(params, ["pack", "compile", "gate", "preview", "skill"], "pack");
    var head = pageHead({ eyebrow: "context.eyebrow", desc: "context.desc" });
    root.innerHTML = head +
      '<div class="panel">' +
        tabsBar([
          { id: "pack", label: "context.tab.pack", icon: "book" },
          { id: "compile", label: "context.tab.compile", icon: "cpu" },
          { id: "gate", label: "context.tab.gate", icon: "shield" },
          { id: "preview", label: "context.tab.preview", icon: "search" },
          { id: "skill", label: "context.tab.skill", icon: "spark" }
        ], tab, "#/context?tab=") +
        '<div class="panel-body" data-context-host></div>' +
      "</div>";
    var host = root.querySelector("[data-context-host]");
    if (tab === "pack") renderPackTab(host);
    else if (tab === "compile") renderCompileTab(host);
    else if (tab === "gate") renderGateTab(host);
    else if (tab === "preview") renderPreviewTab(host);
    else renderSkillTab(host);
  }

  function renderPackTab(host) {
    host.innerHTML =
      '<p class="panel-sub">' + esc(t("context.pack.desc")) + "</p>" +
      '<form class="form-grid" data-pack-form style="margin-top:14px">' +
        fieldHtml({ label: t("context.pack.project"), control: '<input class="input input-mono" id="%ID%" name="project">' }) +
        fieldHtml({ label: t("context.pack.entity"), control: '<input class="input input-mono" id="%ID%" name="entity">' }) +
        fieldHtml({ label: t("context.pack.cwd"), span: true, control: '<input class="input input-mono" id="%ID%" name="cwd" placeholder="/srv/app">' }) +
        '<div class="span-2 form-actions"><button type="submit" class="btn btn-primary">' +
          icon("play") + esc(t("context.pack.run")) + "</button></div>" +
      "</form>" +
      '<div data-pack-result class="section-gap"></div>';
    var form = host.querySelector("[data-pack-form]");
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var values = formValues(form);
      var query = new URLSearchParams();
      if (values.project) query.set("project", values.project.trim());
      if (values.entity) query.set("entity", values.entity.trim());
      if (values.cwd) query.set("cwd", values.cwd.trim());
      runInto(host.querySelector("[data-pack-result]"), form.querySelector('[type="submit"]'),
        t("common.loading"),
        function () { return api("/api/context-pack?" + query.toString()); },
        renderPackResult);
    });
  }

  function renderPackResult(data) {
    if (!data) return emptyState({ title: t("context.pack.empty"), icon: "book" });
    var counts = data.counts || {};
    var entity = data.entity_detail || {};
    return '<div class="chip-row" style="margin-bottom:12px">' +
        chip(t("context.pack.counts", {
          edges: counts.edges || 0,
          guardrails: counts.guardrails || 0,
          memories: counts.memories || 0
        }), "chip-signal", "layers") +
        chip((counts.pack_lines || 0) + " · " + fmtNum(counts.pack_chars || 0) + " " + t("common.chars"), "chip-quiet", "terminal") +
        (data.resolved && data.resolved.matched ? chip(bi("绑定已解析", "binding resolved"), "chip-ok", "link") : chip(bi("无绑定", "no binding"), "chip-quiet", "link")) +
      "</div>" +
      '<div class="grid grid-2">' +
        panel({
          title: t("context.pack.resolved"),
          body: kvList([
            [t("common.project"), data.project || "—"],
            [t("context.pack.entity"), data.entity || "—"],
            [t("context.pack.cwd"), data.cwd || "—"],
            [t("common.status"), data.resolved && data.resolved.matched ? t("common.yes") : t("common.no")],
            [t("common.kind"), (data.resolved && data.resolved.basis) || "—"],
            ["scope_id", (data.resolved && data.resolved.scope_id) || "—"]
          ])
        }) +
        panel({
          title: t("context.pack.entity"),
          body: kvList([
            [t("graph.kind"), entity.kind || "unknown"],
            [t("graph.status"), entity.status || "unknown"],
            [t("graph.access"), fmtNum(entity.access_count)],
            [t("common.source"), entity.source_ref || "—"]
          ])
        }) +
      "</div>" +
      '<div class="section-gap">' + panel({
        title: t("context.pack.result"),
        flush: true,
        body: data.pack_text
          ? '<div style="padding:16px">' + codeBlock(data.pack_text, { tall: true }) + "</div>"
          : emptyState({ title: t("context.pack.empty"), icon: "book" })
      }) + "</div>";
  }

  function renderCompileTab(host) {
    host.innerHTML =
      '<p class="panel-sub">' + esc(t("context.compile.desc")) + "</p>" +
      '<form class="form-grid" data-compile-form style="margin-top:14px">' +
        fieldHtml({
          label: t("context.compile.prompt"), span: true,
          control: '<textarea class="textarea" id="%ID%" name="prompt" rows="3" placeholder="' +
            esc(t("context.compile.promptPlaceholder")) + '"></textarea>'
        }) +
        fieldHtml({ label: t("context.compile.project"), control: '<input class="input input-mono" id="%ID%" name="project">' }) +
        fieldHtml({ label: t("context.compile.agent"), control: '<input class="input input-mono" id="%ID%" name="agent">' }) +
        fieldHtml({ label: t("context.compile.entity"), control: '<input class="input input-mono" id="%ID%" name="entity">' }) +
        fieldHtml({ label: t("context.compile.cwd"), control: '<input class="input input-mono" id="%ID%" name="cwd">' }) +
        fieldHtml({ label: t("context.compile.maxLines"), control: '<input class="input" id="%ID%" name="max_lines" type="number" min="1" max="50" value="8">' }) +
        fieldHtml({ label: t("context.compile.maxChars"), control: '<input class="input" id="%ID%" name="max_chars" type="number" min="80" max="8000" value="900">' }) +
        fieldHtml({ label: t("context.compile.maxItems"), control: '<input class="input" id="%ID%" name="max_items" type="number" min="1" max="100">' }) +
        fieldHtml({
          label: t("common.preview"),
          control: '<label class="check"><input type="checkbox" id="%ID%" name="dry_run" checked>' + esc(t("context.compile.dryRun")) + "</label>"
        }) +
        '<div class="span-2 form-actions"><button type="submit" class="btn btn-primary">' +
          icon("play") + esc(t("context.compile.run")) + "</button></div>" +
      "</form>" +
      '<div data-compile-result class="section-gap"></div>';
    var form = host.querySelector("[data-compile-form]");
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var values = formValues(form);
      var payload = {
        prompt: values.prompt,
        max_lines: Number(values.max_lines) || 8,
        max_chars: Number(values.max_chars) || 900,
        dry_run: !!values.dry_run
      };
      if (values.project) payload.project = values.project.trim();
      if (values.agent) payload.agent = values.agent.trim();
      if (values.entity) payload.entity = values.entity.trim();
      if (values.cwd) payload.cwd = values.cwd.trim();
      var maxItems = numOrNull(values.max_items);
      if (maxItems != null) payload.max_items = maxItems;
      runInto(host.querySelector("[data-compile-result]"), form.querySelector('[type="submit"]'),
        t("common.loading"),
        function () {
          return api("/api/context/compile", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
          });
        },
        renderCompileResult);
    });
  }

  function renderCompileResult(data) {
    var counts = data.counts || {};
    var stages = data.stages || [];
    var items = data.items || [];
    return '<div class="chip-row" style="margin-bottom:12px">' +
        chip(t(data.mode === "fallback" ? "compileMode.fallback" : "compileMode.compiled"),
          data.mode === "fallback" ? "chip-warn" : "chip-ok", "cpu") +
        chip(fmtDuration(data.latency_ms), "chip-quiet", "clock") +
        chip((data.rerank_used ? "rerank" : "no rerank") + " · " + (data.rerank_status || "skipped"), "chip-quiet", "spark") +
        (data.fallback_reason ? chip(data.fallback_reason, "chip-warn", "alert") : "") +
      "</div>" +
      '<div class="grid grid-2">' +
        panel({
          title: t("context.compile.stages"),
          body: stages.length
            ? kvList(stages.map(function (stage) { return [stage.stage, fmtDuration(stage.latency_ms)]; }))
            : '<div class="hint-inline">' + esc(t("common.none")) + "</div>"
        }) +
        panel({
          title: t("common.count"),
          body: kvList([
            [t("itemType.memory"), counts.memories || 0],
            [t("itemType.edge"), counts.edges || 0],
            [t("itemType.guardrail"), counts.guardrails || 0],
            ["lines", counts.pack_lines || 0],
            ["chars", fmtNum(counts.pack_chars || 0)]
          ])
        }) +
      "</div>" +
      '<div class="section-gap">' + panel({
        title: t("context.compile.items"),
        flush: true,
        body: items.length
          ? '<div style="padding:14px 16px" class="stack-sm">' + items.map(function (item) {
            var cls = item.type === "guardrail" ? "chip-hard" : item.type === "edge" ? "chip-info" : "chip-project";
            return '<div class="row-tight" style="align-items:flex-start">' +
              chip(tOr("itemType." + (item.type || "memory"), item.type || "memory"), cls) +
              '<span class="pre-wrap grow">' + esc(item.text) + "</span></div>";
          }).join("") + "</div>"
          : emptyState({ title: t("context.compile.empty"), icon: "cpu" })
      }) + "</div>" +
      (data.pack_text ? '<div class="section-gap">' + panel({
        title: t("context.pack.text"),
        body: codeBlock(data.pack_text, { tall: true })
      }) + "</div>" : "");
  }

  function renderGateTab(host) {
    host.innerHTML =
      '<p class="panel-sub">' + esc(t("context.gate.desc")) + "</p>" +
      '<form class="form-grid" data-gate-form style="margin-top:14px">' +
        fieldHtml({
          label: t("context.gate.text"), required: true, span: true,
          control: '<textarea class="textarea" id="%ID%" name="text" rows="4" placeholder="' +
            esc(t("context.gate.textPlaceholder")) + '"></textarea>'
        }) +
        fieldHtml({ label: t("context.gate.tags"), control: '<input class="input tag-input" id="%ID%" name="tags">' }) +
        fieldHtml({
          label: t("context.gate.llm"),
          control: '<label class="check"><input type="checkbox" id="%ID%" name="use_llm" checked>' + esc(t("context.gate.useLlm")) + "</label>"
        }) +
        '<div class="span-2 form-actions"><button type="submit" class="btn btn-primary">' +
          icon("shield") + esc(t("context.gate.run")) + "</button></div>" +
      "</form>" +
      '<div data-gate-result class="section-gap"></div>';
    var form = host.querySelector("[data-gate-form]");
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var values = formValues(form);
      if (!values.text.trim()) {
        toast(t("context.gate.required"), "warn");
        return;
      }
      runInto(host.querySelector("[data-gate-result]"), form.querySelector('[type="submit"]'),
        t("common.loading"),
        function () {
          return api("/api/write-gate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              text: values.text.trim(),
              tags: parseTags(values.tags),
              use_llm: !!values.use_llm
            })
          });
        },
        renderGateResult);
    });
  }

  function renderGateResult(data) {
    var decision = String(data.decision || "").toLowerCase();
    var cls = decision === "accept" ? "decision-accept" : decision === "candidate" ? "decision-candidate" : "decision-reject";
    var known = ["accept", "candidate", "reject"].indexOf(decision) >= 0;
    return '<div class="chip-row" style="margin-bottom:12px">' +
        chip(known ? t("decision." + decision) : (decision || "?"), cls, "shield") +
        chip(data.mode || "deterministic", "chip-quiet", "cpu") +
        chip(data.llm_used ? "LLM" : "zero-LLM", data.llm_used ? "chip-info" : "chip-quiet", "spark") +
        (data.write_gate_llm_configured === false ? chip(t("context.gate.llmOff"), "chip-quiet", "lock") : "") +
        (data.routed_to ? chip(bi("去向", "Routed to") + ": " + data.routed_to, "chip-quiet", "arrow-right") : "") +
      "</div>" +
      '<div class="grid grid-2">' +
        panel({
          title: t("context.gate.decision"),
          body: kvList([
            [t("context.gate.decision"), data.decision || "—"],
            [t("context.gate.reason"), data.reason || "—"],
            [t("context.gate.confidence"), data.confidence != null ? Number(data.confidence).toFixed(2) : "—"],
            [t("common.target"), data.routed_to || data.route || "—"]
          ]) +
            (data.confidence != null
              ? '<div class="meters" style="margin-top:12px">' +
                meterRow(t("context.gate.confidence"), Number(data.confidence) || 0, 1, "var(--signal)", Number(data.confidence).toFixed(2)) +
                "</div>"
              : "")
        }) +
        panel({
          title: t("context.gate.preview"),
          body: codeBlock(JSON.stringify(data, null, 2), { tall: true })
        }) +
      "</div>";
  }

  function renderPreviewTab(host) {
    host.innerHTML =
      '<p class="panel-sub">' + esc(t("context.preview.desc")) + "</p>" +
      '<form class="form-grid" data-preview-form style="margin-top:14px">' +
        fieldHtml({ label: t("context.preview.staleDays"), control: '<input class="input" id="%ID%" name="stale_days" type="number" min="1" max="3650" value="90">' }) +
        fieldHtml({ label: t("context.preview.threshold"), control: '<input class="input" id="%ID%" name="near_duplicate_threshold" type="number" min="0.5" max="1" step="0.01" value="0.88">' }) +
        fieldHtml({ label: t("context.preview.rowLimit"), control: '<input class="input" id="%ID%" name="row_limit" type="number" min="1" max="2000" value="500">' }) +
        fieldHtml({ label: t("context.preview.findingLimit"), control: '<input class="input" id="%ID%" name="finding_limit" type="number" min="1" max="500" value="100">' }) +
        fieldHtml({
          label: t("context.preview.generate"),
          span: true,
          control: '<label class="check"><input type="checkbox" id="%ID%" name="generate_candidates">' +
            esc(t("context.preview.generate")) + "</label>"
        }) +
        '<div class="span-2 form-actions"><button type="submit" class="btn btn-primary">' +
          icon("search") + esc(t("context.preview.run")) + "</button></div>" +
      "</form>" +
      '<div data-preview-result class="section-gap"></div>';
    var form = host.querySelector("[data-preview-form]");
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var values = formValues(form);
      var query = new URLSearchParams({
        stale_days: values.stale_days || "90",
        near_duplicate_threshold: values.near_duplicate_threshold || "0.88",
        row_limit: values.row_limit || "500",
        finding_limit: values.finding_limit || "100",
        generate_candidates: values.generate_candidates ? "1" : "0"
      });
      runInto(host.querySelector("[data-preview-result]"), form.querySelector('[type="submit"]'),
        t("common.loading"),
        function () { return api("/v1/consolidate/preview?" + query.toString()); },
        renderPreviewResult);
    });
  }

  function renderPreviewResult(data) {
    var counts = data.counts || {};
    var findings = data.findings || [];
    var generation = data.candidate_generation || {};
    return '<div class="chip-row" style="margin-bottom:12px">' +
        chip(t("common.total") + " " + fmtNum(data.finding_count), "chip-signal", "search") +
        Object.keys(counts).map(function (kind) {
          return chip(tOr("finding." + kind, kind) + " " + counts[kind], "chip-warn");
        }).join("") +
        chip(t("context.preview.examined", { n: fmtNum(data.memory_rows_examined) }), "chip-quiet", "database") +
      "</div>" +
      (generation.requested
        ? notice("signal", "inbox", esc(t("context.preview.generated", { n: fmtNum(generation.created) })) +
          " · " + esc(t("context.preview.skipped", { n: fmtNum(generation.skipped_existing) })))
        : "") +
      (findings.length
        ? '<div class="stack-sm" style="margin-top:12px">' + findings.map(function (finding) {
          return '<div class="candidate-card">' +
            '<div class="row-tight">' +
              chip(tOr("finding." + finding.kind, finding.kind), "chip-warn", "alert") +
              (finding.scope ? scopeChip(finding.scope) : "") +
              (finding.similarity != null ? chip(Number(finding.similarity).toFixed(3), "chip-quiet", "dot") : "") +
            "</div>" +
            '<div class="hint-inline">' + esc(finding.reason || "") + "</div>" +
            kvList([
              [t("common.id"), finding.canonical_id || "—", true],
              [t("context.preview.memoryIds"), (finding.memory_ids || []).join(", "), true],
              finding.values ? [t("context.preview.values"), JSON.stringify(finding.values)] : null
            ]) +
            "</div>";
        }).join("") + "</div>"
        : emptyState({ icon: "check", title: t("context.preview.noFindings") }));
  }

  function renderSkillTab(host) {
    host.innerHTML =
      '<p class="panel-sub">' + esc(t("context.skill.desc")) + "</p>" +
      '<form class="form-grid" data-skill-form style="margin-top:14px">' +
        fieldHtml({ label: t("context.skill.ids"), span: true, control: '<input class="input input-mono" id="%ID%" name="ids" placeholder="id-1, id-2">' }) +
        fieldHtml({ label: t("context.skill.tags"), control: '<input class="input tag-input" id="%ID%" name="tags">' }) +
        fieldHtml({ label: t("context.skill.title"), control: '<input class="input" id="%ID%" name="title" value="Operational Experience">' }) +
        fieldHtml({ label: t("context.skill.limit"), control: '<input class="input" id="%ID%" name="limit" type="number" min="1" max="200" value="50">' }) +
        '<div class="span-2 form-actions"><button type="submit" class="btn btn-primary">' +
          icon("spark") + esc(t("context.skill.run")) + "</button></div>" +
      "</form>" +
      '<div class="hint-inline" style="margin-top:8px">' + esc(t("context.skill.hint")) + "</div>" +
      '<div data-skill-result class="section-gap"></div>';
    var form = host.querySelector("[data-skill-form]");
    var lastText = "";
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var values = formValues(form);
      var payload = { title: values.title || "Operational Experience", limit: Number(values.limit) || 50 };
      var ids = parseTags(values.ids);
      if (ids.length) payload.memory_ids = ids;
      var tags = parseTags(values.tags);
      if (tags.length) payload.tags = tags;
      var resultHost = host.querySelector("[data-skill-result]");
      runInto(resultHost, form.querySelector('[type="submit"]'), t("common.loading"),
        function () {
          return apiText("/v1/skills/draft", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
          });
        },
        function (res) {
          lastText = res.text || "";
          return '<div class="row" style="margin-bottom:8px">' +
            '<button type="button" class="btn btn-sm" data-skill-download>' + icon("download") + esc(t("context.skill.download")) + "</button>" +
            "</div>" + codeBlock(lastText, { tall: true });
        });
    });
    host.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-skill-download]");
      if (!btn) return;
      if (!lastText) {
        toast(t("context.skill.empty"), "warn");
        return;
      }
      var blob = new Blob([lastText], { type: "text/markdown;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "skill-draft.md";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(function () { URL.revokeObjectURL(url); }, 3000);
    });
  }

  /* ---------- directory ---------- */
  function parseRefs(text) {
    var raw = String(text || "").trim();
    if (!raw) return [];
    if (raw.charAt(0) === "[") {
      try {
        var parsed = JSON.parse(raw);
        return Array.isArray(parsed) ? parsed : [];
      } catch (_e) {
        return [];
      }
    }
    return raw.split(/[\n,]+/).map(function (part) { return part.trim(); }).filter(Boolean);
  }

  function roleChip(role) {
    var key = String(role || "reader").toLowerCase();
    var known = ["admin", "reviewer", "writer", "reader"].indexOf(key) >= 0;
    return chip(known ? t("directory.role." + key) : key, key === "admin" ? "chip-hard" : key === "reader" ? "chip-quiet" : "chip-info", "user");
  }
  async function viewDirectory(root, params, token) {
    var tab = tabParam(params, ["scopes", "bindings", "loadouts"], "scopes");
    var head = pageHead({ eyebrow: "directory.eyebrow", desc: "directory.desc" });
    root.innerHTML = head +
      '<div class="panel">' +
        tabsBar([
          { id: "scopes", label: "directory.tab.scopes", icon: "folder" },
          { id: "bindings", label: "directory.tab.bindings", icon: "link" },
          { id: "loadouts", label: "directory.tab.loadouts", icon: "cpu" }
        ], tab, "#/directory?tab=") +
        '<div data-directory-host></div>' +
      "</div>";
    var host = root.querySelector("[data-directory-host]");
    if (tab === "bindings") await renderBindingsTab(host, token);
    else if (tab === "loadouts") await renderLoadoutsTab(host, token);
    else await renderScopesTab(host, token);
  }

  async function renderScopesTab(host, token) {
    try {
      var data = await api("/api/scopes");
      if (isStale(token)) return;
      var scopes = data.scopes || [];
      var byId = {};
      scopes.forEach(function (scope) { byId[scope.scope_id] = scope; });
      host.innerHTML =
        '<div class="toolbar"><span class="panel-sub grow">' + esc(t("directory.scopes.desc")) + "</span>" +
          '<button type="button" class="btn btn-sm btn-primary" data-scope-add>' + icon("plus") + esc(t("directory.scopes.add")) + "</button></div>" +
        (scopes.length
          ? tableHtml([
            {
              label: t("directory.scopes.id"),
              render: function (scope) {
                return '<div class="cell-main mono">' + esc(scope.scope_id) + "</div>" +
                  '<div class="hint-inline">' + esc(scope.title || "—") + "</div>";
              }
            },
            { label: t("directory.scopes.summary"), render: function (scope) { return '<span class="muted">' + esc(scope.summary || "—") + "</span>"; } },
            { label: t("directory.scopes.parent"), cls: "cell-mono", render: function (scope) { return esc(scope.parent_scope_id || "—"); } },
            { label: t("directory.scopes.refs"), cls: "cell-mono", render: function (scope) { return fmtNum((scope.context_refs || []).length); } },
            {
              label: t("common.version"), cls: "cell-mono",
              render: function (scope) {
                return "v" + (scope.version || 1) + '<br><span class="faint">' + esc(ago(scope.updated_at)) + "</span>";
              }
            },
            {
              label: t("common.actions"), cls: "cell-actions",
              render: function (scope) {
                return '<button type="button" class="icon-btn" data-scope-edit="' + esc(scope.scope_id) + '" aria-label="' + esc(t("common.edit")) + '">' + icon("edit") + "</button>" +
                  '<button type="button" class="icon-btn icon-btn-danger" data-scope-delete="' + esc(scope.scope_id) + '" aria-label="' + esc(t("common.delete")) + '">' + icon("trash") + "</button>";
              }
            }
          ], scopes, { compact: true })
          : emptyState({ icon: "folder", title: t("directory.scopes.empty"), desc: t("directory.scopes.desc") }));

      var add = host.querySelector("[data-scope-add]");
      if (add) add.addEventListener("click", function () { openScopeForm(null, function () { renderView(); }); });
      each(host.querySelectorAll("[data-scope-edit]"), function (btn) {
        btn.addEventListener("click", function () {
          openScopeForm(byId[btn.getAttribute("data-scope-edit")], function () { renderView(); });
        });
      });
      each(host.querySelectorAll("[data-scope-delete]"), function (btn) {
        btn.addEventListener("click", function () {
          var id = btn.getAttribute("data-scope-delete");
          confirmDialog({ title: t("directory.scopes.deleteConfirm"), body: '<div class="mono">' + esc(id) + "</div>", confirm: t("common.delete"), danger: true })
            .then(async function (ok) {
              if (!ok) return;
              try {
                await api("/api/scopes/" + encodeURIComponent(id), { method: "DELETE" });
                toast(t("directory.scopes.deleted"));
                renderView();
              } catch (err) { toast(err.message, "error"); }
            });
        });
      });
    } catch (err) {
      if (isStale(token)) return;
      host.innerHTML = errorState(err);
    }
  }

  function openScopeForm(scope, onSaved) {
    var editing = !!scope;
    var body =
      '<form data-scope-form class="form-grid">' +
        fieldHtml({
          label: t("directory.scopes.id"), required: !editing, span: true,
          control: '<input class="input input-mono" id="%ID%" name="scope_id" value="' + esc(editing ? scope.scope_id : "") + '"' + (editing ? " disabled" : "") + ">"
        }) +
        fieldHtml({ label: t("directory.scopes.title"), control: '<input class="input" id="%ID%" name="title" value="' + esc(editing ? scope.title : "") + '">' }) +
        fieldHtml({ label: t("directory.scopes.parent"), control: '<input class="input input-mono" id="%ID%" name="parent_scope_id" value="' + esc(editing ? scope.parent_scope_id : "") + '">' }) +
        fieldHtml({
          label: t("directory.scopes.summary"), span: true,
          control: '<textarea class="textarea" id="%ID%" name="summary" rows="3">' + esc(editing ? scope.summary : "") + "</textarea>"
        }) +
        fieldHtml({
          label: t("directory.scopes.refs"), span: true,
          hint: "JSON array or comma separated",
          control: '<textarea class="textarea input-mono" id="%ID%" name="context_refs" rows="3">' +
            esc(editing ? JSON.stringify(scope.context_refs || [], null, 2) : "[]") + "</textarea>"
        }) +
      "</form>";
    openDrawer({
      title: editing ? t("directory.scopes.edit") : t("directory.scopes.create"),
      sub: editing ? scope.scope_id : t("directory.tab.scopes"),
      body: body,
      foot: '<button type="button" class="btn" data-cancel>' + esc(t("common.cancel")) + "</button>" +
        '<button type="button" class="btn btn-primary" data-save>' + icon("save") + esc(t("common.save")) + "</button>",
      onMount: function (root) {
        var form = root.querySelector("[data-scope-form]");
        var save = root.querySelector("[data-save]");
        root.querySelector("[data-cancel]").addEventListener("click", closeDrawer);
        save.addEventListener("click", async function () {
          var values = formValues(form);
          var scopeId = editing ? scope.scope_id : values.scope_id.trim();
          if (!scopeId) {
            toast(t("directory.scopes.required"), "warn");
            return;
          }
          var payload = {
            scope_id: scopeId,
            title: values.title,
            summary: values.summary,
            parent_scope_id: values.parent_scope_id,
            context_refs: parseRefs(values.context_refs)
          };
          if (editing) payload.expected_version = scope.version;
          setBtnBusy(save, true, t("common.saving"));
          try {
            await api("/api/scopes" + (editing ? "/" + encodeURIComponent(scopeId) : ""), {
              method: editing ? "PUT" : "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload)
            });
            toast(t("directory.scopes.saved"));
            closeDrawer();
            if (typeof onSaved === "function") onSaved();
          } catch (err) {
            toast(err.message, "error");
            setBtnBusy(save, false);
          }
        });
      }
    });
  }

  async function renderBindingsTab(host, token) {
    try {
      var data = await api("/api/bindings");
      if (isStale(token)) return;
      var bindings = data.bindings || [];
      host.innerHTML =
        '<div class="toolbar"><span class="panel-sub grow">' + esc(t("directory.bindings.desc")) + "</span>" +
          '<button type="button" class="btn btn-sm btn-primary" data-binding-add>' + icon("plus") + esc(t("directory.bindings.add")) + "</button></div>" +
        (bindings.length
          ? tableHtml([
            { label: t("common.id"), cls: "cell-mono", key: "id" },
            { label: t("directory.bindings.integration"), render: function (b) { return chip(b.integration, "chip-info", "link"); } },
            { label: t("directory.bindings.kind"), cls: "cell-mono", key: "kind" },
            { label: t("directory.bindings.externalId"), cls: "cell-mono", key: "external_id" },
            { label: t("directory.bindings.scopeId"), cls: "cell-mono", key: "scope_id" },
            { label: t("common.createdAt"), cls: "cell-mono", render: function (b) { return esc(fmtTime(b.created_at)); } },
            {
              label: t("common.actions"), cls: "cell-actions",
              render: function (b) {
                return '<button type="button" class="icon-btn icon-btn-danger" data-binding-delete="' + esc(b.id) + '" aria-label="' + esc(t("common.delete")) + '">' + icon("trash") + "</button>";
              }
            }
          ], bindings, { compact: true })
          : emptyState({ icon: "link", title: t("directory.bindings.empty"), desc: t("directory.bindings.desc") }));

      var add = host.querySelector("[data-binding-add]");
      if (add) add.addEventListener("click", function () { openBindingForm(function () { renderView(); }); });
      each(host.querySelectorAll("[data-binding-delete]"), function (btn) {
        btn.addEventListener("click", function () {
          var id = btn.getAttribute("data-binding-delete");
          confirmDialog({ title: t("directory.bindings.deleteConfirm"), body: '<div class="mono">#' + esc(id) + "</div>", confirm: t("common.delete"), danger: true })
            .then(async function (ok) {
              if (!ok) return;
              try {
                await api("/api/bindings/" + encodeURIComponent(id), { method: "DELETE" });
                toast(t("directory.bindings.deleted"));
                renderView();
              } catch (err) { toast(err.message, "error"); }
            });
        });
      });
    } catch (err) {
      if (isStale(token)) return;
      host.innerHTML = errorState(err);
    }
  }

  function openBindingForm(onSaved) {
    openDrawer({
      title: t("directory.bindings.add"),
      sub: t("directory.tab.bindings"),
      body:
        '<form data-binding-form class="form-grid">' +
          fieldHtml({ label: t("directory.bindings.integration"), required: true, control: '<input class="input input-mono" id="%ID%" name="integration" placeholder="wechat">' }) +
          fieldHtml({ label: t("directory.bindings.kind"), control: '<input class="input input-mono" id="%ID%" name="kind" placeholder="entity">' }) +
          fieldHtml({ label: t("directory.bindings.externalId"), span: true, control: '<input class="input input-mono" id="%ID%" name="external_id">' }) +
          fieldHtml({ label: t("directory.bindings.scopeId"), span: true, control: '<input class="input input-mono" id="%ID%" name="scope_id">' }) +
        "</form>",
      foot: '<button type="button" class="btn" data-cancel>' + esc(t("common.cancel")) + "</button>" +
        '<button type="button" class="btn btn-primary" data-save>' + icon("save") + esc(t("common.save")) + "</button>",
      onMount: function (root) {
        var form = root.querySelector("[data-binding-form]");
        var save = root.querySelector("[data-save]");
        root.querySelector("[data-cancel]").addEventListener("click", closeDrawer);
        save.addEventListener("click", async function () {
          var values = formValues(form);
          if (!values.integration.trim() || !values.external_id.trim() || !values.scope_id.trim()) {
            toast(t("directory.bindings.required"), "warn");
            return;
          }
          setBtnBusy(save, true, t("common.saving"));
          try {
            await api("/api/bindings", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                integration: values.integration.trim(), kind: values.kind.trim() || "entity",
                external_id: values.external_id.trim(), scope_id: values.scope_id.trim()
              })
            });
            toast(t("directory.bindings.saved"));
            closeDrawer();
            if (typeof onSaved === "function") onSaved();
          } catch (err) {
            toast(err.message, "error");
            setBtnBusy(save, false);
          }
        });
      }
    });
  }

  async function renderLoadoutsTab(host, token) {
    try {
      var data = await api("/api/loadouts");
      if (isStale(token)) return;
      var loadouts = data.loadouts || [];
      var byId = {};
      loadouts.forEach(function (loadout) { byId[loadout.agent_id] = loadout; });
      host.innerHTML =
        '<div class="toolbar"><span class="panel-sub grow">' + esc(t("directory.loadouts.desc")) + "</span>" +
          '<button type="button" class="btn btn-sm btn-primary" data-loadout-add>' + icon("plus") + esc(t("directory.loadouts.add")) + "</button></div>" +
        (loadouts.length
          ? tableHtml([
            {
              label: t("directory.loadouts.agent"),
              render: function (loadout) {
                return '<div class="cell-main mono">' + esc(loadout.agent_id) + "</div>" +
                  (loadout.known ? chip(t("directory.loadouts.known"), "chip-ok", "check") : chip(t("directory.loadouts.unknown"), "chip-quiet", "dot"));
              }
            },
            { label: t("directory.loadouts.role"), render: function (loadout) { return roleChip(loadout.role); } },
            {
              label: t("directory.loadouts.scopes"), cls: "cell-mono",
              render: function (loadout) { return esc((loadout.scopes || []).join(", ") || "—"); }
            },
            {
              label: t("common.limit"), cls: "cell-mono",
              render: function (loadout) {
                return esc(loadout.max_layer) + " · " + fmtNum(loadout.max_items) + " · " + fmtNum(loadout.max_chars);
              }
            },
            {
              label: t("common.status"),
              render: function (loadout) {
                return (loadout.read_only ? chip(t("common.disabled"), "chip-quiet", "lock") : chip(t("common.enabled"), "chip-ok", "edit")) +
                  " " + (loadout.can_propose ? chip("propose", "chip-info", "inbox") : "");
              }
            },
            { label: t("common.version"), cls: "cell-mono", render: function (loadout) { return "v" + (loadout.version || 0); } },
            {
              label: t("common.actions"), cls: "cell-actions",
              render: function (loadout) {
                return '<button type="button" class="icon-btn" data-loadout-edit="' + esc(loadout.agent_id) + '" aria-label="' + esc(t("common.edit")) + '">' + icon("edit") + "</button>" +
                  '<button type="button" class="icon-btn icon-btn-danger" data-loadout-delete="' + esc(loadout.agent_id) + '" aria-label="' + esc(t("common.delete")) + '">' + icon("trash") + "</button>";
              }
            }
          ], loadouts, { compact: true })
          : emptyState({ icon: "cpu", title: t("directory.loadouts.empty"), desc: t("directory.loadouts.desc") }));

      var add = host.querySelector("[data-loadout-add]");
      if (add) add.addEventListener("click", function () { openLoadoutForm(null, function () { renderView(); }); });
      each(host.querySelectorAll("[data-loadout-edit]"), function (btn) {
        btn.addEventListener("click", function () {
          openLoadoutForm(byId[btn.getAttribute("data-loadout-edit")], function () { renderView(); });
        });
      });
      each(host.querySelectorAll("[data-loadout-delete]"), function (btn) {
        btn.addEventListener("click", function () {
          var id = btn.getAttribute("data-loadout-delete");
          confirmDialog({ title: t("directory.loadouts.deleteConfirm"), body: '<div class="mono">' + esc(id) + "</div>", confirm: t("common.delete"), danger: true })
            .then(async function (ok) {
              if (!ok) return;
              try {
                await api("/api/loadouts/" + encodeURIComponent(id), { method: "DELETE" });
                toast(t("directory.loadouts.deleted"));
                renderView();
              } catch (err) { toast(err.message, "error"); }
            });
        });
      });
    } catch (err) {
      if (isStale(token)) return;
      host.innerHTML = errorState(err);
    }
  }

  function openLoadoutForm(loadout, onSaved) {
    var editing = !!loadout;
    var current = loadout || {
      agent_id: "", role: "reader", scopes: [], max_layer: "L1", max_items: 10,
      max_chars: 4000, read_only: true, can_propose: false,
      include_tags: [], exclude_tags: [], version: 0
    };
    openDrawer({
      title: editing ? t("directory.loadouts.edit") : t("directory.loadouts.add"),
      sub: editing ? current.agent_id : t("directory.tab.loadouts"),
      body:
        '<form data-loadout-form class="form-grid">' +
          fieldHtml({
            label: t("directory.loadouts.agent"), required: !editing, span: true,
            control: '<input class="input input-mono" id="%ID%" name="agent_id" value="' + esc(current.agent_id) + '"' + (editing ? " disabled" : "") + ">"
          }) +
          fieldHtml({
            label: t("directory.loadouts.role"),
            control: '<select class="select" id="%ID%" name="role">' +
              ["reader", "writer", "reviewer", "admin"].map(function (key) {
                return '<option value="' + key + '"' + (current.role === key ? " selected" : "") + ">" + esc(t("directory.role." + key)) + "</option>";
              }).join("") + "</select>"
          }) +
          fieldHtml({ label: t("directory.loadouts.maxLayer"), control: '<select class="select" id="%ID%" name="max_layer">' + ["L1", "L2", "L3"].map(function (key) { return '<option value="' + key + '"' + (current.max_layer === key ? " selected" : "") + ">" + key + "</option>"; }).join("") + "</select>" }) +
          fieldHtml({ label: t("directory.loadouts.scopes"), span: true, control: '<input class="input input-mono" id="%ID%" name="scopes" value="' + esc((current.scopes || []).join(", ")) + '">' }) +
          fieldHtml({ label: t("directory.loadouts.maxItems"), control: '<input class="input" id="%ID%" name="max_items" type="number" min="1" max="100" value="' + esc(current.max_items) + '">' }) +
          fieldHtml({ label: t("directory.loadouts.maxChars"), control: '<input class="input" id="%ID%" name="max_chars" type="number" min="1" value="' + esc(current.max_chars) + '">' }) +
          fieldHtml({ label: t("directory.loadouts.includeTags"), control: '<input class="input tag-input" id="%ID%" name="include_tags" value="' + esc((current.include_tags || []).join(", ")) + '">' }) +
          fieldHtml({ label: t("directory.loadouts.excludeTags"), control: '<input class="input tag-input" id="%ID%" name="exclude_tags" value="' + esc((current.exclude_tags || []).join(", ")) + '">' }) +
          fieldHtml({
            label: t("common.status"),
            control: '<div class="stack-sm"><label class="check"><input type="checkbox" id="%ID%" name="read_only"' + (current.read_only ? " checked" : "") + ">" + esc(t("directory.loadouts.readOnly")) + "</label>" +
              '<label class="check"><input type="checkbox" name="can_propose"' + (current.can_propose ? " checked" : "") + ">" + esc(t("directory.loadouts.canPropose")) + "</label></div>"
          }) +
        "</form>",
      foot: '<button type="button" class="btn" data-cancel>' + esc(t("common.cancel")) + "</button>" +
        '<button type="button" class="btn btn-primary" data-save>' + icon("save") + esc(t("common.save")) + "</button>",
      onMount: function (root) {
        var form = root.querySelector("[data-loadout-form]");
        var save = root.querySelector("[data-save]");
        root.querySelector("[data-cancel]").addEventListener("click", closeDrawer);
        save.addEventListener("click", async function () {
          var values = formValues(form);
          var agentId = editing ? current.agent_id : values.agent_id.trim();
          if (!agentId) {
            toast(t("directory.loadouts.required"), "warn");
            return;
          }
          var payload = {
            role: values.role,
            scopes: parseTags(values.scopes),
            max_layer: values.max_layer,
            max_items: Number(values.max_items) || 10,
            max_chars: Number(values.max_chars) || 4000,
            read_only: !!values.read_only,
            can_propose: !!values.can_propose,
            include_tags: parseTags(values.include_tags),
            exclude_tags: parseTags(values.exclude_tags)
          };
          if (editing && current.version) payload.expected_version = current.version;
          setBtnBusy(save, true, t("common.saving"));
          try {
            await api(editing ? "/api/loadouts/" + encodeURIComponent(agentId) : "/api/loadouts", {
              method: editing ? "PUT" : "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(Object.assign({ agent_id: agentId }, payload))
            });
            toast(t("directory.loadouts.saved"));
            closeDrawer();
            if (typeof onSaved === "function") onSaved();
          } catch (err) {
            toast(err.message, "error");
            setBtnBusy(save, false);
          }
        });
      }
    });
  }

  /* ---------- activity ---------- */
  async function viewActivity(root, params, token) {
    var tab = tabParam(params, ["audit", "mutations", "view"], "audit");
    var head = pageHead({ eyebrow: "activity.eyebrow", desc: "activity.desc" });
    root.innerHTML = head +
      '<div class="panel">' +
        tabsBar([
          { id: "audit", label: "activity.tab.audit", icon: "shield" },
          { id: "mutations", label: "activity.tab.mutations", icon: "database" },
          { id: "view", label: "activity.tab.view", icon: "book" }
        ], tab, "#/activity?tab=") +
        '<div class="panel-body" data-activity-host></div>' +
      "</div>";
    var host = root.querySelector("[data-activity-host]");
    if (tab === "mutations") await renderMutationsTab(host, token);
    else if (tab === "view") renderViewTab(host);
    else await renderAuditTab(host, token, params);
  }

  async function renderAuditTab(host, token, params) {
    var action = params.get("action") || "";
    var since = params.get("since") || "";
    var limit = params.get("limit") || "50";
    var query = new URLSearchParams({ limit: limit });
    if (action) query.set("action", action);
    if (since) query.set("since", String(new Date(since).getTime() / 1000));
    try {
      var data = await api("/v1/audit?" + query.toString());
      if (isStale(token)) return;
      var entries = data.entries || [];
      host.innerHTML =
        '<form class="toolbar" data-audit-form>' +
          '<input class="input input-mono" name="action" value="' + esc(action) + '" placeholder="' + esc(t("activity.audit.action")) + '">' +
          '<input class="input" name="since" type="datetime-local" value="' + esc(since) + '">' +
          '<input class="input" name="limit" type="number" min="1" max="500" value="' + esc(limit) + '" style="max-width:100px">' +
          '<button type="submit" class="btn btn-sm">' + icon("filter") + esc(t("common.apply")) + "</button>" +
        "</form>" +
        (entries.length
          ? '<div class="table-wrap"><table class="table table-compact"><thead><tr>' +
            ["common.time", "common.actor", "common.action", "common.target", "common.detail"].map(function (key) {
              return "<th>" + esc(t(key)) + "</th>";
            }).join("") + "</tr></thead><tbody>" +
            entries.map(function (entry) {
              var detail = JSON.stringify(entry.detail || {});
              return "<tr><td class=\"cell-mono\">" + esc(fmtTime(entry.ts)) + "</td>" +
                "<td class=\"cell-mono\">" + esc(entry.actor || "—") + "</td>" +
                "<td>" + chip(entry.action, "chip-info", "dot") + "</td>" +
                "<td class=\"cell-mono\">" + esc(entry.target || "—") + "</td>" +
                "<td><details><summary class=\"memo-id\">" + esc(shortId(detail, 44)) + "</summary><pre class=\"code code-plain\">" + esc(JSON.stringify(entry.detail || {}, null, 2)) + "</pre></details></td></tr>";
            }).join("") + "</tbody></table></div>"
          : emptyState({ icon: "shield", title: t("activity.audit.empty") }));

      var form = host.querySelector("[data-audit-form]");
      form.addEventListener("submit", function (event) {
        event.preventDefault();
        var values = formValues(form);
        navigate("activity", { tab: "audit", action: values.action, since: values.since, limit: values.limit });
      });
    } catch (err) {
      if (isStale(token)) return;
      host.innerHTML = errorState(err);
    }
  }

  async function renderMutationsTab(host, token) {
    try {
      var data = await api("/v1/mutations?limit=100");
      if (isStale(token)) return;
      var mutations = data.mutations || [];
      host.innerHTML = mutations.length
        ? tableHtml([
          { label: t("common.time"), cls: "cell-mono", render: function (m) { return esc(fmtTime(m.ts)); } },
          { label: t("common.action"), render: function (m) { return chip(m.action, "chip-info", "dot"); } },
          { label: t("common.id"), cls: "cell-mono", render: function (m) { return esc(shortId(m.record_id, 16)); } },
          {
            label: t("mem.form.entity") + " / " + t("mem.form.attr"),
            cls: "cell-mono",
            render: function (m) { return esc((m.entity || "—") + " / " + (m.attr || "—")); }
          },
          {
            label: t("activity.mutations.old") + " → " + t("activity.mutations.new"),
            render: function (m) {
              return '<span class="muted">' + esc(shortId(m.old_val == null ? "∅" : String(m.old_val), 26)) + "</span> → " +
                '<span class="mono">' + esc(shortId(m.new_val == null ? "∅" : String(m.new_val), 34)) + "</span>";
            }
          },
          { label: t("common.actor"), cls: "cell-mono", render: function (m) { return esc(m.actor || "—"); } },
          { label: t("activity.mutations.reason"), cls: "cell-mono", render: function (m) { return esc(m.reason || "—"); } }
        ], mutations, { compact: true })
        : emptyState({ icon: "database", title: t("activity.mutations.empty") });
    } catch (err) {
      if (isStale(token)) return;
      host.innerHTML = errorState(err);
    }
  }

  function renderViewTab(host) {
    host.innerHTML =
      '<form class="toolbar" data-view-form>' +
        '<label class="row-tight"><span class="label">' + esc(t("activity.view.days")) + "</span>" +
          '<input class="input" name="days" type="number" min="1" max="3650" value="7" style="max-width:110px"></label>' +
        '<button type="submit" class="btn btn-sm btn-primary">' + icon("play") + esc(t("activity.view.run")) + "</button>" +
      "</form>" +
      '<div data-view-result class="section-gap"></div>';
    var form = host.querySelector("[data-view-form]");
    var lastText = "";
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var days = formValues(form).days || "7";
      runInto(host.querySelector("[data-view-result]"), form.querySelector('[type="submit"]'),
        t("common.loading"),
        function () { return apiText("/v1/view?days=" + encodeURIComponent(days)); },
        function (res) {
          lastText = res.text || "";
          return '<div class="row" style="margin-bottom:8px">' +
            '<button type="button" class="btn btn-sm" data-view-download>' + icon("download") + esc(t("activity.view.download")) + "</button></div>" +
            codeBlock(lastText, { tall: true });
        });
    });
    host.addEventListener("click", function (event) {
      var btn = event.target.closest("[data-view-download]");
      if (!btn) return;
      if (!lastText) {
        toast(t("activity.view.empty"), "warn");
        return;
      }
      var blob = new Blob([lastText], { type: "text/markdown;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "tiermem-view.md";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(function () { URL.revokeObjectURL(url); }, 3000);
    });
  }

  /* ---------- settings ---------- */
  async function viewSettings(root, params, token) {
    var head = pageHead({ eyebrow: "settings.eyebrow", desc: "settings.desc" });
    try {
      var results = await Promise.all([
        api("/api/config"),
        api("/api/buffer/status").catch(function () { return null; }),
        api("/api/web-auth/me").catch(function () { return null; }),
        state.status ? Promise.resolve(state.status) : api("/api/status").catch(function () { return null; })
      ]);
      if (isStale(token)) return;
      var configData = results[0] || {};
      var config = configData.config || {};
      state.config = config;
      var status = results[3];
      if (status) state.status = status;
      root.innerHTML = head + renderSettings(configData, results[1], results[2], status);
      bindSettings(root, configData, results[1]);
    } catch (err) {
      if (isStale(token)) return;
      root.innerHTML = head + errorState(err);
    }
  }

  function renderSettings(configData, bufferStatus, me, status) {
    var config = configData.config || {};
    var embedding = config.embedding || {};
    var consolidator = config.consolidator || {};
    var identity = (status && status.identity) || {};
    var stats = (status && status.stats) || {};
    var buffer = bufferStatus || {};
    var consState = buffer.consolidator || {};
    var authenticated = !!(me && me.authenticated);

    var appearance = panel({
      index: "01",
      title: t("settings.section.appearance"),
      body: '<div class="stack-sm">' +
          '<div class="between"><span class="label">' + esc(t("settings.lang")) + "</span>" +
            '<div class="lang-switch">' +
              CATALOG.LANGS.map(function (code) {
                return '<button type="button" data-set-lang="' + code + '" aria-pressed="' + (lang === code ? "true" : "false") + '">' +
                  (code === "zh" ? "中文" : "EN") + "</button>";
              }).join("") +
            "</div>" +
          "</div>" +
          '<div class="between"><span class="label">' + esc(t("settings.theme")) + "</span>" +
            '<select class="select" data-theme-select style="max-width:170px">' +
              '<option value="dark"' + (currentTheme() === "dark" ? " selected" : "") + ">" + esc(t("settings.theme.dark")) + "</option>" +
              '<option value="light"' + (currentTheme() === "light" ? " selected" : "") + ">" + esc(t("settings.theme.light")) + "</option>" +
            "</select>" +
          "</div>" +
        "</div>"
    });

    var identityPanel = panel({
      index: "02",
      title: t("settings.section.identity"),
      body: kvList([
          [t("settings.identity.tenant"), identity.tenant_id || "—"],
          [t("settings.identity.project"), identity.project_id || "—"],
          [t("settings.identity.agent"), identity.agent_id || "—"],
          [t("settings.identity.user"), identity.user_id || "—"],
          [t("settings.identity.team"), identity.team_id || "—"],
          [t("settings.identity.mode"), (me && me.auth_mode) || identity.auth_mode || "—"],
          [t("settings.identity.webAuth"), config.web_auth_enabled ? t("settings.identity.webAuthOn") : t("settings.identity.webAuthOff")]
        ]) +
        '<div class="form-actions">' +
          '<button type="button" class="btn btn-sm" data-logout' + (authenticated ? "" : " disabled") + ">" +
            icon("logout") + esc(t("settings.identity.logout")) + "</button>" +
        "</div>"
    });

    var modelPanel = panel({
      index: "03",
      title: t("settings.section.embedding"),
      body:
        '<form data-config-form>' +
          '<div class="form-grid">' +
            fieldHtml({ label: t("settings.embedding.base"), span: true, hint: t("settings.embedding.baseHint"), control: '<input class="input input-mono" id="%ID%" name="embed_base_url" value="' + esc(embedding.base_url || "") + '">' }) +
            fieldHtml({ label: t("settings.embedding.model"), control: '<input class="input input-mono" id="%ID%" name="embed_model" value="' + esc(embedding.model || "") + '">' }) +
            fieldHtml({ label: t("settings.embedding.dim"), control: '<input class="input" id="%ID%" name="embed_dim" type="number" min="1" value="' + esc(embedding.dim || 1024) + '">' }) +
            fieldHtml({ label: t("settings.embedding.timeout"), control: '<input class="input" id="%ID%" name="embed_timeout" type="number" min="1" step="0.5" value="' + esc(embedding.timeout || 10) + '">' }) +
            fieldHtml({ label: t("settings.embedding.key"), hint: t("settings.embedding.keyHint"), control: '<input class="input input-mono" id="%ID%" name="embed_api_key" type="password" autocomplete="off" placeholder="' + esc(embedding.api_key_masked || "") + '">' }) +
            fieldHtml({ label: t("settings.embedding.halfLife"), control: '<input class="input" id="%ID%" name="half_life_days" type="number" min="1" step="0.5" value="' + esc(config.half_life_days || 30) + '">' }) +
          "</div>" +
          '<div class="subhead">' + esc(t("settings.defaults.scope")) + "</div>" +
          '<div class="form-grid">' +
            fieldHtml({
              label: t("settings.defaults.scope"),
              control: '<select class="select" id="%ID%" name="default_scope">' +
                ["agent", "project", "global"].map(function (key) {
                  return '<option value="' + key + '"' + (config.default_scope === key ? " selected" : "") + ">" + esc(t("scope." + key)) + "</option>";
                }).join("") + "</select>"
            }) +
            fieldHtml({ label: t("settings.defaults.project"), control: '<input class="input input-mono" id="%ID%" name="default_project" value="' + esc(config.default_project || "") + '">' }) +
            fieldHtml({ label: t("settings.defaults.agent"), control: '<input class="input input-mono" id="%ID%" name="default_agent" value="' + esc(config.default_agent || "") + '">' }) +
          "</div>" +
          '<div class="subhead">' + esc(t("settings.section.consolidator")) + "</div>" +
          '<div class="form-grid">' +
            fieldHtml({
              label: t("settings.consolidator.enabled"),
              control: '<label class="check"><input type="checkbox" id="%ID%" name="cons_enabled"' + (consolidator.enabled ? " checked" : "") + ">" + esc(t("common.enabled")) + "</label>"
            }) +
            fieldHtml({ label: t("settings.consolidator.everyN"), control: '<input class="input" id="%ID%" name="cons_every" type="number" min="1" max="100" value="' + esc(consolidator.every_n_turns || 6) + '">' }) +
            fieldHtml({ label: t("settings.consolidator.base"), control: '<input class="input input-mono" id="%ID%" name="llm_base_url" value="' + esc(consolidator.llm_base_url || "") + '">' }) +
            fieldHtml({ label: t("settings.consolidator.model"), control: '<input class="input input-mono" id="%ID%" name="llm_model" value="' + esc(consolidator.llm_model || "") + '">' }) +
            fieldHtml({ label: t("settings.consolidator.key"), span: true, control: '<input class="input input-mono" id="%ID%" name="llm_api_key" type="password" autocomplete="off" placeholder="' + esc(consolidator.llm_api_key_masked || "") + '">' }) +
          "</div>" +
          '<div class="form-actions">' +
            '<button type="button" class="btn btn-primary" data-save-config>' + icon("save") + esc(t("settings.save")) + "</button>" +
            '<button type="button" class="btn" data-test-embedding>' + icon("spark") + esc(t("settings.embedding.test")) + "</button>" +
            '<button type="button" class="btn" data-test-llm>' + icon("cpu") + esc(t("settings.consolidator.test")) + "</button>" +
          "</div>" +
          '<div data-config-result class="section-gap"></div>' +
        "</form>"
    });

    var consChips = chip(t("settings.consolidator.buffer") + " " + fmtNum(buffer.buffer_count || 0), "chip-info", "layers") +
      chip(consState.running ? t("settings.consolidator.running") : (consState.enabled === false ? t("common.disabled") : t("common.enabled")),
        consState.running ? "chip-warn" : consState.enabled === false ? "chip-quiet" : "chip-ok", "cpu") +
      (consState.last_run ? chip(t("settings.consolidator.lastRun") + " " + ago(consState.last_run), "chip-quiet", "clock") : "") +
      (consState.last_error ? chip(t("settings.consolidator.lastError"), "chip-danger", "alert") : "");

    var bufferPanel = panel({
      index: "04",
      title: t("settings.section.buffer"),
      body:
        '<div class="chip-row" data-buffer-status>' + consChips + "</div>" +
        '<form class="stack-sm" data-buffer-form style="margin-top:12px">' +
          '<textarea class="textarea" name="text" rows="3" placeholder="' + esc(t("settings.buffer.textPlaceholder")) + '"></textarea>' +
          '<div class="row">' +
            '<select class="select" name="role" style="max-width:150px">' +
              ["user", "assistant"].map(function (role) {
                return '<option value="' + role + '">' + esc(t("role." + role)) + "</option>";
              }).join("") +
            "</select>" +
            '<button type="submit" class="btn btn-sm">' + icon("upload") + esc(t("settings.buffer.push")) + "</button>" +
            '<button type="button" class="btn btn-sm" data-consolidate-now>' + icon("play") + esc(t("settings.consolidator.now")) + "</button>" +
          "</div>" +
        "</form>" +
        '<div data-buffer-result class="section-gap"></div>'
    });

    var dataPanel = panel({
      index: "05",
      title: t("settings.section.data"),
      body:
        '<div class="chip-row">' +
          '<button type="button" class="btn btn-sm" data-backup>' + icon("download") + esc(t("settings.data.backup")) + "</button>" +
          '<button type="button" class="btn btn-sm" data-gc-dry>' + icon("search") + esc(t("settings.data.gcDry")) + "</button>" +
          '<button type="button" class="btn btn-sm btn-danger" data-gc-run>' + icon("trash") + esc(t("settings.data.gcRun")) + "</button>" +
        "</div>" +
        '<div class="help" style="margin-top:8px">' + esc(t("settings.data.backupHint")) + "<br>" + esc(t("settings.data.gcHint")) + "</div>" +
        '<div class="hr"></div>' +
        kvList([
          [t("settings.data.dbPath"), stats.db_path || config.db_path || "—", true],
          [t("settings.data.dbSize"), fmtBytes(stats.db_size), true]
        ]) +
        '<div data-gc-result class="section-gap"></div>'
    });

    var origin = location.origin && location.origin !== "null" ? location.origin : "http://localhost:8765";
    var mcpPanel = panel({
      index: "06",
      title: t("settings.section.mcp"),
      body:
        '<p class="help">' + esc(t("settings.mcp.hint", { origin: origin })) + "</p>" +
        '<div class="snippet-tabs" data-mcp-tabs>' +
          ["Antigravity", "OpenCode", "Muse", "AstrBot"].map(function (client, index) {
            return '<button type="button" data-mcp-client="' + client + '"' + (index === 0 ? ' class="active"' : "") + ">" + client + "</button>";
          }).join("") +
        "</div>" +
        codeBlock(mcpSnippet("Antigravity"), { tall: true }) +
        '<div class="form-actions"><button type="button" class="btn btn-sm" data-copy-mcp>' + icon("copy") + esc(t("settings.mcp.copy")) + "</button></div>"
    });

    var endpoints = (status && status.endpoints) || {};
    var endpointRows = Object.keys(endpoints).map(function (key) { return [key, endpoints[key], true]; });
    var aboutPanel = panel({
      index: "07",
      title: t("settings.section.about"),
      body: kvList([
          [t("settings.about.version"), (status && status.version) || "—"],
          [t("settings.about.service"), (status && status.service) || "tiermem-core"],
          [t("settings.about.fts"), stats.fts5 ? "FTS5" : "LIKE"],
          [t("settings.about.acl"), config.v3_acl_mode || "off"]
        ]) +
        '<div class="detail-block"><div class="detail-title">' + esc(t("settings.about.security")) + "</div>" +
          ((config.security_notices || []).length
            ? config.security_notices.map(function (item) { return notice("warn", "shield", esc(item)); }).join("")
            : '<div class="hint-inline">' + esc(t("settings.about.noSecurity")) + "</div>") +
        "</div>" +
        (endpointRows.length
          ? '<div class="detail-block"><div class="detail-title">' + esc(t("settings.about.endpoints")) + "</div>" +
            "<details><summary class=\"memo-id\">" + esc(t("settings.about.endpoints")) + " (" + endpointRows.length + ")</summary>" +
            kvList(endpointRows) + "</details></div>"
          : "")
    });

    return '<div class="grid grid-2">' + appearance + identityPanel + "</div>" +
      '<div class="section-gap">' + modelPanel + "</div>" +
      '<div class="grid grid-2 section-gap">' + bufferPanel + dataPanel + "</div>" +
      '<div class="grid grid-2 section-gap">' + mcpPanel + aboutPanel + "</div>";
  }

  function mcpSnippet(client) {
    var origin = location.origin && location.origin !== "null" ? location.origin : "http://localhost:8765";
    var headers = { Authorization: "Bearer ${TIERMEM_TOKEN}" };
    var config;
    if (client === "OpenCode") {
      config = { mcp: { tiermem: { type: "remote", url: origin + "/mcp", headers: headers } } };
    } else if (client === "Muse") {
      config = { mcpServers: { tiermem: { type: "sse", url: origin + "/sse", headers: headers } } };
    } else {
      config = { mcpServers: { tiermem: { type: "streamable-http", url: origin + "/mcp", headers: headers } } };
    }
    return JSON.stringify(config, null, 2);
  }

  function bindSettings(root, configData, bufferStatus) {
    each(root.querySelectorAll("[data-set-lang]"), function (btn) {
      btn.addEventListener("click", function () { setLanguage(btn.getAttribute("data-set-lang")); });
    });
    var themeSelect = root.querySelector("[data-theme-select]");
    if (themeSelect) {
      themeSelect.addEventListener("change", function () { setTheme(themeSelect.value, true); });
    }
    var logout = root.querySelector("[data-logout]");
    if (logout) {
      logout.addEventListener("click", function () {
        confirmDialog({ title: t("settings.identity.logoutConfirm"), confirm: t("settings.identity.logout"), danger: true })
          .then(async function (ok) {
            if (!ok) return;
            try {
              await api("/api/web-auth/logout", { method: "POST" });
              toast(t("toast.ok"));
              renderView();
            } catch (err) { toast(err.message, "error"); }
          });
      });
    }

    var form = root.querySelector("[data-config-form]");
    if (form) {
      var resultHost = root.querySelector("[data-config-result]");
      var save = root.querySelector("[data-save-config]");
      var testEmbed = root.querySelector("[data-test-embedding]");
      var testLlm = root.querySelector("[data-test-llm]");

      save.addEventListener("click", async function () {
        var values = formValues(form);
        var embedding = {
          base_url: values.embed_base_url,
          model: values.embed_model,
          dim: Number(values.embed_dim) || 1024,
          timeout: Number(values.embed_timeout) || 10
        };
        if (values.embed_api_key) embedding.api_key = values.embed_api_key;
        var consolidator = {
          enabled: !!values.cons_enabled,
          every_n_turns: Number(values.cons_every) || 6,
          llm_base_url: values.llm_base_url,
          llm_model: values.llm_model
        };
        if (values.llm_api_key) consolidator.llm_api_key = values.llm_api_key;
        setBtnBusy(save, true, t("common.saving"));
        try {
          await api("/api/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              embedding: embedding,
              consolidator: consolidator,
              half_life_days: Number(values.half_life_days) || 30,
              default_scope: values.default_scope,
              default_project: values.default_project,
              default_agent: values.default_agent
            })
          });
          toast(t("settings.saved"));
          if (resultHost) resultHost.innerHTML = notice("signal", "check", esc(t("settings.saved")));
        } catch (err) {
          toast(err.message, "error");
          if (resultHost) resultHost.innerHTML = notice("danger", "alert", esc(err.message));
        } finally {
          setBtnBusy(save, false);
        }
      });

      testEmbed.addEventListener("click", function () {
        var values = formValues(form);
        var payload = { embedding: { base_url: values.embed_base_url, model: values.embed_model, dim: Number(values.embed_dim) || 1024, timeout: Number(values.embed_timeout) || 10 } };
        if (values.embed_api_key) payload.embedding.api_key = values.embed_api_key;
        setBtnBusy(testEmbed, true, t("settings.embedding.testing"));
        api("/api/config/test-embedding", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        }).then(function (result) {
          var msg = t("settings.embedding.testOk", {
            dim: result && result.dim != null ? result.dim : "—",
            ms: result && result.latency_ms != null ? result.latency_ms : "—"
          });
          toast(msg);
          if (resultHost) resultHost.innerHTML = notice("signal", "spark", esc(msg) + " · " + esc(JSON.stringify(result)));
        }).catch(function (err) {
          toast(t("settings.embedding.testFail"), "error");
          if (resultHost) resultHost.innerHTML = notice("danger", "alert", esc(t("settings.embedding.testFail")) + ": " + esc(err.message));
        }).finally(function () { setBtnBusy(testEmbed, false); });
      });

      testLlm.addEventListener("click", function () {
        var values = formValues(form);
        var payload = { consolidator: { llm_base_url: values.llm_base_url, llm_model: values.llm_model } };
        if (values.llm_api_key) payload.consolidator.llm_api_key = values.llm_api_key;
        setBtnBusy(testLlm, true, t("common.loading"));
        api("/api/config/test-llm", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        }).then(function (result) {
          var msg = t("settings.consolidator.testOk", {
            model: result && result.model != null ? result.model : (values.llm_model || "—"),
            ms: result && result.latency_ms != null ? result.latency_ms : "—"
          });
          toast(msg);
          if (resultHost) resultHost.innerHTML = notice("signal", "cpu", esc(msg) + " · " + esc(JSON.stringify(result)));
        }).catch(function (err) {
          toast(err.message, "error");
          if (resultHost) resultHost.innerHTML = notice("danger", "alert", esc(err.message));
        }).finally(function () { setBtnBusy(testLlm, false); });
      });
    }

    var bufferForm = root.querySelector("[data-buffer-form]");
    if (bufferForm) {
      var bufferResult = root.querySelector("[data-buffer-result]");
      bufferForm.addEventListener("submit", async function (event) {
        event.preventDefault();
        var values = formValues(bufferForm);
        if (!values.text.trim()) {
          toast(t("settings.buffer.required"), "warn");
          return;
        }
        var btn = bufferForm.querySelector('[type="submit"]');
        setBtnBusy(btn, true, t("common.saving"));
        try {
          var result = await api("/api/buffer/ingest", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: values.text.trim(), role: values.role })
          });
          toast(t("settings.buffer.pushed", { n: result.buffer_count }));
          bufferForm.reset();
          var host = root.querySelector("[data-buffer-status]");
          if (host) host.insertAdjacentHTML("afterbegin", chip(t("settings.consolidator.buffer") + " " + fmtNum(result.buffer_count), "chip-info", "layers"));
        } catch (err) {
          toast(err.message, "error");
        } finally {
          setBtnBusy(btn, false);
        }
      });
      var now = root.querySelector("[data-consolidate-now]");
      now.addEventListener("click", function () {
        runInto(bufferResult, now, t("settings.consolidator.running"),
          function () { return api("/api/buffer/consolidate", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" }); },
          function (result) {
            var ok = result && result.ok;
            var skipped = result && result.skipped;
            var label = ok
              ? (skipped
                ? t("settings.consolidator.skipped", {
                  reason: tOr("settings.consolidator.reason." + (result.reason || ""), result.reason || "")
                })
                : t("settings.consolidator.done", {
                  turns: fmtNum(result.processed_turns || 0),
                  stored: fmtNum(result.stored || 0)
                }))
              : t("common.error");
            return '<div class="chip-row">' +
              chip(label, ok ? (skipped ? "chip-warn" : "chip-ok") : "chip-danger", ok ? "check" : "alert") +
              (result && result.reason && !skipped ? chip(tOr("settings.consolidator.reason." + result.reason, result.reason), "chip-quiet") : "") +
              "</div>" + codeBlock(JSON.stringify(result, null, 2));
          });
      });
    }

    var backup = root.querySelector("[data-backup]");
    if (backup) backup.addEventListener("click", function () { downloadFile("/api/backup", "tiermem.db"); });
    var gcHost = root.querySelector("[data-gc-result]");
    var gcDry = root.querySelector("[data-gc-dry]");
    var gcRun = root.querySelector("[data-gc-run]");
    if (gcDry) {
      gcDry.addEventListener("click", function () {
        runInto(gcHost, gcDry, t("common.loading"),
          function () { return api("/api/gc", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dry_run: true }) }); },
          renderGcResult);
      });
    }
    if (gcRun) {
      gcRun.addEventListener("click", function () {
        confirmDialog({ title: t("settings.data.gcRun"), body: esc(t("settings.data.gcHint")), confirm: t("common.confirm"), danger: true })
          .then(function (ok) {
            if (!ok) return;
            runInto(gcHost, gcRun, t("common.loading"),
              function () { return api("/api/gc", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dry_run: false }) }); },
              renderGcResult);
          });
      });
    }

    var mcpTabs = root.querySelector("[data-mcp-tabs]");
    if (mcpTabs) {
      mcpTabs.addEventListener("click", function (event) {
        var btn = event.target.closest("[data-mcp-client]");
        if (!btn) return;
        each(mcpTabs.querySelectorAll("button"), function (node) { node.classList.toggle("active", node === btn); });
        var client = btn.getAttribute("data-mcp-client");
        var mcpPanelEl = mcpTabs.closest(".panel");
        var pre = mcpPanelEl ? mcpPanelEl.querySelector("pre.code") : null;
        if (pre) pre.textContent = mcpSnippet(client);
      });
      var copyMcp = root.querySelector("[data-copy-mcp]");
      if (copyMcp) {
        copyMcp.addEventListener("click", function () {
          var active = mcpTabs.querySelector("button.active");
          copyText(mcpSnippet(active ? active.getAttribute("data-mcp-client") : "Antigravity"));
        });
      }
    }
  }

  function renderGcResult(result) {
    var expired = result.expired_ids || [];
    var archived = result.archived_ids || [];
    return '<div class="chip-row">' +
        chip(result.dry_run ? bi("GC 演练", "GC dry run") : bi("GC 已执行", "GC applied"), result.dry_run ? "chip-info" : "chip-warn", "trash") +
        chip(t("mem.expired") + " " + fmtNum(result.expired != null ? result.expired : expired.length), "chip-quiet") +
        chip(t("mem.archived") + " " + fmtNum(result.archived != null ? result.archived : archived.length), "chip-quiet") +
      "</div>" +
      (expired.length || archived.length ? codeBlock(JSON.stringify({ expired_ids: expired, archived_ids: archived }, null, 2)) : "");
  }

  /* ---------- demo data (read-only preview when the API is unreachable) ---------- */
  function nowSec() { return Date.now() / 1000; }
  function isoAgo(seconds) { return new Date((nowSec() - seconds) * 1000).toISOString(); }

  function demoMemory(overrides) {
    return Object.assign({
      id: "mem_demo", text: "", scope: "project", tenant_id: "acme-lab",
      project: "tiermem-core", agent: "ops-agent", user_id: "ops-user",
      tags: [], meta: {}, created_at: nowSec() - 86400, updated_at: nowSec() - 3600,
      has_embedding: true, dedupe_key: "", valid_from: null, valid_until: null,
      supersedes_id: null, importance: 0.5, access_count: 0, last_accessed_at: null,
      ttl_days: null, archived: 0, entity: "", attr: "", val: "", source_ref: "",
      revision: 1, evidence_refs: [], visibility: "team", owner_agent: "",
      team_id: "core-team", acl_allowlist: [], layer: "L2"
    }, overrides || {});
  }

  function demoGuardrail(overrides) {
    return Object.assign({
      id: "grd_demo", tenant_id: "acme-lab", scope: "global", project: "",
      entity: "", rule: "", severity: "hard", evidence_ref: "", status: "active",
      valid_from: isoAgo(86400 * 30), valid_until: null, hit_count: 0,
      last_hit_at: null, created_at: isoAgo(86400 * 30), updated_at: isoAgo(86400)
    }, overrides || {});
  }

  function demoEdge(id, src, relation, dst, fact, extra) {
    return Object.assign({
      id: id, rowid: id, tenant_id: "acme-lab", project_id: "tiermem-core",
      src_entity: src, dst_entity: dst, src: src, dst: dst, src_id: "", dst_id: "",
      relation: relation, fact: fact, valid_from: null, valid_until: null,
      recorded_at: null, confidence: 0.9, source_ref: "repo://tiermem-core/infra",
      weight: 1.0, created_at: nowSec() - 86400
    }, extra || {});
  }

  var demoCache = null;
  function demoData() {
    if (demoCache) return demoCache;
    var memories = [
      demoMemory({
        id: "mem_7f3a91c2e4b8", text: "生产环境 Tiermem 监听 localhost:8765，由 systemd 的 tiermem.service 托管，反向代理走 Cloudflare Tunnel。",
        scope: "project", tags: ["ops", "production"], importance: 0.92, access_count: 27,
        entity: "tiermem", attr: "listen", val: "localhost:8765", source_ref: "runbook/deploy.md",
        dedupe_key: "tiermem.listen", revision: 3, layer: "L2",
        meta: { verified: true, runbook: "deploy.md#listen" }
      }),
      demoMemory({
        id: "mem_2b8d4e1f9a03", text: "回复默认使用中文；代码、命令与标识符保留英文原文。",
        scope: "global", project: "", agent: "", tags: ["preference", "language"],
        importance: 0.84, access_count: 63, source_ref: "user/preferences",
        meta: { half_life: 365 }
      }),
      demoMemory({
        id: "mem_9c1e5a7d2f60", text: "API token 每 30 天轮换一次，旧 token 保留 7 天过渡期后再吊销。",
        scope: "agent", tags: ["security", "tokens"], importance: 0.88, access_count: 12,
        entity: "api-token", attr: "rotation_days", val: "30", source_ref: "policy/security.md",
        layer: "L2"
      }),
      demoMemory({
        id: "mem_4a6f0b3c8d51", text: "数据库为单文件 SQLite，路径 /srv/tiermem/data/tiermem.db，开启 WAL 与 FTS5。",
        scope: "project", tags: ["infra", "sqlite"], importance: 0.77, access_count: 19,
        entity: "tiermem-db", attr: "path", val: "/srv/tiermem/data/tiermem.db",
        source_ref: "docs/architecture.md", layer: "L3"
      }),
      demoMemory({
        id: "mem_6d2c9e4b1a87", text: "部署窗口固定在每周四 02:00–04:00（UTC+8），变更需提前一天在群里公告。",
        scope: "project", tags: ["ops", "deploy"], importance: 0.69, access_count: 8,
        source_ref: "ops/change-policy", layer: "L2"
      }),
      demoMemory({
        id: "mem_0e8b3f6a2c19", text: "旧网关地址 0.0.0.0:8765（已废弃，2026-11 起仅回环监听）。",
        scope: "project", tags: ["ops", "deprecated"], importance: 0.35, access_count: 2,
        valid_until: nowSec() - 86400 * 20, revision: 2, source_ref: "runbook/deploy.md",
        meta: { superseded_by: "mem_7f3a91c2e4b8" }
      }),
      demoMemory({
        id: "mem_5f9a2c7e4d16", text: "向量模型使用 BAAI/bge-m3（1024 维），经 ModelScope 推理端点调用。",
        scope: "agent", tags: ["embedding", "models"], importance: 0.72, access_count: 15,
        entity: "embedding-model", attr: "name", val: "BAAI/bge-m3", source_ref: "config/embedding"
      })
    ];
    var guardrails = [
      demoGuardrail({
        id: "grd_5e1f0a9c", rule: "生产数据库严禁执行 DROP TABLE。", severity: "hard",
        scope: "global", hit_count: 12, last_hit_at: isoAgo(7200),
        evidence_ref: "incident/2026-04-postmortem"
      }),
      demoGuardrail({
        id: "grd_8b2d7c4e", rule: "对外回复价格前必须核对最新报价单。", severity: "soft",
        scope: "entity", entity: "pricing", hit_count: 3, last_hit_at: isoAgo(86400 * 3)
      }),
      demoGuardrail({
        id: "grd_1a6c3e8f", rule: "向量检索优先使用 bge-m3 模型。", severity: "info",
        scope: "project", project: "tiermem-core", hit_count: 0
      })
    ];
    var edges = [
      demoEdge(1, "api-gateway", "routes_to", "tiermem-core", "网关把 /api 请求转发到 tiermem-core"),
      demoEdge(2, "api-gateway", "reads", "sqlite-db", "网关健康检查读取数据库元信息"),
      demoEdge(3, "ops-agent", "operates", "api-gateway", "运维智能体负责网关的部署与回滚"),
      demoEdge(4, "wechat-bridge", "calls", "api-gateway", "微信桥通过网关访问记忆接口"),
      demoEdge(5, "bge-m3", "embedded_by", "tiermem-core", "记忆写入时由 bge-m3 生成向量"),
      demoEdge(6, "tiermem-core", "persists_to", "sqlite-db", "核心服务把记忆持久化到 SQLite"),
      demoEdge(7, "ops-user", "owns", "ops-agent", "Ops User 负责运维智能体"),
      demoEdge(8, "ops-agent", "alerts_via", "pushhub", "告警经 PushHub 推送"),
      demoEdge(9, "review-bot", "reviews", "tiermem-core", "复核机器人审阅候选记忆"),
      demoEdge(10, "memory-schema", "defines", "sqlite-db", "记忆表结构定义在 sqlite-db"),
      demoEdge(11, "wechat-bridge", "fallback", "pushhub", "微信不可用时降级到 PushHub"),
      demoEdge(12, "ops-agent", "escalates", "review-bot", "高风险变更升级给复核机器人")
    ];
    var degrees = {};
    edges.forEach(function (edge) {
      degrees[edge.src_entity] = (degrees[edge.src_entity] || 0) + 1;
      degrees[edge.dst_entity] = (degrees[edge.dst_entity] || 0) + 1;
    });
    function node(key, kind, name, summary) {
      return {
        canonical_key: key, kind: kind, name: name, summary: summary || "",
        status: "active", source_ref: "repo://tiermem-core/infra/" + key + ".yaml",
        created_at: isoAgo(86400 * 40), updated_at: isoAgo(3600 * 5),
        last_accessed_at: isoAgo(600), access_count: (degrees[key] || 1) * 7,
        degree: degrees[key] || 0, tenant_id: "acme-lab"
      };
    }
    var nodes = [
      node("api-gateway", "service", "API Gateway", "统一入口，负责鉴权、限流与路由。"),
      node("tiermem-core", "project", "TierMem Core", "单文件 SQLite 记忆中枢。"),
      node("sqlite-db", "database", "SQLite", "WAL + FTS5 的单文件数据库。"),
      node("ops-agent", "agent", "Ops Agent", "负责部署、巡检与回滚。"),
      node("wechat-bridge", "service", "WeChat Bridge", "微信机器人桥接服务。"),
      node("bge-m3", "tool", "bge-m3", "1024 维向量嵌入模型。"),
      node("ops-user", "person", "Ops User", "项目负责人。"),
      node("pushhub", "service", "PushHub", "告警推送网关。"),
      node("review-bot", "agent", "Review Bot", "候选记忆复核智能体。"),
      node("memory-schema", "concept", "Memory Schema", "分层记忆的表结构约定。")
    ];
    var graph = {
      ok: true, nodes: nodes, edges: edges,
      guardrail_counts: {
        total: guardrails.length, active: guardrails.length,
        by_severity: { hard: 1, soft: 1, info: 1 },
        by_scope: { global: 1, entity: 1, project: 1 }
      },
      stats: {
        node_count: nodes.length, edge_count: edges.length, active_edge_count: edges.length,
        total_edge_count: edges.length, guardrail_count: guardrails.length,
        active_guardrail_count: guardrails.length, memory_count: memories.length
      }
    };
    var identity = {
      tenant_id: "acme-lab", project_id: "tiermem-core", agent_id: "ops-agent",
      user_id: "ops-user", team_id: "core-team", auth_mode: "web-session"
    };
    var config = {
      db_path: "/srv/tiermem/data/tiermem.db", default_tenant: "acme-lab",
      default_scope: "agent", default_project: "tiermem-core", default_agent: "ops-agent",
      allow_localhost: true, trusted_proxies: [], allowed_hosts: [], allowed_origins: [],
      cookie_secure: true, token_count: 3, web_auth_enabled: true,
      embedding: {
        enabled: true, base_url: "https://api-inference.modelscope.cn/v1",
        model: "BAAI/bge-m3", dim: 1024, timeout: 10, has_key: true,
        api_key_masked: "********"
      },
      half_life_days: 30,
      consolidator: {
        enabled: true, every_n_turns: 6, llm_base_url: "https://api.deepseek.com/v1",
        llm_model: "deepseek-chat", has_llm_key: true, llm_api_key_masked: "********"
      },
      v3_review_queue: true, v3_acl_mode: "shadow", acl_enforced: false,
      security_notices: ["允许本地回环访问（开发模式）。"],
      env_overrides: [], rerank: { enabled: false, base_url: "", model: "" }
    };
    var stats = {
      total: 1284, by_scope: { global: 214, project: 703, agent: 367 },
      projects: 6, agents: 11, latest: nowSec() - 5400, kg_edges: edges.length,
      fts5: true, db_size: 7864320, db_path: config.db_path,
      active: 1176, historical: 108, orphan_source: 18, mutation_log: 2041
    };
    var status = {
      ok: true, service: "tiermem-core", version: "1.0.1",
      identity: identity, stats: stats,
      embedding: { enabled: true, provider: "openai-compatible", model: "BAAI/bge-m3", dim: 1024, base_url: config.embedding.base_url, timeout: 10, has_key: true },
      config: config, tools: ["remember", "recall", "forget", "profile", "list"],
      endpoints: {
        mcp: "/mcp", sse: "/sse", healthz: "/healthz", memories: "/api/memories",
        config: "/api/config", recall: "/api/recall", candidates: "/api/candidates",
        scopes: "/api/scopes", bindings: "/api/bindings", loadouts: "/api/loadouts",
        guardrails: "/api/guardrails", context_pack: "/api/context-pack",
        context_compile: "/api/context/compile", write_gate: "/api/write-gate",
        graph: "/api/graph", lint: "/api/lint", audit: "/v1/audit", view: "/v1/view"
      }
    };
    var candidates = [
      {
        candidate_id: "cand_a1b2c3d4", tenant_id: "acme-lab", version: 2,
        family: "write_gate", status: "pending", scope: "project",
        project: "tiermem-core", agent: "ops-agent",
        text: "部署窗口固定在每周四 02:00–04:00（UTC+8），变更需提前一天公告。",
        proposal: { text: "部署窗口固定在每周四 02:00–04:00（UTC+8），变更需提前一天公告。" },
        evidence_refs: [{ source_type: "memory", source_id: "mem_6d2c9e4b1a87" }],
        target_ref: "mem_6d2c9e4b1a87", reason: "durable operational decision",
        decision_reason: "", created_by: "write-gate", created_at: nowSec() - 7200,
        decided_by: "", decided_at: null
      },
      {
        candidate_id: "cand_e5f6a7b8", tenant_id: "acme-lab", version: 1,
        family: "maintenance_review", status: "pending", scope: "agent",
        project: "tiermem-core", agent: "review-bot",
        text: "Review near_duplicate: two records describe the same listen address.",
        proposal: { text: "Review near_duplicate: two records describe the same listen address." },
        evidence_refs: [{ source_type: "memory", source_id: "mem_7f3a91c2e4b8" }],
        target_ref: "mem_7f3a91c2e4b8", reason: "text similarity above threshold",
        decision_reason: "", created_by: "consolidator", created_at: nowSec() - 86400,
        decided_by: "", decided_at: null
      },
      {
        candidate_id: "cand_9c8d7e6f", tenant_id: "acme-lab", version: 1,
        family: "write_gate", status: "approved", scope: "project",
        project: "tiermem-core", agent: "ops-agent",
        text: "生产环境 Tiermem 监听 localhost:8765。",
        proposal: { text: "生产环境 Tiermem 监听 localhost:8765。" },
        evidence_refs: [], target_ref: "", reason: "durable fact",
        decision_reason: "verified against runbook", created_by: "write-gate",
        created_at: nowSec() - 86400 * 2, decided_by: "ops-user", decided_at: nowSec() - 86400
      },
      {
        candidate_id: "cand_3a2b1c0d", tenant_id: "acme-lab", version: 1,
        family: "write_gate", status: "rejected", scope: "agent",
        project: "tiermem-core", agent: "ops-agent",
        text: "临时调试：今天先关闭限流。",
        proposal: { text: "临时调试：今天先关闭限流。" },
        evidence_refs: [], target_ref: "", reason: "transient instruction",
        decision_reason: "not durable", created_by: "write-gate",
        created_at: nowSec() - 86400 * 4, decided_by: "ops-user", decided_at: nowSec() - 86400 * 3
      }
    ];
    var scopes = [
      { scope_id: "tiermem-core", title: "TierMem Core", summary: "记忆中枢主项目", parent_scope_id: "", context_refs: ["repo://tiermem", "doc://architecture"], version: 2, created_at: nowSec() - 86400 * 40, updated_at: nowSec() - 3600 },
      { scope_id: "ops", title: "Ops", summary: "运维与部署", parent_scope_id: "tiermem-core", context_refs: ["runbook://deploy"], version: 1, created_at: nowSec() - 86400 * 30, updated_at: nowSec() - 86400 },
      { scope_id: "wechat-bridge", title: "WeChat Bridge", summary: "微信机器人桥接", parent_scope_id: "ops", context_refs: [], version: 3, created_at: nowSec() - 86400 * 20, updated_at: nowSec() - 7200 }
    ];
    var bindings = [
      { id: 1, integration: "github", kind: "repo", external_id: "acme/tiermem", scope_id: "tiermem-core", created_at: nowSec() - 86400 * 20 },
      { id: 2, integration: "wechat", kind: "entity", external_id: "wx_ops_group", scope_id: "ops", created_at: nowSec() - 86400 * 12 }
    ];
    var loadouts = [
      { agent_id: "ops-agent", known: true, role: "writer", scopes: ["global", "project", "agent"], max_layer: "L2", max_items: 24, max_chars: 8000, read_only: false, can_propose: true, include_tags: [], exclude_tags: ["secret"], version: 4, updated_at: nowSec() - 3600 },
      { agent_id: "review-bot", known: true, role: "reviewer", scopes: ["project"], max_layer: "L2", max_items: 12, max_chars: 4000, read_only: false, can_propose: true, include_tags: [], exclude_tags: [], version: 2, updated_at: nowSec() - 86400 },
      { agent_id: "guest-reader", known: false, role: "reader", scopes: [], max_layer: "L1", max_items: 10, max_chars: 4000, read_only: true, can_propose: false, include_tags: [], exclude_tags: [], version: 0, updated_at: null }
    ];
    var audit = [
      { id: 1042, ts: nowSec() - 600, tenant_id: "acme-lab", actor: "ops-agent", action: "guardrail_check", target: "api-gateway", detail: { matched: 1, project: "tiermem-core" } },
      { id: 1041, ts: nowSec() - 1500, tenant_id: "acme-lab", actor: "ops-user", action: "candidate_review", target: "cand_9c8d7e6f", detail: { decision: "approve", reason: "verified against runbook" } },
      { id: 1040, ts: nowSec() - 3600, tenant_id: "acme-lab", actor: "ops-agent", action: "memory_write", target: "mem_7f3a91c2e4b8", detail: { scope: "project", action: "updated" } },
      { id: 1039, ts: nowSec() - 5400, tenant_id: "acme-lab", actor: "review-bot", action: "context_pack", target: "tiermem-core", detail: { edges: 3, memories: 3, guardrails: 2 } },
      { id: 1038, ts: nowSec() - 86400, tenant_id: "acme-lab", actor: "ops-user", action: "loadout_upsert", target: "ops-agent", detail: { version: 4, role: "writer" } }
    ];
    var mutations = [
      { id: 2041, ts: nowSec() - 3600, action: "remember", record_id: "mem_7f3a91c2e4b8", old_id: null, actor: "ops-agent", entity: "tiermem", attr: "listen", old_val: "0.0.0.0:8765", new_val: "localhost:8765", reason: "security hardening", source_ref: "runbook/deploy.md", tenant_id: "acme-lab" },
      { id: 2040, ts: nowSec() - 7200, action: "supersede", record_id: "mem_0e8b3f6a2c19", old_id: "mem_0e8b3f6a2c19", actor: "ops-agent", entity: "tiermem", attr: "listen", old_val: "0.0.0.0:8765", new_val: "localhost:8765", reason: "deprecated", source_ref: "", tenant_id: "acme-lab" },
      { id: 2039, ts: nowSec() - 86400, action: "remember", record_id: "mem_6d2c9e4b1a87", old_id: null, actor: "ops-agent", entity: "", attr: "", old_val: null, new_val: "部署窗口固定在每周四 02:00–04:00", reason: "", source_ref: "ops/change-policy", tenant_id: "acme-lab" },
      { id: 2038, ts: nowSec() - 86400 * 2, action: "forget", record_id: "mem_expired_01", old_id: null, actor: "system", entity: "", attr: "", old_val: null, new_val: null, reason: "ttl expired", source_ref: "", tenant_id: "acme-lab" }
    ];
    var bufferStatus = {
      ok: true, buffer_count: 3, oldest_id: "buf_01", latest_at: nowSec() - 600,
      consolidator: { enabled: true, running: false, last_run: nowSec() - 3600, last_error: "", every_n_turns: 6, buffer_count: 3 }
    };
    var me = { ok: true, authenticated: true, username: "ops-user", auth_mode: "web-session", web_auth_enabled: true };
    var lint = {
      ok: true, generated_at: isoAgo(60),
      orphan_entities: [{ canonical_key: "memory-schema", name: "memory-schema", kind: "concept" }],
      orphan_entity_count: 1,
      long_prose_memories: { count: 5, sample_ids: ["mem_4a6f0b3c8d51"] },
      long_prose_memory_count: 5,
      missing_source_ref: { count: 18, sample_ids: ["mem_9c1e5a7d2f60", "mem_5f9a2c7e4d16"] },
      missing_source_ref_count: 18,
      stale_guardrails: [], zero_hit_guardrails_older_than_90d: [],
      stale_guardrail_count: 0,
      duplicate_entity_candidates: [{ normalized: "tiermem", keys: ["tiermem", "tiermem-core"] }],
      duplicate_entity_candidate_count: 1
    };
    var packText = [
      "# context · tiermem-core / api-gateway",
      "entity: api-gateway (service) · active",
      "guardrail[hard] 生产数据库严禁执行 DROP TABLE。",
      "guardrail[soft] 对外回复价格前必须核对最新报价单。",
      "edge: api-gateway routes_to tiermem-core",
      "edge: api-gateway reads sqlite-db",
      "edge: ops-agent operates api-gateway",
      "memory: 生产环境 Tiermem 监听 localhost:8765 …",
      "memory: 数据库为单文件 SQLite …"
    ].join("\n");
    var skillDraft = [
      "# Operational Experience",
      "",
      "## Scope",
      "Compiled from 4 memories · tags: ops, production",
      "",
      "## Durable facts",
      "- Production Tiermem listens on localhost:8765 under systemd.",
      "- API tokens rotate every 30 days with a 7-day overlap.",
      "",
      "## Guardrails",
      "- Never run DROP TABLE against production.",
      "",
      "## Checklist",
      "1. Verify the listening address in the runbook.",
      "2. Announce changes one day before the deployment window.",
      ""
    ].join("\n");
    var viewMarkdown = [
      "# TierMem Glass-Box View (7 days)",
      "",
      "## Memory",
      "- active: 1176 · historical: 108 · total: 1284",
      "- by scope: global 214 · project 703 · agent 367",
      "",
      "## Mutations",
      "- remember: 42 · supersede: 9 · forget: 3",
      "",
      "## Guardrails",
      "- active: 3 · hits: 15",
      "",
      "## Candidates",
      "- pending: 2 · approved: 1 · rejected: 1",
      ""
    ].join("\n");
    demoCache = {
      memories: memories, guardrails: guardrails, graph: graph, edges: edges,
      nodes: nodes, candidates: candidates, scopes: scopes, bindings: bindings,
      loadouts: loadouts, audit: audit, mutations: mutations,
      bufferStatus: bufferStatus, me: me, lint: lint,
      packText: packText, skillDraft: skillDraft, viewMarkdown: viewMarkdown,
      status: status, config: config,
      configResponse: {
        ok: true, config: config,
        embedding: status.embedding,
        env_hint: { TIERMEM_TOKENS: "token:tenant:project:agent" }
      }
    };
    return demoCache;
  }

  function demoBlocked() {
    var err = new Error(bi("演示模式为只读：未连接 TierMem 服务，写操作已禁用。",
      "Demo mode is read-only: TierMem is not connected, so writes are disabled."));
    err.status = 0;
    throw err;
  }

  function demoJsonBody(opts) {
    if (opts && typeof opts.body === "string" && opts.body) {
      try { return JSON.parse(opts.body); } catch (_e) { return {}; }
    }
    return {};
  }

  function demoRequest(path, method, opts) {
    var url = new URL(path, "http://demo.local");
    var p = url.pathname;
    var body = demoJsonBody(opts);
    var d = demoData();
    var write = method !== "GET" && method !== "HEAD";

    if (write) {
      if (p === "/api/recall") return demoRecall(d, body);
      if (p === "/api/write-gate") {
        return {
          ok: true, dry_run: true, tenant_id: "acme-lab", write_gate_llm_configured: true,
          decision: "candidate", reason: "missing_source_ref", confidence: 0.71,
          mode: "deterministic", llm_used: false, routed_to: "candidate"
        };
      }
      if (p === "/api/context/compile") return demoCompile(d, body);
      if (p === "/api/guardrails/check") {
        return { ok: true, matched: 1, count: 1, guardrails: [d.guardrails[0]], hits: [d.guardrails[0]] };
      }
      if (p === "/v1/consolidate/preview") return demoConsolidate(d);
      if (p === "/api/gc") {
        return {
          ok: true, tenant_id: "acme-lab", dry_run: true, expired: 3, archived: 7,
          expired_ids: ["mem_expired_01", "mem_expired_02", "mem_expired_03"],
          archived_ids: ["mem_old_01", "mem_old_02", "mem_old_03", "mem_old_04", "mem_old_05", "mem_old_06", "mem_old_07"]
        };
      }
      if (p === "/api/config/test-embedding") {
        return { ok: true, latency_ms: 182, dim: 1024, model: d.config.embedding.model };
      }
      if (p === "/api/config/test-llm") {
        return { ok: true, latency_ms: 640, model: d.config.consolidator.llm_model, reply_preview: '{"ok":true}' };
      }
      demoBlocked();
    }

    if (p === "/api/status") return d.status;
    if (p === "/api/config") return d.configResponse;
    if (p === "/api/graph") return d.graph;
    if (p === "/api/lint") return d.lint;
    if (p === "/api/buffer/status") return d.bufferStatus;
    if (p === "/api/web-auth/me") return d.me;
    if (p === "/api/memories") return demoMemories(d, url);
    if (p.indexOf("/api/kg/impact/") === 0) return demoImpact(d, decodeURIComponent(p.slice("/api/kg/impact/".length)));
    if (p === "/api/guardrails") return demoGuardrails(d, url);
    if (p === "/api/candidates") return demoCandidates(d, url);
    if (p === "/api/scopes") return { ok: true, count: d.scopes.length, scopes: d.scopes };
    if (p === "/api/bindings") return { ok: true, count: d.bindings.length, bindings: d.bindings };
    if (p === "/api/loadouts") return { ok: true, count: d.loadouts.length, loadouts: d.loadouts };
    if (p === "/v1/audit") return { ok: true, count: d.audit.length, entries: d.audit };
    if (p === "/v1/mutations") return { ok: true, count: d.mutations.length, mutations: d.mutations };
    if (p === "/v1/consolidate/preview") return demoConsolidate(d, url);
    if (p === "/api/context-pack") return demoPack(d, url);
    if (p === "/healthz") return { ok: true };
    throw new ApiError(t("error.notFound"), 404, null);
  }

  function demoTextRequest(path, method, opts) {
    var url = new URL(path, "http://demo.local");
    var d = demoData();
    if (url.pathname === "/v1/skills/draft") {
      return { text: d.skillDraft, contentType: "text/markdown; charset=utf-8", filename: "skill-draft.md" };
    }
    if (url.pathname === "/v1/view") {
      return { text: d.viewMarkdown, contentType: "text/markdown; charset=utf-8", filename: "" };
    }
    throw new ApiError(t("error.notFound"), 404, null);
  }

  function demoMemories(d, url) {
    var q = String(url.searchParams.get("query") || "").toLowerCase();
    var scope = url.searchParams.get("scope") || "agent";
    var project = url.searchParams.get("project") || "";
    var agent = url.searchParams.get("agent") || "";
    var historical = ["1", "true", "yes"].indexOf(String(url.searchParams.get("include_historical") || "").toLowerCase()) >= 0;
    var limit = Number(url.searchParams.get("limit") || 50);
    var offset = Number(url.searchParams.get("offset") || 0);
    var items = d.memories.filter(function (memory) {
      if (q && (memory.text + " " + (memory.tags || []).join(" ")).toLowerCase().indexOf(q) < 0) return false;
      if (!historical && (memory.valid_until || memory.archived)) return false;
      if (scope !== "all" && memory.scope !== scope) return false;
      if (project && memory.project !== project) return false;
      if (agent && memory.agent !== agent) return false;
      return true;
    });
    return {
      ok: true, count: items.slice(offset, offset + limit).length, total: items.length,
      items: items.slice(offset, offset + limit), scope: scope,
      project: project || d.status.identity.project_id,
      agent: agent || d.status.identity.agent_id
    };
  }

  function demoGuardrails(d, url) {
    var entity = String(url.searchParams.get("entity") || "").toLowerCase();
    var inactive = ["1", "true", "yes"].indexOf(String(url.searchParams.get("include_inactive") || "").toLowerCase()) >= 0;
    var items = d.guardrails.filter(function (guardrail) {
      if (!inactive && !isGuardrailActive(guardrail)) return false;
      if (entity && String(guardrail.entity || "").toLowerCase() !== entity) return false;
      return true;
    });
    return {
      ok: true, count: items.length, guardrails: items, items: items,
      active_count: items.filter(isGuardrailActive).length
    };
  }

  function demoCandidates(d, url) {
    var status = url.searchParams.get("status") || "pending";
    var items = d.candidates.filter(function (candidate) {
      return status === "all" || candidate.status === status;
    });
    return { ok: true, count: items.length, total: items.length, candidates: items };
  }

  function demoImpact(d, entity) {
    var key = String(entity || "").toLowerCase();
    var selected = d.nodes.filter(function (node) { return node.canonical_key === key; })[0];
    if (!selected) {
      selected = { canonical_key: key, kind: "unknown", name: key, summary: "", status: "unknown", source_ref: "", created_at: null, updated_at: null, last_accessed_at: null, access_count: 0 };
    }
    var neighborKeys = {};
    d.edges.forEach(function (edge) {
      if (edge.src_entity === key) neighborKeys[edge.dst_entity] = true;
      if (edge.dst_entity === key) neighborKeys[edge.src_entity] = true;
    });
    var nodes = [Object.assign({}, selected, { depth: 0 })].concat(Object.keys(neighborKeys).map(function (neighbor) {
      var found = d.nodes.filter(function (n) { return n.canonical_key === neighbor; })[0] || { canonical_key: neighbor, kind: "unknown", name: neighbor };
      return Object.assign({}, found, { depth: 1 });
    }));
    var edges = d.edges.filter(function (edge) { return edge.src_entity === key || edge.dst_entity === key; });
    return {
      ok: true, entity: key, depth: 1, nodes: nodes, edges: edges,
      inbound_count: edges.filter(function (e) { return e.dst_entity === key; }).length,
      outbound_count: edges.filter(function (e) { return e.src_entity === key; }).length,
      source_refs: [selected.source_ref].filter(Boolean), tenant_id: "acme-lab"
    };
  }

  function demoPack(d, url) {
    var entity = String(url.searchParams.get("entity") || "api-gateway");
    var project = url.searchParams.get("project") || "tiermem-core";
    var impact = demoImpact(d, entity);
    var guardrails = d.guardrails.slice(0, 2);
    var memories = d.memories.slice(0, 3);
    return {
      ok: true, tenant_id: "acme-lab", project: project, entity: entity,
      cwd: url.searchParams.get("cwd") || "",
      resolved: { matched: true, basis: "external_id", binding_id: 1, integration: "github", kind: "repo", external_id: "acme/tiermem", scope_id: project },
      resolved_from: { matched: true, basis: "external_id" },
      entity_detail: impact.nodes[0], edges: impact.edges.slice(0, 3),
      guardrails: guardrails, memories: memories,
      source_refs: ["repo://tiermem-core/infra", "runbook/deploy.md", "incident/2026-04-postmortem"],
      pack_text: d.packText,
      counts: {
        edges: Math.min(3, impact.edges.length), guardrails: guardrails.length,
        memories: memories.length, source_refs: 3,
        pack_lines: d.packText.split("\n").length, pack_chars: d.packText.length
      }
    };
  }

  function demoCompile(d, body) {
    var pack = demoPack(d, new URL("http://demo.local/api/context-pack?entity=" + encodeURIComponent(body.entity || "api-gateway")));
    var stages = [
      { stage: "resolve", latency_ms: 2 }, { stage: "guardrails", latency_ms: 5 },
      { stage: "memories", latency_ms: 31 }, { stage: "edges", latency_ms: 3 },
      { stage: "rerank", latency_ms: 88 }, { stage: "pack", latency_ms: 4 }
    ];
    var items = pack.guardrails.map(function (g) { return { type: "guardrail", text: "guardrail[" + g.severity + "] " + g.rule, raw: g }; })
      .concat(pack.memories.map(function (m) { return { type: "memory", text: m.text, raw: m }; }))
      .concat(pack.edges.map(function (e) { return { type: "edge", text: e.src_entity + " " + e.relation + " " + e.dst_entity, raw: e }; }));
    return {
      ok: true, tenant_id: "acme-lab", project: pack.project, entity: pack.entity,
      cwd: body.cwd || "", resolved: pack.resolved,
      mode: "compiled", mode_compile: "compiled",
      guardrails: pack.guardrails, memories: pack.memories, edges: pack.edges,
      items: items, pack_text: pack.pack_text,
      counts: { guardrails: pack.guardrails.length, memories: pack.memories.length, edges: pack.edges.length, pack_lines: pack.counts.pack_lines, pack_chars: pack.counts.pack_chars },
      rerank_used: true, rerank_status: "ok", fallback_reason: "",
      latency_ms: 133, stage_latency_ms: { resolve: 2, guardrails: 5, memories: 31, edges: 3, rerank: 88, pack: 4 },
      latency_ms_by_stage: { resolve: 2, guardrails: 5, memories: 31, edges: 3, rerank: 88, pack: 4 },
      stages: stages, dry_run: body.dry_run !== false
    };
  }

  function demoRecall(d, body) {
    var limit = clamp(Number(body.limit) || 6, 1, 100);
    var hits = d.memories.slice(0, Math.min(limit, 4)).map(function (memory, index) {
      var score = Math.max(0.08, 0.81 - index * 0.13);
      return Object.assign({}, memory, {
        score: score,
        score_breakdown: {
          lex: Math.max(0, 2.4 - index * 0.5), cos: Math.max(0, 0.72 - index * 0.12),
          decay: Math.max(0, 0.86 - index * 0.05), importance: memory.importance,
          access_boost: Math.min(0.2, memory.access_count / 200), kg_boost: index === 0 ? 0.12 : 0
        }
      });
    });
    return {
      ok: true, count: hits.length, tenant_id: "acme-lab", embedding: true, hits: hits,
      filtered_out: { superseded_or_expired: 3, archived: 1, shadow_acl: 2 },
      budget: {
        requested_items: limit, requested_max_items: body.max_items != null ? body.max_items : null,
        requested_max_chars: body.max_chars != null ? body.max_chars : null,
        max_items: Math.min(limit, body.max_items != null ? Number(body.max_items) : limit),
        max_chars: body.max_chars != null ? Number(body.max_chars) : null,
        used_items: hits.length, used_chars: hits.reduce(function (sum, hit) { return sum + hit.text.length; }, 0),
        truncated_items: 0, truncated_chars: 0, item_source: "request", char_source: body.max_chars != null ? "request" : "none"
      },
      acl: {
        mode: "shadow", agent_id: "ops-agent", known_agent: true, read_only: false,
        can_propose: true, max_layer: "L2", scopes: ["global", "project", "agent"],
        filtered: 0, would_filter: 2
      },
      vector_fallback: false
    };
  }

  function demoConsolidate(d, url) {
    var generate = false;
    if (url && url.searchParams) {
      generate = ["1", "true", "yes"].indexOf(
        String(url.searchParams.get("generate_candidates") || "").toLowerCase()
      ) >= 0;
    }
    var findings = [
      {
        kind: "near_duplicate", scope: "project", project: "tiermem-core", agent: "ops-agent",
        memory_ids: ["mem_7f3a91c2e4b8", "mem_0e8b3f6a2c19"], canonical_id: "mem_7f3a91c2e4b8",
        similarity: 0.91, reason: "text similarity above threshold", values: null
      },
      {
        kind: "conflict", scope: "project", project: "tiermem-core", agent: "ops-agent",
        memory_ids: ["mem_7f3a91c2e4b8", "mem_4a6f0b3c8d51"], canonical_id: "mem_7f3a91c2e4b8",
        similarity: null, reason: "slot listen has two active values",
        values: { attr: "listen", old: "0.0.0.0:8765", new: "localhost:8765" }
      },
      {
        kind: "stale", scope: "agent", project: "tiermem-core", agent: "ops-agent",
        memory_ids: ["mem_5f9a2c7e4d16"], canonical_id: "mem_5f9a2c7e4d16",
        similarity: null, reason: "untouched for 120 days", values: null
      }
    ];
    return {
      ok: true, tenant_id: "acme-lab", rule_engine: "zero-llm-v1", generated_at: nowSec(),
      memory_rows_examined: d.memories.length + 121, finding_count: findings.length,
      counts: { near_duplicate: 1, conflict: 1, stale: 1 }, findings: findings,
      candidate_generation: generate
        ? { requested: true, created: 2, skipped_existing: 1, candidate_ids: ["cand_demo_01", "cand_demo_02"] }
        : { requested: false, created: 0, skipped_existing: 0, candidate_ids: [] },
      live_memory_modified: false
    };
  }


  /* ---------- boot ---------- */
  async function probeServer() {
    try {
      var status = await api("/api/status");
      if (!status || !status.stats) throw new ApiError(t("error.generic"), 404, null);
      state.status = status;
      state.health = "online";
    } catch (err) {
      if (err && (err.status === 401 || err.status === 403)) {
        state.health = "auth";
        state.authRequired = true;
        var banner = $("#authBanner");
        if (banner) banner.hidden = false;
      } else if (!err || !err.status || err.status === 404) {
        state.demo = true;
        state.health = "demo";
      } else {
        state.health = "offline";
      }
    }
    renderRailFoot();
  }

  function bindChrome() {
    var langSwitch = $("#langSwitch");
    if (langSwitch) {
      langSwitch.addEventListener("click", function (event) {
        var btn = event.target.closest("[data-lang]");
        if (btn) setLanguage(btn.getAttribute("data-lang"));
      });
    }
    var themeBtn = $("#btnTheme");
    if (themeBtn) themeBtn.addEventListener("click", toggleTheme);
    var refreshBtn = $("#btnRefresh");
    if (refreshBtn) refreshBtn.addEventListener("click", function () { renderView(); });
    var railBtn = $("#btnRail");
    if (railBtn) railBtn.addEventListener("click", toggleRail);
    var railScrim = $("#railScrim");
    if (railScrim) railScrim.addEventListener("click", closeRail);
    window.addEventListener("hashchange", onRouteChange);

    document.addEventListener("keydown", function (event) {
      if (event.key !== "Escape") return;
      var modal = $("#modalLayer");
      var drawer = $("#drawerLayer");
      if (modal && !modal.hidden) closeModal();
      else if (drawer && !drawer.hidden) closeDrawer();
      else closeRail();
    });

    document.addEventListener("click", function (event) {
      var closer = event.target.closest("[data-layer-close]");
      if (closer) {
        if (closer.closest("#modalLayer")) closeModal();
        else closeDrawer();
        return;
      }
      var retry = event.target.closest("[data-retry]");
      if (retry) {
        renderView();
        return;
      }
      var copyBtn = event.target.closest("[data-copy-target]");
      if (copyBtn) {
        var target = document.getElementById(copyBtn.getAttribute("data-copy-target"));
        if (target) copyText(target.textContent);
      }
    });
  }

  async function boot() {
    initTheme();
    document.documentElement.lang = (CATALOG.LANG_HTML && CATALOG.LANG_HTML[lang]) || lang;
    document.title = t("app.title");
    applyStaticI18n(document);
    syncLangSwitch();
    bindChrome();
    if (!location.hash) history.replaceState(null, "", "#/overview");
    renderRail();
    renderRailFoot();
    await probeServer();
    onRouteChange();
  }

  boot();
})();

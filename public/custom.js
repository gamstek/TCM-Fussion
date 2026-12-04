/* 左侧历史会话栏 + 会话查看页自动跟随。
 *
 * 会话选择使用 cookie（tcm_session）：点击侧栏后整页打开对应会话，
 * 后端在 on_chat_start 读取 cookie 并直接渲染该会话。
 */
(() => {
  const SIDEBAR_ID = "tcm-sessions-sidebar";
  const COOKIE = "tcm_session";
  const FOLLOW_MS = 30 * 60 * 1000;
  const SCROLLER_SELECTOR = "div.flex.flex-col.flex-grow.overflow-y-auto";

  const readCookie = () => {
    const prefix = `${COOKIE}=`;
    for (const part of (document.cookie || "").split(";")) {
      const item = part.trim();
      if (item.startsWith(prefix)) {
        return decodeURIComponent(item.slice(prefix.length));
      }
    }
    return "";
  };
  const writeCookie = (value) => {
    document.cookie = `${COOKIE}=${encodeURIComponent(value)}; path=/; max-age=2592000; SameSite=Lax`;
  };
  const clearCookie = () => {
    document.cookie = `${COOKIE}=; path=/; max-age=0; SameSite=Lax`;
  };

  /* 自动跟随：会话查看页会持续追加步骤，滚动容器保持底部。 */
  let followUntil = readCookie() ? Date.now() + FOLLOW_MS : 0;
  const pageLoadedAt = Date.now();
  let lastActivityAt = Date.now();
  const findScroller = () => {
    const nodes = Array.from(document.querySelectorAll(SCROLLER_SELECTOR));
    return nodes.find((el) => el.scrollHeight > el.clientHeight + 8) || nodes[0] || null;
  };
  const scrollToBottom = () => {
    const el = findScroller();
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  };
  // 用户停留在底部附近时（例如刚点击过控件）仍继续跟随；主动滚动离开底部才停止。
  const isNearBottom = (el) => el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  const stopFollowing = () => {
    followUntil = 0;
  };
  ["wheel", "touchstart"].forEach((name) => {
    window.addEventListener(name, stopFollowing, { passive: true });
  });
  window.addEventListener("keydown", (event) => {
    if (["PageUp", "PageDown", "ArrowUp", "ArrowDown", "Home", "End"].includes(event.key)) {
      stopFollowing();
    }
  });

  /* “回到底部”按钮：滚动离开底部后显示，点击后恢复跟随并跳到最新内容。 */
  const SCROLL_LATEST_ID = "tcm-scroll-latest";
  const updateScrollLatest = () => {
    const button = document.getElementById(SCROLL_LATEST_ID);
    const el = findScroller();
    if (!button || !el) {
      return;
    }
    button.classList.toggle("visible", !!readCookie() && !isNearBottom(el));
  };
  const ensureScrollLatest = () => {
    if (document.getElementById(SCROLL_LATEST_ID)) {
      return;
    }
    const button = document.createElement("button");
    button.id = SCROLL_LATEST_ID;
    button.type = "button";
    button.textContent = "回到底部";
    button.addEventListener("click", () => {
      followUntil = Date.now() + FOLLOW_MS;
      scrollToBottom();
      updateScrollLatest();
    });
    document.body.appendChild(button);
  };

  /* 图片懒加载：缩略图进入视口并停留片刻才请求，避免自动跟随过程中逐张加载。 */
  const LAZY_MARGIN = 200;
  const LAZY_DELAY = 180;
  let lazyObserver = null;
  const lazyTimers = new WeakMap();
  const loadLazyImage = (img) => {
    const src = img.dataset.tcmSrc;
    if (src) {
      delete img.dataset.tcmSrc;
      img.src = src;
    }
    img.classList.remove("tcm-lazy-pending");
  };
  const ensureLazyObserver = () => {
    if (lazyObserver) {
      return lazyObserver;
    }
    lazyObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        const img = entry.target;
        if (entry.isIntersecting) {
          if (!lazyTimers.has(img)) {
            lazyTimers.set(img, setTimeout(() => {
              lazyTimers.delete(img);
              lazyObserver.unobserve(img);
              loadLazyImage(img);
            }, LAZY_DELAY));
          }
        } else {
          const timer = lazyTimers.get(img);
          if (timer) {
            clearTimeout(timer);
            lazyTimers.delete(img);
          }
        }
      });
    }, { rootMargin: `${LAZY_MARGIN}px 0px` });
    return lazyObserver;
  };
  const prepareLazyImage = (img) => {
    if (img.dataset.tcmLazy) {
      return;
    }
    const src = img.getAttribute("src") || "";
    if (!src.includes("/thumb?")) {
      return;
    }
    img.dataset.tcmLazy = "1";
    img.loading = "lazy";
    img.decoding = "async";
    if (img.complete && img.naturalWidth > 0) {
      return;
    }
    img.dataset.tcmSrc = src;
    img.removeAttribute("src");
    img.classList.add("tcm-lazy-pending");
    ensureLazyObserver().observe(img);
  };
  const scanLazyImages = (root) => {
    if (!root || !root.querySelectorAll) {
      return;
    }
    root.querySelectorAll('img[src*="/thumb?"]').forEach(prepareLazyImage);
  };
  scanLazyImages(document);
  new MutationObserver((mutations) => {
    mutations.forEach((mutation) => {
      mutation.addedNodes.forEach((node) => {
        if (!(node instanceof Element)) {
          return;
        }
        if (node.tagName === "IMG") {
          prepareLazyImage(node);
        } else {
          scanLazyImages(node);
        }
      });
    });
  }).observe(document.body, { childList: true, subtree: true });

  /* 右侧运行导航：会话里的每个“运行 N”标题对应一个点，悬浮显示标题。 */
  const RUN_RAIL_ID = "tcm-run-rail";
  const RUN_HEADING_PATTERN = /^运行\s*\d+\s*·/;
  let railTimer = 0;

  const ensureRunRail = () => {
    let rail = document.getElementById(RUN_RAIL_ID);
    if (rail) {
      return rail;
    }
    rail = document.createElement("nav");
    rail.id = RUN_RAIL_ID;
    rail.setAttribute("aria-label", "运行导航");
    document.body.appendChild(rail);
    return rail;
  };

  const findRunHeadings = () => {
    const scroller = findScroller();
    if (!scroller) {
      return { scroller: null, headings: [] };
    }
    const headings = Array.from(scroller.querySelectorAll("h1, h2, h3, h4"))
      .filter((el) => RUN_HEADING_PATTERN.test((el.textContent || "").trim()));
    return { scroller, headings };
  };

  const scrollToRun = (index) => {
    const { scroller, headings } = findRunHeadings();
    const heading = headings[index];
    if (!scroller || !heading) {
      return;
    }
    stopFollowing();
    const top = scroller.scrollTop
      + heading.getBoundingClientRect().top
      - scroller.getBoundingClientRect().top
      - 16;
    scroller.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
  };

  const updateActiveRun = () => {
    const rail = document.getElementById(RUN_RAIL_ID);
    if (!rail) {
      return;
    }
    const { scroller, headings } = findRunHeadings();
    if (!scroller || !headings.length) {
      return;
    }
    const viewTop = scroller.getBoundingClientRect().top;
    let active = 0;
    headings.forEach((heading, index) => {
      if (heading.getBoundingClientRect().top - viewTop <= 24) {
        active = index;
      }
    });
    Array.from(rail.children).forEach((dot, index) => {
      dot.classList.toggle("active", index === active);
    });
  };

  const refreshRunRail = () => {
    const rail = ensureRunRail();
    const { scroller, headings } = findRunHeadings();
    const titles = headings.map((el) => (el.textContent || "").trim());
    const signature = titles.join("\u0001");
    if (rail.dataset.signature !== signature) {
      rail.dataset.signature = signature;
      rail.innerHTML = "";
      titles.forEach((title, index) => {
        const dot = document.createElement("button");
        dot.type = "button";
        dot.className = "tcm-run-dot";
        dot.dataset.title = title;
        dot.setAttribute("aria-label", title);
        dot.addEventListener("click", () => scrollToRun(index));
        rail.appendChild(dot);
      });
    }
    rail.classList.toggle("visible", headings.length > 0);
    if (scroller && !scroller.dataset.tcmRunSpy) {
      scroller.dataset.tcmRunSpy = "1";
      scroller.addEventListener("scroll", () => {
        requestAnimationFrame(updateActiveRun);
        requestAnimationFrame(updateScrollLatest);
      }, { passive: true });
    }
    updateActiveRun();
    updateScrollLatest();
  };

  const scheduleRunRail = () => {
    if (railTimer) {
      return;
    }
    railTimer = setTimeout(() => {
      railTimer = 0;
      refreshRunRail();
    }, 150);
  };

  const observer = new MutationObserver((mutations) => {
    scheduleRunRail();
    const el = findScroller();
    if (!el) {
      return;
    }
    if (mutations.some((mutation) => el.contains(mutation.target))) {
      lastActivityAt = Date.now();
    }
    updateScrollLatest();
    if (Date.now() > followUntil && !isNearBottom(el)) {
      return;
    }
    requestAnimationFrame(() => {
      scrollToBottom();
      updateScrollLatest();
    });
  });

  /* 侧栏 */
  const ensureSidebar = () => {
    if (document.getElementById(SIDEBAR_ID)) {
      return;
    }
    const aside = document.createElement("aside");
    aside.id = SIDEBAR_ID;
    aside.innerHTML = `
      <div class="tcm-sidebar-head">
        <div class="tcm-sidebar-brand">中药材显微鉴别</div>
        <div class="tcm-sidebar-sub">历史会话</div>
        <button type="button" class="tcm-new-chat" data-tcm-new-chat>新建对话</button>
      </div>
      <div class="tcm-session-list" id="tcm-session-list">
        <div class="tcm-session-empty">正在加载会话…</div>
      </div>
    `;
    document.body.appendChild(aside);
    document.body.classList.add("tcm-sidebar-open");
    aside.querySelector("[data-tcm-new-chat]").addEventListener("click", () => {
      clearCookie();
      window.location.href = "/";
    });

    const dialog = document.createElement("dialog");
    dialog.id = "tcm-session-dialog";
    dialog.className = "tcm-dialog";
    dialog.innerHTML = `
      <div class="tcm-dialog-body">
        <h3 class="tcm-dialog-title"></h3>
        <p class="tcm-dialog-text"></p>
        <label class="tcm-dialog-field">
          <span>会话名称</span>
          <input type="text" maxlength="40" autocomplete="off" />
        </label>
        <div class="tcm-dialog-error" hidden></div>
        <div class="tcm-dialog-actions">
          <button type="button" class="tcm-dialog-cancel">取消</button>
          <button type="button" class="tcm-dialog-confirm">确定</button>
        </div>
      </div>`;
    document.body.appendChild(dialog);
    bindSessionDialog(dialog);
  };

  const closeSessionMenus = (except = null) => {
    document.querySelectorAll(".tcm-session-menu").forEach((menu) => {
      if (menu === except) {
        return;
      }
      menu.hidden = true;
      const item = menu.closest(".tcm-session-item");
      if (item) {
        item.classList.remove("menu-open");
      }
    });
  };

  const openSessionDialog = (mode, session) => {
    const dialog = document.getElementById("tcm-session-dialog");
    if (!dialog) {
      return;
    }
    const input = dialog.querySelector(".tcm-dialog-field input");
    const field = dialog.querySelector(".tcm-dialog-field");
    const error = dialog.querySelector(".tcm-dialog-error");
    dialog.dataset.mode = mode;
    dialog.dataset.sessionId = session.id;
    error.hidden = true;
    dialog.querySelector(".tcm-dialog-title").textContent =
      mode === "rename" ? "重命名会话" : "删除会话";
    dialog.querySelector(".tcm-dialog-text").textContent =
      mode === "rename"
        ? "只修改左侧显示名称，不影响运行结果。"
        : `确定删除“${session.title || "未命名会话"}”？只删除会话记录，运行结果目录保留。`;
    field.hidden = mode !== "rename";
    if (mode === "rename") {
      input.value = session.title || "";
    }
    dialog.showModal();
    if (mode === "rename") {
      input.focus();
      input.select();
    }
  };

  const bindSessionDialog = (dialog) => {
    const input = dialog.querySelector(".tcm-dialog-field input");
    const error = dialog.querySelector(".tcm-dialog-error");
    const confirm = dialog.querySelector(".tcm-dialog-confirm");
    dialog.querySelector(".tcm-dialog-cancel").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) {
        dialog.close();
      }
    });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        confirm.click();
      }
    });
    confirm.addEventListener("click", async () => {
      const mode = dialog.dataset.mode;
      const id = dialog.dataset.sessionId;
      if (!id) {
        return;
      }
      error.hidden = true;
      confirm.disabled = true;
      try {
        if (mode === "rename") {
          const title = input.value.trim();
          if (!title) {
            error.textContent = "请输入会话名称";
            error.hidden = false;
            input.focus();
            return;
          }
          const response = await fetch(`/sessions/${encodeURIComponent(id)}/rename`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title }),
          });
          if (!response.ok) {
            const payload = await response.json().catch(() => ({}));
            throw new Error(payload.detail || "重命名失败");
          }
          dialog.close();
          if (readCookie() === id) {
            window.location.reload();
            return;
          }
          await loadSessions();
        } else {
          const response = await fetch(`/sessions/${encodeURIComponent(id)}`, {
            method: "DELETE",
          });
          if (!response.ok) {
            const payload = await response.json().catch(() => ({}));
            throw new Error(payload.detail || "删除失败");
          }
          dialog.close();
          if (readCookie() === id) {
            clearCookie();
            window.location.href = "/";
            return;
          }
          await loadSessions();
        }
      } catch (err) {
        error.textContent = err && err.message ? err.message : "操作失败";
        error.hidden = false;
      } finally {
        confirm.disabled = false;
      }
    });
  };

  const statusClass = (status) => {
    if (status === "running") return "running";
    if (status === "completed") return "completed";
    if (status === "failed") return "failed";
    if (status === "cancelled" || status === "interrupted") return "cancelled";
    return "waiting";
  };

  const render = (sessions) => {
    const list = document.getElementById("tcm-session-list");
    if (!list) return;
    const active = readCookie();
    list.innerHTML = "";
    if (!sessions.length) {
      const empty = document.createElement("div");
      empty.className = "tcm-session-empty";
      empty.textContent = "暂无历史会话";
      list.appendChild(empty);
      return;
    }
    for (const session of sessions) {
      const item = document.createElement("div");
      item.className = "tcm-session-item" + (session.id === active ? " active" : "");
      item.dataset.sessionId = session.id;

      const open = document.createElement("button");
      open.type = "button";
      open.className = "tcm-session-open";

      const dot = document.createElement("span");
      dot.className = `tcm-session-dot ${statusClass(session.status)}`;

      const main = document.createElement("span");
      main.className = "tcm-session-main";
      const title = document.createElement("span");
      title.className = "tcm-session-title";
      title.textContent = session.title || "未命名会话";
      const meta = document.createElement("span");
      meta.className = "tcm-session-meta";
      meta.textContent = [session.display_time, session.status_label].filter(Boolean).join(" · ");
      main.appendChild(title);
      main.appendChild(meta);
      open.appendChild(dot);
      open.appendChild(main);
      open.addEventListener("click", () => {
        writeCookie(session.id);
        window.location.href = "/";
      });

      const more = document.createElement("button");
      more.type = "button";
      more.className = "tcm-session-more";
      more.setAttribute("aria-label", "会话操作");
      more.textContent = "⋯";

      const menu = document.createElement("div");
      menu.className = "tcm-session-menu";
      menu.hidden = true;
      const rename = document.createElement("button");
      rename.type = "button";
      rename.textContent = "重命名";
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "danger";
      remove.textContent = "删除";
      menu.appendChild(rename);
      menu.appendChild(remove);

      more.addEventListener("click", (event) => {
        event.stopPropagation();
        const willOpen = menu.hidden;
        closeSessionMenus(menu);
        menu.hidden = !willOpen;
        item.classList.toggle("menu-open", willOpen);
      });
      rename.addEventListener("click", (event) => {
        event.stopPropagation();
        closeSessionMenus();
        openSessionDialog("rename", session);
      });
      remove.addEventListener("click", (event) => {
        event.stopPropagation();
        closeSessionMenus();
        openSessionDialog("delete", session);
      });

      item.appendChild(open);
      item.appendChild(more);
      item.appendChild(menu);
      list.appendChild(item);
    }
  };

  const FINISHED_STATUSES = new Set(["completed", "failed", "cancelled", "interrupted"]);
  let reloadingFinishedSession = false;
  const statusStorageKey = (id) => `tcm_session_status:${id}`;
  const readStoredStatus = (id) => {
    try {
      return sessionStorage.getItem(statusStorageKey(id)) || "";
    } catch (error) {
      return "";
    }
  };
  const storeStatus = (id, status) => {
    try {
      sessionStorage.setItem(statusStorageKey(id), status);
    } catch (error) {
      // sessionStorage 不可用时只影响兜底刷新，不影响侧栏本身。
    }
  };
  // 当前会话从“运行中”变为终态时整页刷新，补齐可能停止同步的聊天区。
  const reloadFinishedSession = (sessions) => {
    const currentId = readCookie();
    if (!currentId || reloadingFinishedSession) {
      return;
    }
    const row = sessions.find((item) => item && item.id === currentId);
    if (!row) {
      return;
    }
    const status = String(row.status || "");
    if (readStoredStatus(currentId) === "running" && FINISHED_STATUSES.has(status)) {
      storeStatus(currentId, status);
      reloadingFinishedSession = true;
      window.location.reload();
      return;
    }
    storeStatus(currentId, status);
  };

  const incompleteKey = (id, status) => `tcm_session_incomplete:${id}:${status}`;
  const terminalMarkerPresent = (label) => {
    const scroller = findScroller();
    return !!scroller && !!label && scroller.innerText.includes(`会话状态：${label}`);
  };
  // 页面停在半途时（例如渲染中断），会话已结束且长时间无新内容则重放一次。
  const reloadIncompleteSession = (sessions) => {
    const currentId = readCookie();
    if (!currentId || reloadingFinishedSession) {
      return;
    }
    const row = sessions.find((item) => item && item.id === currentId);
    if (!row) {
      return;
    }
    const status = String(row.status || "");
    if (status === "running") {
      try {
        FINISHED_STATUSES.forEach((value) => {
          sessionStorage.removeItem(incompleteKey(currentId, value));
        });
      } catch (error) {
        // sessionStorage 不可用时忽略。
      }
      return;
    }
    if (!FINISHED_STATUSES.has(status)) {
      return;
    }
    const label = String(row.status_label || "");
    if (!label || terminalMarkerPresent(label)) {
      return;
    }
    try {
      if (sessionStorage.getItem(incompleteKey(currentId, status))) {
        return;
      }
    } catch (error) {
      return;
    }
    if (Date.now() - pageLoadedAt < 25000 || Date.now() - lastActivityAt < 15000) {
      return;
    }
    try {
      sessionStorage.setItem(incompleteKey(currentId, status), "1");
    } catch (error) {
      return;
    }
    reloadingFinishedSession = true;
    window.location.reload();
  };

  const loadSessions = async () => {
    try {
      const response = await fetch(`/public/sessions.json?t=${Date.now()}`, { cache: "no-store" });
      if (!response.ok) {
        render([]);
        return;
      }
      const payload = await response.json();
      const sessions = Array.isArray(payload.sessions) ? payload.sessions : [];
      reloadFinishedSession(sessions);
      reloadIncompleteSession(sessions);
      render(sessions);
    } catch (error) {
      render([]);
    }
  };

  const start = () => {
    ensureSidebar();
    ensureScrollLatest();
    loadSessions();
    setInterval(loadSessions, 5000);
    refreshRunRail();
    updateScrollLatest();
    if (readCookie()) {
      requestAnimationFrame(scrollToBottom);
    }
  };

  // Chainlit 自带的新建对话按钮会保留页面，只清 cookie；侧栏按钮则整页重开。
  document.addEventListener("click", (event) => {
    if (event.target.closest && event.target.closest("#new-chat-button")) {
      clearCookie();
    }
  }, true);
  document.addEventListener("click", (event) => {
    if (!event.target.closest || !event.target.closest(".tcm-session-menu, .tcm-session-more")) {
      closeSessionMenus();
    }
  }, true);

  if (document.body) {
    observer.observe(document.body, { childList: true, subtree: true });
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();

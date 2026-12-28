/**
 * AI Human Recognition System - Core Frontend Controller
 * Handles theme switching, responsive sidebar, table filtering, Excel export,
 * employee modals & face image previews, live camera controls, and charts.
 */

(function () {
  "use strict";

  const THEME_STORAGE_KEY = "ahr_ui_theme";
  const SIDEBAR_STORAGE_KEY = "ahr_sidebar_collapsed";

  function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") || "" : "";
  }

  function isCloudDashboardOnly() {
    const meta = document.querySelector('meta[name="cloud-dashboard-only"]');
    return meta ? meta.getAttribute("content") === "1" : false;
  }

  /**
   * Run a periodic sync/async polling callback with exponential backoff on error
   * and optional pause while the document tab is hidden.
   */
  function pollWithBackoff(fn, intervalMs, options = {}) {
    const baseInterval = Math.max(50, Number(intervalMs) || 1000);
    const {
      immediate = false,
      pauseWhenHidden = true,
      maxBackoffFactor = 6,
      onSuccess = null,
      onFailure = null,
    } = options;
    const maxFactor = Math.max(1, Number(maxBackoffFactor) || 1);

    let timerId = null;
    let stopped = false;
    let inFlight = false;
    let failures = 0;

    const scheduleNext = (delayMs) => {
      if (stopped) return;
      if (timerId !== null) {
        clearTimeout(timerId);
      }
      timerId = setTimeout(runTick, delayMs);
    };

    const runTick = async () => {
      timerId = null;
      if (stopped) return;
      if (pauseWhenHidden && typeof document !== "undefined" && document.hidden) {
        scheduleNext(baseInterval);
        return;
      }
      if (inFlight) {
        scheduleNext(baseInterval);
        return;
      }
      inFlight = true;
      let nextDelay = baseInterval;
      try {
        const result = await fn();
        if (stopped) return;
        failures = 0;
        if (typeof onSuccess === "function") {
          onSuccess(result);
        }
      } catch (err) {
        if (stopped) return;
        failures += 1;
        const factor = Math.min(maxFactor, Math.pow(2, failures));
        nextDelay = Math.round(baseInterval * factor);
        if (typeof onFailure === "function") {
          onFailure(err, failures);
        }
      } finally {
        inFlight = false;
      }
      if (!stopped) {
        scheduleNext(nextDelay);
      }
    };

    let onVisibilityChange = null;
    if (pauseWhenHidden && typeof document !== "undefined") {
      onVisibilityChange = () => {
        if (!document.hidden && !stopped && !inFlight) {
          if (timerId !== null) {
            clearTimeout(timerId);
            timerId = null;
          }
          runTick();
        }
      };
      document.addEventListener("visibilitychange", onVisibilityChange);
    }

    if (immediate) {
      runTick();
    } else {
      scheduleNext(baseInterval);
    }

    return {
      stop() {
        stopped = true;
        if (timerId !== null) {
          clearTimeout(timerId);
          timerId = null;
        }
        if (onVisibilityChange && typeof document !== "undefined") {
          document.removeEventListener("visibilitychange", onVisibilityChange);
        }
      },
      triggerNow() {
        if (stopped) return;
        if (timerId !== null) {
          clearTimeout(timerId);
          timerId = null;
        }
        return runTick();
      },
      isStopped() {
        return stopped;
      },
    };
  }

  /* ------------------------------------------------------------------------
     Predictive Employee Search Combobox (replaces <select data-employee-search>)
     ------------------------------------------------------------------------ */
  function parseEmployeeOption(opt) {
    const label = (opt.textContent || "").trim();
    const value = opt.value || "";
    const match = label.match(/^(.*?)\s*\(([^()]+)\)(?:\s*[—-]\s*(.+))?$/);
    if (match) {
      const name = match[1].trim();
      const empId = match[2].trim();
      const dept = (match[3] || "").trim();
      return {
        value,
        label,
        name,
        empId,
        dept,
        searchText: `${name} ${empId} ${dept}`.toLowerCase(),
      };
    }
    return {
      value,
      label,
      name: label,
      empId: value,
      dept: "",
      searchText: `${label} ${value}`.toLowerCase(),
    };
  }

  function rankEmployeeOptions(items, rawQuery) {
    const q = (rawQuery || "").trim().toLowerCase();
    if (!q) return items.slice(0, 40);
    const terms = q.split(/\s+/).filter(Boolean);
    const scored = [];
    for (const item of items) {
      if (!terms.every((t) => item.searchText.includes(t))) continue;
      const nLow = item.name.toLowerCase();
      const idLow = item.empId.toLowerCase();
      const dLow = item.dept.toLowerCase();
      let score = 3;
      if (nLow.startsWith(q) || idLow.startsWith(q)) {
        score = 0;
      } else if (nLow.split(/\s+/).some((w) => w.startsWith(terms[0])) || idLow.includes(terms[0])) {
        score = 1;
      } else if (dLow && dLow.startsWith(terms[0])) {
        score = 2;
      }
      scored.push({ item, score });
    }
    scored.sort((a, b) => a.score - b.score || a.item.name.localeCompare(b.item.name));
    return scored.map((s) => s.item);
  }

  function appendHighlightedMatch(parent, text, terms) {
    if (!text) return;
    if (!terms || !terms.length) {
      parent.appendChild(document.createTextNode(text));
      return;
    }
    const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).filter(Boolean);
    if (!escaped.length) {
      parent.appendChild(document.createTextNode(text));
      return;
    }
    const re = new RegExp(`(${escaped.join("|")})`, "ig");
    let lastIdx = 0;
    let match;
    while ((match = re.exec(text)) !== null) {
      if (match.index > lastIdx) {
        parent.appendChild(document.createTextNode(text.slice(lastIdx, match.index)));
      }
      const mark = document.createElement("mark");
      mark.className = "emp-search-match";
      mark.textContent = match[0];
      parent.appendChild(mark);
      lastIdx = match.index + match[0].length;
      if (match[0].length === 0) re.lastIndex += 1;
    }
    if (lastIdx < text.length) {
      parent.appendChild(document.createTextNode(text.slice(lastIdx)));
    }
  }

  function enhanceEmployeeSearchSelect(selectEl) {
    if (!selectEl) return null;
    if (selectEl._empSearch) return selectEl._empSearch;

    const isSm = selectEl.classList.contains("form-select-sm");
    const placeholder =
      selectEl.getAttribute("data-search-placeholder") || "Search employee by name, ID, or department…";
    let isRequired = Boolean(selectEl.required);
    selectEl.required = false;
    selectEl.classList.add("d-none");

    const wrapper = document.createElement("div");
    wrapper.className = "emp-search-combobox";
    if (selectEl.classList.contains("mb-2")) wrapper.classList.add("mb-2");

    const inputGroup = document.createElement("div");
    inputGroup.className = `input-group emp-search-input-group${isSm ? " input-group-sm" : ""}`;

    const iconSpan = document.createElement("span");
    iconSpan.className = "input-group-text";
    iconSpan.innerHTML = '<i class="fa-solid fa-magnifying-glass"></i>';

    const input = document.createElement("input");
    input.type = "text";
    input.className = `form-control emp-search-input${isSm ? " form-control-sm" : ""}`;
    input.placeholder = placeholder;
    input.autocomplete = "off";
    input.required = isRequired;
    input.setAttribute("role", "combobox");
    input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-expanded", "false");

    const listboxId = `${selectEl.id || "empSearch"}_listbox_${Math.random().toString(16).slice(2, 7)}`;
    input.setAttribute("aria-controls", listboxId);

    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "btn btn-outline-secondary emp-search-clear-btn d-none";
    clearBtn.title = "Clear employee selection";
    clearBtn.setAttribute("aria-label", "Clear employee selection");
    clearBtn.innerHTML = '<i class="fa-solid fa-xmark"></i>';

    const dropdown = document.createElement("div");
    dropdown.id = listboxId;
    dropdown.className = "emp-search-dropdown d-none";
    dropdown.setAttribute("role", "listbox");

    inputGroup.append(iconSpan, input, clearBtn);
    wrapper.append(inputGroup, dropdown);
    selectEl.insertAdjacentElement("afterend", wrapper);

    if (selectEl.id) {
      document.querySelectorAll(`label[for="${CSS.escape(selectEl.id)}"]`).forEach((lbl) => {
        lbl.addEventListener("click", (e) => {
          e.preventDefault();
          input.focus();
        });
      });
    }

    let items = [];
    let visibleMatches = [];
    let activeIdx = -1;
    let isOpen = false;

    const readOptions = () => {
      items = Array.from(selectEl.options)
        .filter((opt) => (opt.value || "").trim() !== "")
        .map(parseEmployeeOption);
    };

    const getSelectedItem = () => {
      const val = selectEl.value || "";
      return val ? items.find((it) => it.value === val) || null : null;
    };

    const updateValidity = () => {
      if (!isRequired) {
        const isVisible = Boolean(wrapper.offsetParent);
        if (isVisible && input.value.trim() !== "" && !(selectEl.value || "")) {
          input.setCustomValidity("Select an employee from the list or clear the search box.");
        } else {
          input.setCustomValidity("");
        }
        return;
      }
      if (!(selectEl.value || "")) {
        input.setCustomValidity("Please select an employee from the predictive suggestions.");
      } else {
        input.setCustomValidity("");
      }
    };

    const updateClearButton = () => {
      clearBtn.classList.toggle("d-none", input.value.length === 0 && !(selectEl.value || ""));
    };

    const closeDropdown = () => {
      isOpen = false;
      activeIdx = -1;
      dropdown.classList.add("d-none");
      input.setAttribute("aria-expanded", "false");
    };

    const selectItem = (item) => {
      const prev = selectEl.value || "";
      selectEl.value = item ? item.value : "";
      input.value = item ? item.label : "";
      updateClearButton();
      updateValidity();
      closeDropdown();
      if (prev !== selectEl.value) {
        selectEl.dispatchEvent(new Event("change", { bubbles: true }));
      }
    };

    const highlightActiveRow = () => {
      const optionEls = dropdown.querySelectorAll(".emp-search-option");
      optionEls.forEach((el, idx) => {
        const active = idx === activeIdx;
        el.classList.toggle("is-active", active);
        el.setAttribute("aria-selected", active ? "true" : "false");
        if (active) el.scrollIntoView({ block: "nearest" });
      });
    };

    const renderSuggestions = (query) => {
      const q = (query || "").trim();
      const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
      const ranked = rankEmployeeOptions(items, q);
      const truncated = ranked.length > 40;
      visibleMatches = ranked.slice(0, 40);
      activeIdx = visibleMatches.length > 0 ? 0 : -1;

      dropdown.replaceChildren();
      if (!items.length) {
        const empty = document.createElement("div");
        empty.className = "emp-search-empty";
        empty.textContent = "No employees enrolled yet.";
        dropdown.appendChild(empty);
      } else if (!visibleMatches.length) {
        const empty = document.createElement("div");
        empty.className = "emp-search-empty";
        empty.textContent = `No employee matching "${q}".`;
        dropdown.appendChild(empty);
      } else {
        const selectedVal = selectEl.value || "";
        visibleMatches.forEach((item, idx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "emp-search-option";
          if (idx === activeIdx) btn.classList.add("is-active");
          if (selectedVal && item.value === selectedVal) btn.classList.add("is-selected");
          btn.setAttribute("role", "option");
          btn.setAttribute("aria-selected", idx === activeIdx ? "true" : "false");

          const main = document.createElement("span");
          main.className = "emp-search-option-main";

          const nameSpan = document.createElement("span");
          nameSpan.className = "emp-search-option-name";
          appendHighlightedMatch(nameSpan, item.name, terms);
          main.appendChild(nameSpan);

          if (item.dept) {
            const deptSpan = document.createElement("span");
            deptSpan.className = "emp-search-option-dept";
            appendHighlightedMatch(deptSpan, item.dept, terms);
            main.appendChild(deptSpan);
          }

          const idBadge = document.createElement("span");
          idBadge.className = "emp-search-option-id";
          appendHighlightedMatch(idBadge, item.empId, terms);

          btn.append(main, idBadge);
          btn.addEventListener("mousedown", (e) => {
            e.preventDefault();
            selectItem(item);
          });
          btn.addEventListener("mouseenter", () => {
            activeIdx = idx;
            highlightActiveRow();
          });
          dropdown.appendChild(btn);
        });

        if (truncated || (!q && items.length > visibleMatches.length)) {
          const hint = document.createElement("div");
          hint.className = "emp-search-hint";
          hint.textContent = `Showing top ${visibleMatches.length} of ${ranked.length} matches — type to filter further`;
          dropdown.appendChild(hint);
        }
      }
    };

    const openDropdown = (forceShowAll = false) => {
      const selected = getSelectedItem();
      const query = forceShowAll || (selected && input.value === selected.label) ? "" : input.value;
      renderSuggestions(query);
      const rect = input.getBoundingClientRect();
      const spaceBelow = window.innerHeight - rect.bottom;
      const spaceAbove = rect.top;
      dropdown.classList.toggle("is-dropup", spaceBelow < 220 && spaceAbove > spaceBelow);
      dropdown.classList.remove("d-none");
      isOpen = true;
      input.setAttribute("aria-expanded", "true");
    };

    input.addEventListener("focus", () => {
      openDropdown(true);
    });

    input.addEventListener("click", () => {
      if (!isOpen) openDropdown(true);
    });

    input.addEventListener("input", () => {
      const selected = getSelectedItem();
      if (selected && input.value !== selected.label) {
        selectEl.value = "";
        selectEl.dispatchEvent(new Event("change", { bubbles: true }));
      } else if (!selected && selectEl.value) {
        selectEl.value = "";
        selectEl.dispatchEvent(new Event("change", { bubbles: true }));
      }
      updateClearButton();
      updateValidity();
      openDropdown(false);
    });

    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (!isOpen) {
          openDropdown(false);
          return;
        }
        if (visibleMatches.length) {
          activeIdx = (activeIdx + 1) % visibleMatches.length;
          highlightActiveRow();
        }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (!isOpen) {
          openDropdown(false);
          return;
        }
        if (visibleMatches.length) {
          activeIdx = activeIdx <= 0 ? visibleMatches.length - 1 : activeIdx - 1;
          highlightActiveRow();
        }
      } else if (e.key === "Enter") {
        if (isOpen && activeIdx >= 0 && visibleMatches[activeIdx]) {
          e.preventDefault();
          selectItem(visibleMatches[activeIdx]);
        }
      } else if (e.key === "Escape") {
        if (isOpen) {
          e.preventDefault();
          e.stopPropagation();
          closeDropdown();
        }
      }
    });

    input.addEventListener("blur", () => {
      setTimeout(() => {
        if (!wrapper.contains(document.activeElement)) {
          closeDropdown();
          updateValidity();
        }
      }, 120);
    });

    clearBtn.addEventListener("click", () => {
      const prev = selectEl.value || "";
      selectEl.value = "";
      input.value = "";
      updateClearButton();
      updateValidity();
      if (prev !== "") {
        selectEl.dispatchEvent(new Event("change", { bubbles: true }));
      }
      input.focus();
      openDropdown(true);
    });

    const api = {
      sync() {
        const selected = getSelectedItem();
        input.value = selected ? selected.label : "";
        updateClearButton();
        updateValidity();
        closeDropdown();
      },
      refresh() {
        readOptions();
        api.sync();
      },
      setRequired(req) {
        isRequired = Boolean(req);
        input.required = isRequired;
        updateValidity();
      },
      focus() {
        input.focus();
      },
    };

    readOptions();
    api.sync();
    selectEl._empSearch = api;
    return api;
  }

  function initPredictiveEmployeeSelects() {
    document.querySelectorAll("select[data-employee-search]").forEach((sel) => {
      enhanceEmployeeSearchSelect(sel);
    });
  }

  /* ------------------------------------------------------------------------
     1. Theme Management (Light / Dark Mode)
     ------------------------------------------------------------------------ */
  function getPreferredTheme() {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "dark" || saved === "light") return saved;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-bs-theme", theme);
    localStorage.setItem(THEME_STORAGE_KEY, theme);
    updateThemeToggleIcons(theme);
    document.dispatchEvent(new CustomEvent("ahr:themechange", { detail: { theme } }));
  }

  function updateThemeToggleIcons(theme) {
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      const icon = btn.querySelector("i");
      const label = btn.querySelector("[data-theme-label]");
      if (icon) {
        icon.className = theme === "dark" ? "fa-solid fa-sun" : "fa-solid fa-moon";
      }
      if (label) {
        label.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
      }
      btn.setAttribute(
        "title",
        theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode"
      );
    });
  }

  function initThemeToggle() {
    const current = document.documentElement.getAttribute("data-bs-theme") || getPreferredTheme();
    updateThemeToggleIcons(current);

    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const active = document.documentElement.getAttribute("data-bs-theme") || "light";
        applyTheme(active === "dark" ? "light" : "dark");
      });
    });
  }

  /* ------------------------------------------------------------------------
     2. Responsive Sidebar & Live Topbar Clock
     ------------------------------------------------------------------------ */
  function initSidebar() {
    const toggleBtn = document.getElementById("sidebarToggleBtn");
    const backdrop = document.getElementById("sidebarBackdrop");
    const isDesktop = () => window.innerWidth >= 992;

    if (isDesktop() && localStorage.getItem(SIDEBAR_STORAGE_KEY) === "true") {
      document.body.classList.add("sidebar-collapsed");
    }

    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => {
        if (isDesktop()) {
          document.body.classList.toggle("sidebar-collapsed");
          localStorage.setItem(
            SIDEBAR_STORAGE_KEY,
            document.body.classList.contains("sidebar-collapsed") ? "true" : "false"
          );
        } else {
          document.body.classList.toggle("sidebar-mobile-open");
        }
      });
    }

    if (backdrop) {
      backdrop.addEventListener("click", () => {
        document.body.classList.remove("sidebar-mobile-open");
      });
    }

    window.addEventListener("resize", () => {
      if (isDesktop()) {
        document.body.classList.remove("sidebar-mobile-open");
      }
    });
  }

  function initLiveClock() {
    const clockEl = document.getElementById("liveSystemClock");
    if (!clockEl) return;
    const tick = () => {
      const now = new Date();
      clockEl.textContent = now.toLocaleString(undefined, {
        weekday: "short",
        month: "short",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    };
    pollWithBackoff(tick, 1000, {
      immediate: true,
      pauseWhenHidden: true,
      maxBackoffFactor: 1,
    });
  }

  /* ------------------------------------------------------------------------
     3. Toast Notification Helper
     ------------------------------------------------------------------------ */
  function showToast(message, variant = "primary") {
    const container = document.getElementById("ahrToastContainer");
    if (!container || typeof bootstrap === "undefined") return;

    const iconMap = {
      success: "fa-circle-check",
      danger: "fa-triangle-exclamation",
      warning: "fa-circle-exclamation",
      info: "fa-circle-info",
      primary: "fa-bell",
    };
    const icon = iconMap[variant] || iconMap.primary;

    const toastEl = document.createElement("div");
    toastEl.className = `toast align-items-center text-bg-${variant} border-0 shadow`;
    toastEl.setAttribute("role", "alert");
    toastEl.setAttribute("aria-live", "assertive");
    toastEl.setAttribute("aria-atomic", "true");
    toastEl.innerHTML = `
      <div class="d-flex">
        <div class="toast-body d-flex align-items-center gap-2">
          <i class="fa-solid ${icon}" aria-hidden="true"></i>
          <span></span>
        </div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button>
      </div>
    `;
    toastEl.querySelector("span").textContent = message;
    container.appendChild(toastEl);

    const toast = new bootstrap.Toast(toastEl, { delay: 3800 });
    toastEl.addEventListener("hidden.bs.toast", () => toastEl.remove());
    toast.show();
  }

  /* ------------------------------------------------------------------------
     4. Login & Setup Form Enhancements (Password Toggle + Bootstrap Validation)
     ------------------------------------------------------------------------ */
  function initLoginPage() {
    const toggleBtn = document.getElementById("togglePasswordBtn");
    const passwordInput = document.getElementById("loginPassword");
    if (toggleBtn && passwordInput) {
      toggleBtn.addEventListener("click", () => {
        const isPassword = passwordInput.type === "password";
        passwordInput.type = isPassword ? "text" : "password";
        const icon = toggleBtn.querySelector("i");
        if (icon) {
          icon.className = isPassword ? "fa-regular fa-eye-slash" : "fa-regular fa-eye";
        }
      });
    }

    const setupForm = document.getElementById("setupForm");
    const setupPass = document.getElementById("setupPassword");
    const setupConfirm = document.getElementById("setupConfirmPassword");
    const syncSetupPasswordMatch = () => {
      if (!setupPass || !setupConfirm) return;
      if (setupConfirm.value && setupConfirm.value !== setupPass.value) {
        setupConfirm.setCustomValidity("Passwords do not match.");
      } else {
        setupConfirm.setCustomValidity("");
      }
    };
    if (setupPass && setupConfirm) {
      setupPass.addEventListener("input", syncSetupPasswordMatch);
      setupConfirm.addEventListener("input", syncSetupPasswordMatch);
    }

    document.querySelectorAll("form.needs-validation, #loginForm, #setupForm").forEach((formEl) => {
      if (formEl.dataset.validationWired === "1") return;
      formEl.dataset.validationWired = "1";
      formEl.addEventListener("submit", (e) => {
        if (formEl === setupForm) syncSetupPasswordMatch();
        formEl.classList.add("was-validated");
        if (!formEl.checkValidity()) {
          e.preventDefault();
          e.stopPropagation();
          return;
        }
        const submitBtn =
          formEl.querySelector("#loginSubmitBtn") ||
          formEl.querySelector("#setupSubmitBtn");
        if (submitBtn) {
          submitBtn.disabled = true;
          const busyText = formEl === setupForm ? "Provisioning..." : "Signing in...";
          submitBtn.innerHTML =
            `<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>${busyText}`;
        }
      });
    });
  }

  /* ------------------------------------------------------------------------
     5. Reusable Table Filtering Controller
     ------------------------------------------------------------------------ */
  function initTableFilters() {
    document.querySelectorAll("[data-filter-table]").forEach((controlsRoot) => {
      const tableSelector = controlsRoot.getAttribute("data-filter-table");
      const table = document.querySelector(tableSelector);
      if (!table) return;

      const tbody = table.querySelector("tbody");
      const countBadge = document.querySelector(
        controlsRoot.getAttribute("data-count-target") || ""
      );

      const applyFilters = () => {
        const rows = Array.from(tbody.querySelectorAll("tr[data-filter-row]"));
        const searchInput = controlsRoot.querySelector("[data-filter-search]");
        const query = (searchInput ? searchInput.value : "").trim().toLowerCase();

        const selects = Array.from(controlsRoot.querySelectorAll("[data-filter-attr]"));
        const dateInput = controlsRoot.querySelector("[data-filter-date]");
        const activeOnlyCheck = controlsRoot.querySelector("[data-filter-active-only]");
        const targetDate = dateInput ? dateInput.value.trim() : "";

        let visibleCount = 0;
        rows.forEach((row) => {
          let matches = true;
          if (activeOnlyCheck && activeOnlyCheck.checked) {
            const st = (row.getAttribute("data-status") || "").trim().toUpperCase();
            if (st !== "ACTIVE") matches = false;
          }
          if (matches && query) {
            const haystack = (row.textContent || "").toLowerCase();
            if (!haystack.includes(query)) matches = false;
          }
          if (matches && targetDate) {
            const rowDate = (row.getAttribute("data-date") || "").trim();
            if (rowDate && rowDate !== targetDate) matches = false;
          }
          if (matches) {
            for (const sel of selects) {
              const attr = sel.getAttribute("data-filter-attr");
              const val = (sel.value || "ALL").trim().toUpperCase();
              if (val !== "ALL") {
                const rowVal = (row.getAttribute(`data-${attr}`) || "").trim().toUpperCase();
                if (rowVal !== val) {
                  matches = false;
                  break;
                }
              }
            }
          }
          row.classList.toggle("d-none", !matches);
          if (matches) visibleCount++;
        });

        const emptyRow = tbody.querySelector("tr[data-empty-row]");
        if (emptyRow) {
          emptyRow.classList.toggle("d-none", visibleCount > 0);
        }
        if (countBadge) {
          countBadge.textContent = String(visibleCount);
        }
        if (tableSelector === "#securityAlertsTable") {
          const listViewBadge = document.getElementById("alertsListViewCountBadge");
          if (listViewBadge) {
            listViewBadge.textContent = String(visibleCount);
          }
          const onlyActive = Boolean(activeOnlyCheck && activeOnlyCheck.checked);
          let pendingVisible = 0;
          document.querySelectorAll("tr[data-pending-snap-row]").forEach((pRow) => {
            const pStatus = (pRow.getAttribute("data-pending-status") || "").toUpperCase();
            const showRow = !onlyActive || pStatus === "PENDING";
            pRow.classList.toggle("d-none", !showRow);
            if (showRow) pendingVisible++;
          });
          const pendingEmpty = document.querySelector("tr[data-pending-empty-row]");
          if (pendingEmpty) {
            pendingEmpty.classList.toggle("d-none", pendingVisible > 0);
          }
          const pendingBadge = document.getElementById("pendingQueueVisibleCount");
          if (pendingBadge) {
            pendingBadge.textContent = String(pendingVisible);
          }
        }
      };

      controlsRoot.querySelectorAll("input, select").forEach((el) => {
        const evt =
          el.tagName === "INPUT" && el.type !== "date" && el.type !== "checkbox"
            ? "input"
            : "change";
        el.addEventListener(evt, () => {
          if (el.getAttribute("data-filter-attr") === "status" && el.value !== "ALL") {
            const activeOnly = controlsRoot.querySelector("[data-filter-active-only]");
            if (activeOnly) activeOnly.checked = false;
          }
          applyFilters();
        });
      });

      const resetBtn = controlsRoot.querySelector("[data-filter-reset]");
      if (resetBtn) {
        resetBtn.addEventListener("click", () => {
          controlsRoot.querySelectorAll("input").forEach((i) => {
            if (i.type === "checkbox") i.checked = false;
            else if (i.type !== "hidden") i.value = "";
          });
          controlsRoot.querySelectorAll("select").forEach((s) => {
            s.value = "ALL";
          });
          applyFilters();
        });
      }
      applyFilters();

      const emptyResetBtn = tbody.querySelector("[data-empty-reset]");
      if (emptyResetBtn && resetBtn) {
        emptyResetBtn.addEventListener("click", () => resetBtn.click());
      }

      table._ahrApplyFilters = applyFilters;
      applyFilters();
    });
  }

  /* ------------------------------------------------------------------------
     6. Excel (.xls SpreadsheetML) & CSV Export for Attendance / Reports
     ------------------------------------------------------------------------ */
  function escapeXml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function exportTableToExcel(tableSelector, filenamePrefix) {
    const table = document.querySelector(tableSelector);
    if (!table) return;

    const headers = Array.from(table.querySelectorAll("thead th"))
      .filter((th) => !th.hasAttribute("data-export-ignore"))
      .map((th) => th.textContent.trim());

    const rows = Array.from(table.querySelectorAll("tbody tr[data-filter-row]"))
      .filter((tr) => !tr.classList.contains("d-none"))
      .map((tr) =>
        Array.from(tr.querySelectorAll("td"))
          .filter((td) => !td.hasAttribute("data-export-ignore"))
          .map((td) => td.innerText.replace(/\s+/g, " ").trim())
      );

    if (rows.length === 0) {
      showToast("No visible records to export.", "warning");
      return;
    }

    const xmlRows = [
      `<Row>${headers
        .map((h) => `<Cell ss:StyleID="Header"><Data ss:Type="String">${escapeXml(h)}</Data></Cell>`)
        .join("")}</Row>`,
      ...rows.map(
        (cols) =>
          `<Row>${cols
            .map((val) => `<Cell><Data ss:Type="String">${escapeXml(val)}</Data></Cell>`)
            .join("")}</Row>`
      ),
    ].join("");

    const workbookXml = `<?xml version="1.0" encoding="UTF-8"?>
<?mso-application progid="Excel.Sheet"?>
<Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet"
 xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">
 <Styles>
  <Style ss:ID="Header">
   <Font ss:Bold="1" ss:Color="#FFFFFF"/>
   <Interior ss:Color="#1E3A8A" ss:Pattern="Solid"/>
  </Style>
 </Styles>
 <Worksheet ss:Name="Report">
  <Table>${xmlRows}</Table>
 </Worksheet>
</Workbook>`;

    const blob = new Blob([workbookXml], { type: "application/vnd.ms-excel;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const dateStamp = new Date().toISOString().slice(0, 10);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${filenamePrefix}_${dateStamp}.xls`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    showToast(`Exported ${rows.length} record(s) to Excel.`, "success");
  }

  function exportTableToCsv(tableSelector, filenamePrefix) {
    const table = document.querySelector(tableSelector);
    if (!table) return;

    const headers = Array.from(table.querySelectorAll("thead th"))
      .filter((th) => !th.hasAttribute("data-export-ignore"))
      .map((th) => `"${th.textContent.trim().replace(/"/g, '""')}"`);

    const rows = Array.from(table.querySelectorAll("tbody tr[data-filter-row]"))
      .filter((tr) => !tr.classList.contains("d-none"))
      .map((tr) =>
        Array.from(tr.querySelectorAll("td"))
          .filter((td) => !td.hasAttribute("data-export-ignore"))
          .map((td) => `"${td.innerText.replace(/\s+/g, " ").trim().replace(/"/g, '""')}"`)
          .join(",")
      );

    if (rows.length === 0) {
      showToast("No visible records to export.", "warning");
      return;
    }

    const csv = [headers.join(","), ...rows].join("\r\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const dateStamp = new Date().toISOString().slice(0, 10);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${filenamePrefix}_${dateStamp}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    showToast(`Exported ${rows.length} record(s) to CSV.`, "success");
  }

  function initExportButtons() {
    document.querySelectorAll("[data-export-excel]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const serverUrl = btn.getAttribute("data-server-url");
        if (serverUrl && btn.getAttribute("data-prefer-server") === "true") {
          window.location.href = serverUrl;
          return;
        }
        e.preventDefault();
        const tableSel = btn.getAttribute("data-export-excel");
        const prefix = btn.getAttribute("data-filename") || "attendance_report";
        exportTableToExcel(tableSel, prefix);
      });
    });

    document.querySelectorAll("[data-export-csv]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        const tableSel = btn.getAttribute("data-export-csv");
        const prefix = btn.getAttribute("data-filename") || "report";
        exportTableToCsv(tableSel, prefix);
      });
    });
  }

  /* ------------------------------------------------------------------------
     7. Employee Management (Edit, Delete, Multi-Image Face Upload Preview)
     ------------------------------------------------------------------------ */
  function initEmployeeManagement() {
    const editModalEl = document.getElementById("editEmployeeModal");
    let currentEditEmp = null;
    if (editModalEl) {
      editModalEl.addEventListener("show.bs.modal", (event) => {
        const trigger = event.relatedTarget;
        if (!trigger) return;
        const empId = trigger.getAttribute("data-emp-id") || "";
        const empName = trigger.getAttribute("data-emp-name") || "";
        const empDept = trigger.getAttribute("data-emp-dept") || "";
        const empPos = trigger.getAttribute("data-emp-pos") || "";
        const faceCnt = trigger.getAttribute("data-face-count") || "0";
        const editAction = trigger.getAttribute("data-edit-url") || "";

        currentEditEmp = {
          empId,
          empName,
          empDept: empDept || "Unassigned",
          empPos: empPos || "Staff",
          faceCnt,
        };

        const form = document.getElementById("editEmployeeForm");
        if (form && editAction) form.action = editAction;

        const idInput = document.getElementById("editEmpId");
        const idDisplay = document.getElementById("editEmpIdDisplay");
        const nameInput = document.getElementById("editEmpName");
        const deptInput = document.getElementById("editEmpDept");
        const posInput = document.getElementById("editEmpPos");
        const photoCntEl = document.getElementById("editModalPhotoCount");

        if (idInput) idInput.value = empId;
        if (idDisplay) idDisplay.value = empId;
        if (nameInput) nameInput.value = empName;
        if (deptInput) deptInput.value = empDept;
        if (posInput) posInput.value = empPos;
        if (photoCntEl) photoCntEl.textContent = faceCnt;
      });
    }

    const deleteModalEl = document.getElementById("deleteEmployeeModal");
    if (deleteModalEl) {
      let currentDeleteUrl = "";
      let currentPurgeUrl = "";

      const form = document.getElementById("deleteEmployeeForm");
      const permCheck = document.getElementById("deletePermanentCheck");
      const modeHelp = document.getElementById("deleteModeHelp");
      const confirmBtn = document.getElementById("deleteConfirmBtn");

      const syncDeleteMode = () => {
        const isPurge = Boolean(permCheck && permCheck.checked && currentPurgeUrl);
        if (form) {
          form.action = isPurge ? currentPurgeUrl : currentDeleteUrl || form.action;
        }
        if (modeHelp) {
          modeHelp.textContent = isPurge
            ? "Warning: Permanently deletes employee profile, attendance logs, and saved face photos."
            : "By default, archiving keeps historical attendance records intact.";
        }
        if (confirmBtn) {
          confirmBtn.innerHTML = isPurge
            ? '<i class="fa-solid fa-trash-can me-1"></i>Permanently Purge'
            : '<i class="fa-solid fa-box-archive me-1"></i>Archive Employee';
        }
      };

      if (permCheck) {
        permCheck.addEventListener("change", syncDeleteMode);
      }

      deleteModalEl.addEventListener("show.bs.modal", (event) => {
        const trigger = event.relatedTarget;
        if (!trigger) return;
        const empId = trigger.getAttribute("data-emp-id") || "";
        const empName = trigger.getAttribute("data-emp-name") || "";
        currentDeleteUrl = trigger.getAttribute("data-delete-url") || "";
        currentPurgeUrl = trigger.getAttribute("data-purge-url") || "";

        if (permCheck) permCheck.checked = false;
        syncDeleteMode();

        const idInput = document.getElementById("deleteEmpId");
        const label = document.getElementById("deleteEmpLabel");
        if (idInput) idInput.value = empId;
        if (label) label.textContent = `${empName} (${empId})`;
      });
    }

    const uploadModalEl = document.getElementById("uploadFaceModal");
    if (uploadModalEl) {
      const form = document.getElementById("uploadFaceForm");
      const defaultUploadAction = form
        ? form.getAttribute("data-default-action") || form.getAttribute("action") || ""
        : "";
      const targetSelect = document.getElementById("uploadEmpSelect");
      const badge = document.getElementById("uploadTargetEmployeeBadge");

      const syncUploadBadgeFromSelect = () => {
        if (!badge || !targetSelect) return;
        const selectedOption = targetSelect.options[targetSelect.selectedIndex];
        badge.textContent =
          targetSelect.value && selectedOption ? selectedOption.textContent.trim() : "Select Employee";
      };

      if (targetSelect) {
        targetSelect.addEventListener("change", () => {
          // Changing target manually must post to the default route reading form[name=employee_id]
          if (form && defaultUploadAction) {
            form.action = defaultUploadAction;
          }
          syncUploadBadgeFromSelect();
        });
      }

      uploadModalEl.addEventListener("show.bs.modal", (event) => {
        const trigger = event.relatedTarget;
        const empId = trigger ? trigger.getAttribute("data-emp-id") || "" : "";
        const empName = trigger ? trigger.getAttribute("data-emp-name") || "" : "";
        const uploadUrl = trigger ? trigger.getAttribute("data-upload-url") || "" : "";

        if (form) {
          form.action = uploadUrl || defaultUploadAction;
        }
        if (targetSelect) {
          targetSelect.value = empId;
          targetSelect._empSearch?.sync();
        }
        if (badge) {
          badge.textContent = empId ? `${empName} (${empId})` : "Select Employee";
        }
      });

      uploadModalEl.addEventListener("hidden.bs.modal", () => {
        const zone = uploadModalEl.querySelector("[data-face-dropzone]");
        if (zone) zone.dispatchEvent(new CustomEvent("dropzone:reset"));
      });

      if (form) {
        form.addEventListener("submit", (ev) => {
          const input = document.getElementById("uploadFaceInput");
          if (input && (!input.files || input.files.length === 0)) {
            ev.preventDefault();
            showToast("Please select at least one face photo before uploading.", "warning");
            const zone = uploadModalEl.querySelector("[data-face-dropzone]");
            if (zone) zone.focus();
          }
        });
      }
    }

    const photoModalEl = document.getElementById("employeePhotoModal");
    if (photoModalEl) {
      const canManagePhotos = photoModalEl.getAttribute("data-can-manage") === "1";
      const titleEl = document.getElementById("employeePhotoModalLabel");
      const subEl = document.getElementById("photoModalSub");
      const imgEl = document.getElementById("photoModalImg");
      const deptEl = document.getElementById("photoModalDept");
      const countEl = document.getElementById("photoModalCount");
      const loadingEl = document.getElementById("photoModalLoading");
      const emptyEl = document.getElementById("photoModalEmpty");
      const contentEl = document.getElementById("photoModalContent");
      const galleryGrid = document.getElementById("photoModalGalleryGrid");
      const galleryCountEl = document.getElementById("photoModalGalleryCount");
      const fileNameEl = document.getElementById("photoModalFileName");
      const deleteBtn = document.getElementById("photoModalDeleteBtn");
      const retrainNotice = document.getElementById("photoModalRetrainNotice");

      let currentPhotoEmp = null;
      let galleryPhotos = [];
      let selectedIdx = 0;

      const syncEmployeeRowPhotoState = (empId, remainingCount, newCoverUrl, empName) => {
        const row = document.querySelector(`tr[data-emp-row="${CSS.escape(empId)}"]`);
        if (!row) return;
        const cnt = Number(remainingCount) || 0;
        row.setAttribute("data-face-count", String(cnt));
        row.setAttribute("data-enrolled", cnt > 0 ? "TRAINED" : "PENDING");
        row.querySelectorAll("[data-face-count]").forEach((el) => {
          el.setAttribute("data-face-count", String(cnt));
          if (el.hasAttribute("data-photo-url")) {
            el.setAttribute("data-photo-url", newCoverUrl || "");
          }
        });

        const avatarBtn = row.querySelector(".avatar-btn");
        if (avatarBtn) {
          if (newCoverUrl) {
            avatarBtn.innerHTML = `<img src="${newCoverUrl}" alt="${empName || empId}" loading="lazy" />`;
          } else {
            const initials = (empName || empId || "EM").slice(0, 2).toUpperCase();
            avatarBtn.innerHTML = `<span>${initials}</span>`;
          }
        }

        const badge = row.querySelector("[data-emp-readiness-badge]");
        if (badge) {
          if (cnt >= 5) {
            badge.className = "badge rounded-pill badge-soft-success fw-semibold-num";
            badge.innerHTML = `<i class="fa-solid fa-circle-check me-1"></i>${cnt} photos · Ready`;
          } else if (cnt > 0) {
            badge.className = "badge rounded-pill badge-soft-info fw-semibold-num";
            badge.innerHTML = `<i class="fa-solid fa-face-smile me-1"></i>${cnt} photo(s) · Low`;
          } else {
            badge.className = "badge rounded-pill badge-soft-warning";
            badge.innerHTML = '<i class="fa-solid fa-camera me-1"></i>No face photos';
          }
        }

        const bar = row.querySelector("[data-emp-readiness-bar]");
        if (bar) {
          const pct = cnt >= 5 ? 100 : cnt * 20;
          bar.style.width = `${pct}%`;
          bar.className = `readiness-bar-fill ${cnt >= 5 ? "bg-success" : cnt > 0 ? "bg-info" : "bg-warning"}`;
        }
      };

      const renderSelectedPhoto = () => {
        const hasPhotos = galleryPhotos.length > 0;
        if (contentEl) contentEl.classList.toggle("d-none", !hasPhotos);
        if (emptyEl) emptyEl.classList.toggle("d-none", hasPhotos);
        if (countEl) countEl.textContent = `${galleryPhotos.length} photo(s)`;
        if (galleryCountEl) galleryCountEl.textContent = String(galleryPhotos.length);
        if (!hasPhotos) {
          if (imgEl) imgEl.src = "";
          if (fileNameEl) fileNameEl.textContent = "—";
          return;
        }
        selectedIdx = Math.max(0, Math.min(selectedIdx, galleryPhotos.length - 1));
        const active = galleryPhotos[selectedIdx];
        if (imgEl) {
          imgEl.src = active.url;
          imgEl.alt = currentPhotoEmp ? `${currentPhotoEmp.empName} (${active.filename})` : active.filename;
        }
        if (fileNameEl) fileNameEl.textContent = active.filename;
        if (galleryGrid) {
          galleryGrid.querySelectorAll("[data-emp-photo-idx]").forEach((card) => {
            const idx = parseInt(card.getAttribute("data-emp-photo-idx") || "0", 10);
            card.classList.toggle("is-active", idx === selectedIdx);
          });
        }
      };

      const deleteReferencePhoto = async (photo) => {
        if (!currentPhotoEmp || !photo) return;
        if (!window.confirm(`Remove training photo "${photo.filename}" for ${currentPhotoEmp.empName}?`)) {
          return;
        }
        try {
          const resp = await fetch(`/api/employees/${encodeURIComponent(currentPhotoEmp.empId)}/photos/delete`, {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-CSRFToken": getCsrfToken(),
            },
            body: JSON.stringify({ filename: photo.filename }),
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) {
            throw new Error(data.error || "Failed to remove photo.");
          }
          galleryPhotos = galleryPhotos.filter((p) => p.filename !== photo.filename);
          if (retrainNotice) retrainNotice.classList.remove("d-none");
          syncEmployeeRowPhotoState(
            currentPhotoEmp.empId,
            data.remaining_count,
            data.new_cover_url,
            currentPhotoEmp.empName
          );
          renderGallery();
          renderSelectedPhoto();
          showToast(data.message || "Reference photo removed.", "info");
        } catch (err) {
          showToast(err.message || "Failed to remove photo.", "danger");
        }
      };

      const renderGallery = () => {
        if (!galleryGrid) return;
        galleryGrid.innerHTML = "";
        galleryPhotos.forEach((photo, idx) => {
          const card = document.createElement("div");
          card.className = `cluster-thumb-card ${idx === selectedIdx ? "is-active" : ""}`;
          card.setAttribute("data-emp-photo-idx", String(idx));

          const thumb = document.createElement("img");
          thumb.src = photo.url;
          thumb.alt = photo.filename;
          thumb.setAttribute("role", "button");
          thumb.setAttribute("tabindex", "0");
          thumb.addEventListener("click", () => {
            selectedIdx = idx;
            renderSelectedPhoto();
          });
          thumb.addEventListener("keydown", (ev) => {
            if (ev.key === "Enter" || ev.key === " ") {
              ev.preventDefault();
              selectedIdx = idx;
              renderSelectedPhoto();
            }
          });
          card.appendChild(thumb);

          if (canManagePhotos) {
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "btn btn-danger btn-xs position-absolute top-0 end-0 m-1 py-0 px-1";
            delBtn.style.fontSize = "0.7rem";
            delBtn.title = `Remove ${photo.filename}`;
            delBtn.setAttribute("aria-label", `Remove ${photo.filename}`);
            delBtn.innerHTML = '<i class="fa-solid fa-trash-can" aria-hidden="true"></i>';
            delBtn.addEventListener("click", (ev) => {
              ev.stopPropagation();
              deleteReferencePhoto(photo);
            });
            card.appendChild(delBtn);
          }

          const cap = document.createElement("div");
          cap.className = "bg-dark bg-opacity-75 text-light px-1 text-truncate";
          cap.style.fontSize = "0.65rem";
          cap.textContent = photo.filename;
          card.appendChild(cap);

          galleryGrid.appendChild(card);
        });
      };

      const loadEmployeePhotoGallery = async (empMeta) => {
        currentPhotoEmp = empMeta;
        galleryPhotos = [];
        selectedIdx = 0;
        if (retrainNotice) retrainNotice.classList.add("d-none");
        if (titleEl) titleEl.textContent = empMeta.empName || "Reference Photos";
        if (subEl) subEl.textContent = `${empMeta.empId} · ${empMeta.empPos || "Staff"}`;
        if (deptEl) deptEl.textContent = empMeta.empDept || "Unassigned";
        if (countEl) countEl.textContent = `${empMeta.faceCnt || 0} photo(s)`;
        if (loadingEl) loadingEl.classList.remove("d-none");
        if (contentEl) contentEl.classList.add("d-none");
        if (emptyEl) emptyEl.classList.add("d-none");

        try {
          const resp = await fetch(`/api/employees/${encodeURIComponent(empMeta.empId)}/photos`);
          const data = await resp.json();
          if (!resp.ok || !data.ok) {
            throw new Error(data.error || "Unable to load reference photos.");
          }
          galleryPhotos = Array.isArray(data.photos) ? data.photos : [];
        } catch (err) {
          galleryPhotos = empMeta.photoUrl ? [{ filename: "reference", url: empMeta.photoUrl }] : [];
          showToast(err.message || "Could not load full photo gallery.", "warning");
        } finally {
          if (loadingEl) loadingEl.classList.add("d-none");
          renderGallery();
          renderSelectedPhoto();
        }
      };

      photoModalEl.addEventListener("show.bs.modal", (event) => {
        const trigger = event.relatedTarget;
        if (!trigger) return;
        loadEmployeePhotoGallery({
          empId: trigger.getAttribute("data-emp-id") || "",
          empName: trigger.getAttribute("data-emp-name") || "",
          empDept: trigger.getAttribute("data-emp-dept") || "Unassigned",
          empPos: trigger.getAttribute("data-emp-pos") || "Staff",
          faceCnt: trigger.getAttribute("data-face-count") || "0",
          photoUrl: trigger.getAttribute("data-photo-url") || "",
        });
      });

      if (deleteBtn) {
        deleteBtn.addEventListener("click", () => {
          if (galleryPhotos[selectedIdx]) {
            deleteReferencePhoto(galleryPhotos[selectedIdx]);
          }
        });
      }

      const editManagePhotosBtn = document.getElementById("editModalManagePhotosBtn");
      if (editManagePhotosBtn && editModalEl) {
        editManagePhotosBtn.addEventListener("click", () => {
          const editInst = bootstrap.Modal.getInstance(editModalEl);
          if (editInst) editInst.hide();
          if (currentEditEmp && currentEditEmp.empId) {
            bootstrap.Modal.getOrCreateInstance(photoModalEl).show();
            loadEmployeePhotoGallery(currentEditEmp);
          }
        });
      }

      const quickUploadBtn = document.getElementById("photoModalUploadBtn");
      if (quickUploadBtn && uploadModalEl) {
        quickUploadBtn.addEventListener("click", () => {
          const photoModal = bootstrap.Modal.getInstance(photoModalEl);
          if (photoModal) photoModal.hide();
          if (currentPhotoEmp && currentPhotoEmp.empId) {
            const targetSelect = document.getElementById("uploadEmpSelect");
            const badge = document.getElementById("uploadTargetEmployeeBadge");
            const form = document.getElementById("uploadFaceForm");
            if (form && form.getAttribute("data-default-action")) {
              form.action = form.getAttribute("data-default-action");
            }
            if (targetSelect) {
              targetSelect.value = currentPhotoEmp.empId;
              targetSelect._empSearch?.sync();
            }
            if (badge) badge.textContent = `${currentPhotoEmp.empName} (${currentPhotoEmp.empId})`;
          }
          bootstrap.Modal.getOrCreateInstance(uploadModalEl).show();
        });
      }
    }

    document.querySelectorAll("[data-emp-quick-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetVal = btn.getAttribute("data-emp-quick-filter") || "ALL";
        const sel = document.getElementById("employeeEnrolledFilter");
        if (!sel) return;
        sel.value = sel.value === targetVal ? "ALL" : targetVal;
        sel.dispatchEvent(new Event("change", { bubbles: true }));
      });
    });

    document.querySelectorAll("form[data-submit-loading]").forEach((formEl) => {
      formEl.addEventListener("submit", (ev) => {
        if (ev.defaultPrevented) return;
        const submitBtn = formEl.querySelector('button[type="submit"]');
        if (!submitBtn || submitBtn.disabled) return;
        const label = formEl.getAttribute("data-submit-loading") || "Saving…";
        submitBtn.disabled = true;
        submitBtn.innerHTML = `<span class="spinner-border spinner-border-sm me-1" role="status" aria-hidden="true"></span>${label}`;
      });
    });

    // Drag & Drop Face Image Previewer (supports multiple upload widgets)
    document.querySelectorAll("[data-face-dropzone]").forEach((zone) => {
      const inputSel = zone.getAttribute("data-face-input");
      const gridSel = zone.getAttribute("data-face-preview");
      const countSel = zone.getAttribute("data-face-count");
      const fileInput = document.querySelector(inputSel);
      const previewGrid = document.querySelector(gridSel);
      const countLabel = document.querySelector(countSel);
      if (!fileInput || !previewGrid) return;

      let selectedFiles = [];

      const syncInputFiles = () => {
        const dt = new DataTransfer();
        selectedFiles.forEach((f) => dt.items.add(f));
        fileInput.files = dt.files;
        if (countLabel) {
          countLabel.textContent = `${selectedFiles.length} image(s) selected`;
        }
      };

      const renderPreviews = () => {
        previewGrid.innerHTML = "";
        selectedFiles.forEach((file, idx) => {
          const item = document.createElement("div");
          item.className = "face-preview-item";
          const img = document.createElement("img");
          img.alt = file.name;
          const reader = new FileReader();
          reader.onload = (ev) => {
            img.src = ev.target.result;
          };
          reader.readAsDataURL(file);

          const removeBtn = document.createElement("button");
          removeBtn.type = "button";
          removeBtn.className = "face-preview-remove";
          removeBtn.innerHTML = '<i class="fa-solid fa-xmark" aria-hidden="true"></i>';
          removeBtn.title = "Remove image";
          removeBtn.setAttribute("aria-label", `Remove ${file.name || "selected image"}`);
          removeBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            selectedFiles.splice(idx, 1);
            syncInputFiles();
            renderPreviews();
          });

          item.appendChild(img);
          item.appendChild(removeBtn);
          previewGrid.appendChild(item);
        });
      };

      const addFiles = (fileList) => {
        Array.from(fileList).forEach((file) => {
          if (file.type && file.type.startsWith("image/")) {
            selectedFiles.push(file);
          }
        });
        syncInputFiles();
        renderPreviews();
      };

      zone.addEventListener("click", () => fileInput.click());
      zone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          fileInput.click();
        }
      });
      zone.addEventListener("dropzone:reset", () => {
        selectedFiles = [];
        syncInputFiles();
        renderPreviews();
      });
      zone.addEventListener("dragover", (e) => {
        e.preventDefault();
        zone.classList.add("dragover");
      });
      zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
      zone.addEventListener("drop", (e) => {
        e.preventDefault();
        zone.classList.remove("dragover");
        addFiles(e.dataTransfer.files);
      });
      fileInput.addEventListener("change", () => {
        selectedFiles = Array.from(fileInput.files || []).filter((f) =>
          f.type.startsWith("image/")
        );
        if (countLabel) {
          countLabel.textContent = `${selectedFiles.length} image(s) selected`;
        }
        renderPreviews();
      });
    });
  }

  /* ------------------------------------------------------------------------
     8. Live Camera Feed & Face Recognition Page Controls
     ------------------------------------------------------------------------ */
  function normalizeBackendInfo(rawBackend) {
    const key = String(rawBackend || "lbph").trim().toLowerCase();
    if (key === "sface") return { key: "sface", label: "SFace", isFallback: false };
    if (key === "arcface_onnx" || key === "arcface") {
      return { key: "arcface_onnx", label: "ArcFace", isFallback: false };
    }
    return { key: "lbph", label: "LBPH", isFallback: true };
  }

  function getDefaultRecognitionBackend() {
    const table = document.getElementById("recognitionLogTable");
    return (table && table.getAttribute("data-default-backend")) || "lbph";
  }

  function updateDetectedPersonPanel(det) {
    if (!det) return;
    const personId = det.person_id || det.employee_id || "UNKNOWN";
    const personName = det.person_name || det.name || (personId !== "UNKNOWN" ? personId : "Unknown Person");
    const rawType = det.person_type || (personId && personId !== "UNKNOWN" ? "KNOWN" : "UNKNOWN");
    const personType = String(rawType).toUpperCase();
    const isKnown = personType === "KNOWN";
    const isUncertain = personType === "UNCERTAIN";
    const dept = det.department || (isKnown ? "Unassigned" : "Visitor / N/A");
    const pos = det.position || (isKnown ? "Staff" : "Visitor / Unregistered");
    const camName = det.camera_name || det.camera_id || "Main Camera";
    const timeStr = det.time || new Date().toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
    const trackId = det.track_id !== undefined && det.track_id !== null ? String(det.track_id) : "-";
    const eventType = String(det.event_type || "ENTRY").toUpperCase();
    const pct = Math.max(0, Math.min(100, Math.round(Number(det.confidence || 0))));
    const backendInfo = normalizeBackendInfo(det.backend || getDefaultRecognitionBackend());

    const setText = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };

    setText("detectedPersonName", personName);
    setText("detectedPersonId", personId);
    setText("detectedPersonDept", dept);
    setText("detectedPersonPos", pos);
    setText("detectedPersonCamera", camName);
    setText("detectedPersonTime", timeStr);
    setText("detectedTrackId", `#${trackId}`);
    setText("detectedEventDirection", eventType);

    const details = det.details || {};
    setText("detectedCheckIn", details.check_in || "---");
    setText("detectedDaysPresent", details.days_present ?? "---");
    setText("detectedPhotoCount", details.photo_count ?? "---");
    setText("detectedConsent", details.consent_date || "---");

    const avatarEl = document.getElementById("detectedPersonAvatar");
    if (avatarEl) {
      const icon = document.createElement("i");
      icon.className = isKnown ? "fa-solid fa-user-check" : (isUncertain ? "fa-solid fa-user-clock" : "fa-solid fa-user-secret");
      icon.setAttribute("aria-hidden", "true");
      // Log rows carry no photo URL, so fall back to the employee's enrolled photo.
      const photo = det.snapshot_url || (isKnown ? `/employee-photo/${encodeURIComponent(personId)}` : "");
      if (photo) {
        const img = document.createElement("img");
        img.src = photo;
        img.alt = `Detected face of ${personName}`;
        img.style.cssText = "width:100%;height:100%;object-fit:cover;border-radius:50%;";
        img.addEventListener("error", () => img.replaceWith(icon));
        avatarEl.replaceChildren(img);
      } else {
        avatarEl.replaceChildren(icon);
      }
    }

    const badge = document.getElementById("detectedStatusBadge");
    if (badge) {
      if (isKnown) {
        badge.className = "badge rounded-pill badge-soft-success";
        badge.textContent = "VERIFIED EMPLOYEE";
      } else if (isUncertain) {
        badge.className = "badge rounded-pill badge-soft-warning";
        badge.textContent = "LOW CONFIDENCE \u00b7 NEEDS REVIEW";
      } else {
        badge.className = "badge rounded-pill badge-soft-danger";
        badge.textContent = "UNKNOWN VISITOR";
      }
    }

    const backendBadge = document.getElementById("confidenceBackendBadge");
    if (backendBadge) {
      backendBadge.className = `badge rounded-pill backend-badge ${backendInfo.isFallback ? "badge-soft-warning" : "badge-soft-info"}`;
      backendBadge.textContent = backendInfo.label;
    }

    setText("confidenceScoreValue", `${pct}%`);
    const bar = document.getElementById("confidenceScoreBar");
    if (bar) {
      bar.style.width = `${pct}%`;
      bar.setAttribute("aria-valuenow", String(pct));
      bar.className = "progress-bar";
      if (isUncertain) bar.classList.add("bg-warning");
      else if (pct >= 80) bar.classList.add("bg-success");
      else if (pct >= 55) bar.classList.add("bg-warning");
      else bar.classList.add("bg-danger");
    }

    const tierEl = document.getElementById("confidenceTierLabel");
    if (tierEl) {
      tierEl.textContent = isUncertain
        ? "Low Confidence \u2014 Needs Review"
        : pct >= 80
          ? "High Match Confidence"
          : pct >= 55
            ? "Moderate Confidence"
            : "Below Match Threshold";
    }
  }

  function clearDetectedPersonPanel() {
    const setText = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };
    setText("detectedPersonName", "No Active Detection");
    setText("detectedPersonId", "---");
    setText("detectedPersonDept", "---");
    setText("detectedPersonPos", "---");
    setText("detectedPersonCamera", "---");
    setText("detectedPersonTime", "--:--:--");
    setText("detectedTrackId", "#-");
    setText("detectedEventDirection", "---");
    ["detectedCheckIn", "detectedDaysPresent", "detectedPhotoCount", "detectedConsent"].forEach((id) => setText(id, "---"));

    const avatarEl = document.getElementById("detectedPersonAvatar");
    if (avatarEl) {
      avatarEl.innerHTML = '<i class="fa-solid fa-user-check" aria-hidden="true"></i>';
    }
    const badge = document.getElementById("detectedStatusBadge");
    if (badge) {
      badge.className = "badge rounded-pill badge-soft-danger";
      badge.textContent = "AWAITING DETECTION";
    }
    setText("confidenceScoreValue", "0%");
    const bar = document.getElementById("confidenceScoreBar");
    if (bar) {
      bar.style.width = "0%";
      bar.setAttribute("aria-valuenow", "0");
      bar.className = "progress-bar bg-danger";
    }
    setText("confidenceTierLabel", "Awaiting Verified Match");
  }

  function buildDetectionSignature(det) {
    if (!det) return null;
    const pId = det.person_id || det.employee_id || "UNKNOWN";
    const pName = det.person_name || det.name || (pId !== "UNKNOWN" ? pId : "Unknown Person");
    const pType = String(det.person_type || (pId !== "UNKNOWN" ? "KNOWN" : "UNKNOWN")).toUpperCase();
    const track = det.track_id !== undefined && det.track_id !== null ? String(det.track_id) : "-";
    const conf = String(Math.max(0, Math.min(100, Math.round(Number(det.confidence || 0)))));
    const camLabel = det.camera_name || det.camera_id || "Main Camera";
    const sigParts = [pId, pName, pType, track, conf, camLabel];
    if (det.event_id !== undefined && det.event_id !== null) sigParts.push(String(det.event_id));
    if (det.detected_at) sigParts.push(String(det.detected_at));
    return sigParts.join("|");
  }

  let _lastSeenTopAlertId = null;

  function updateLiveSecurityAlertUI(alertCount, recentAlerts) {
    const count = Math.max(0, Number(alertCount || 0) || 0);
    const alerts = Array.isArray(recentAlerts) ? recentAlerts : [];

    const sidebarBadge = document.getElementById("sidebarAlertBadge");
    if (sidebarBadge) {
      sidebarBadge.textContent = String(count);
      sidebarBadge.classList.toggle("d-none", count <= 0);
    }

    const navBadge = document.getElementById("navbarAlertBadge");
    if (navBadge) {
      navBadge.textContent = String(count);
      navBadge.classList.toggle("d-none", count <= 0);
    }

    const activePill = document.getElementById("navbarAlertActivePill");
    if (activePill) {
      activePill.textContent = `${count} Active`;
    }

    const listEl = document.getElementById("navbarAlertDropdownList");
    if (listEl) {
      const alertsUrl = listEl.getAttribute("data-alerts-url") || "/security-alerts";
      listEl.innerHTML = "";
      if (alerts.length === 0) {
        const emptyDiv = document.createElement("div");
        emptyDiv.className = "text-center py-3 text-body-secondary small";
        const icon = document.createElement("i");
        icon.className = "fa-solid fa-shield-halved d-block mb-1 text-success";
        emptyDiv.append(icon, document.createTextNode("No active security incidents"));
        listEl.appendChild(emptyDiv);
      } else {
        alerts.forEach((item) => {
          const link = document.createElement("a");
          link.href = alertsUrl;
          link.className = "dropdown-item rounded-2 py-2 px-2";
          const head = document.createElement("div");
          head.className = "d-flex justify-content-between small fw-semibold";
          const typeSpan = document.createElement("span");
          typeSpan.className = "text-truncate";
          typeSpan.textContent = String(item.alert_type || "SECURITY ALERT").replace(/_/g, " ");
          const timeSpan = document.createElement("span");
          timeSpan.className = "text-body-secondary";
          timeSpan.textContent = String(item.time || "");
          head.append(typeSpan, timeSpan);
          const msgDiv = document.createElement("div");
          msgDiv.className = "small text-body-secondary text-truncate";
          msgDiv.textContent = String(item.message || "");
          link.append(head, msgDiv);
          listEl.appendChild(link);
        });
      }
    }

    const recBanner = document.getElementById("recognitionLiveAlertBanner");
    if (recBanner) {
      recBanner.classList.toggle("d-none", count <= 0);
      const titleEl = document.getElementById("recognitionLiveAlertTitle");
      const msgEl = document.getElementById("recognitionLiveAlertMsg");
      if (titleEl) titleEl.textContent = `${count} Active Security Alert(s):`;
      if (msgEl && alerts.length > 0) {
        msgEl.textContent = String(alerts[0].message || "Unrecognized or flagged activity requires operator review.");
      }
    }

    if (alerts.length > 0 && alerts[0].id !== undefined && alerts[0].id !== null) {
      const topId = Number(alerts[0].id);
      if (_lastSeenTopAlertId !== null && topId > _lastSeenTopAlertId) {
        showToast(
          `Security Alert: ${alerts[0].message || String(alerts[0].alert_type || "").replace(/_/g, " ")}`,
          "warning"
        );
      }
      _lastSeenTopAlertId = topId;
    }
  }

  function prependRecognitionLogRow(det) {
    const table = document.getElementById("recognitionLogTable");
    const tbody = table ? table.querySelector("tbody") : null;
    if (!table || !tbody || !det) return;

    const personId = det.person_id || det.employee_id || "UNKNOWN";
    const personName = det.person_name || det.name || (personId !== "UNKNOWN" ? personId : "Unknown Person");
    const rawType = det.person_type || (personId && personId !== "UNKNOWN" ? "KNOWN" : "UNKNOWN");
    const personType = String(rawType).toUpperCase();
    const isKnown = personType === "KNOWN";
    const isUncertain = personType === "UNCERTAIN";
    const dept = det.department || (isKnown ? "Unassigned" : "Visitor / N/A");
    const pos = det.position || (isKnown ? "Staff" : "Visitor");
    const camName = det.camera_name || det.camera_id || "Main Camera";
    const eventType = String(det.event_type || "ENTRY").toUpperCase();
    const pct = Math.max(0, Math.min(100, Math.round(Number(det.confidence || 0))));
    const trackId = det.track_id !== undefined && det.track_id !== null ? String(det.track_id) : "-";
    const dateStr = det.date || new Date().toISOString().slice(0, 10);
    const timeStr = det.time || new Date().toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
    const backendInfo = normalizeBackendInfo(det.backend || getDefaultRecognitionBackend());

    const tr = document.createElement("tr");
    tr.style.cursor = "pointer";
    tr.setAttribute("role", "button");
    tr.setAttribute("tabindex", "0");
    tr.setAttribute("aria-label", `Inspect detection ${personName} (${personType}, ${pct}% confidence)`);
    tr.setAttribute("data-filter-row", "");
    tr.setAttribute("data-recognition-row", "");
    tr.setAttribute("data-person-type", personType);
    tr.setAttribute("data-event-type", eventType);
    tr.setAttribute("data-person-name", personName);
    tr.setAttribute("data-person-id", personId);
    tr.setAttribute("data-department", dept);
    tr.setAttribute("data-position", pos);
    tr.setAttribute("data-confidence", String(pct));
    tr.setAttribute("data-backend", backendInfo.key);
    tr.setAttribute("data-camera-name", camName);
    tr.setAttribute("data-time", timeStr);
    tr.setAttribute("data-track-id", trackId);

    const tdTrack = document.createElement("td");
    tdTrack.className = "fw-semibold fw-semibold-num";
    tdTrack.textContent = `#${trackId}`;

    const tdPerson = document.createElement("td");
    const divName = document.createElement("div");
    divName.className = "fw-semibold";
    divName.textContent = personName;
    const divId = document.createElement("div");
    divId.className = "small text-body-secondary";
    divId.textContent = personId;
    tdPerson.append(divName, divId);

    const tdDept = document.createElement("td");
    tdDept.textContent = dept;

    const tdIdentity = document.createElement("td");
    const idBadge = document.createElement("span");
    if (isKnown) {
      idBadge.className = "badge rounded-pill badge-soft-success";
      idBadge.textContent = "KNOWN";
    } else if (isUncertain) {
      idBadge.className = "badge rounded-pill badge-soft-warning";
      idBadge.title = "Low Confidence / Needs Review";
      idBadge.textContent = "UNCERTAIN \u00b7 REVIEW";
    } else {
      idBadge.className = "badge rounded-pill badge-soft-danger";
      idBadge.textContent = "UNKNOWN";
    }
    tdIdentity.appendChild(idBadge);

    const tdEvent = document.createElement("td");
    const evBadge = document.createElement("span");
    evBadge.className = `badge rounded-pill ${eventType === "ENTRY" ? "badge-soft-info" : "badge-soft-secondary"}`;
    const evIcon = document.createElement("i");
    evIcon.className = `fa-solid ${eventType === "ENTRY" ? "fa-arrow-right-to-bracket" : "fa-arrow-right-from-bracket"} me-1`;
    evIcon.setAttribute("aria-hidden", "true");
    evBadge.append(evIcon, document.createTextNode(eventType));
    tdEvent.appendChild(evBadge);

    const tdConf = document.createElement("td");
    const confWrap = document.createElement("div");
    confWrap.className = "d-flex align-items-center gap-2";
    const progWrap = document.createElement("div");
    progWrap.className = "progress flex-grow-1";
    progWrap.style.height = "7px";
    const progBar = document.createElement("div");
    const barColor = isUncertain ? "bg-warning" : (pct >= 80 ? "bg-success" : (pct >= 55 ? "bg-warning" : "bg-danger"));
    progBar.className = `progress-bar ${barColor}`;
    progBar.style.width = `${pct}%`;
    progBar.setAttribute("role", "progressbar");
    progBar.setAttribute("aria-label", `Confidence ${pct}%`);
    progBar.setAttribute("aria-valuenow", String(pct));
    progBar.setAttribute("aria-valuemin", "0");
    progBar.setAttribute("aria-valuemax", "100");
    progWrap.appendChild(progBar);

    const pctSpan = document.createElement("span");
    pctSpan.className = "small fw-semibold fw-semibold-num";
    pctSpan.textContent = `${pct}%`;

    const bkBadge = document.createElement("span");
    bkBadge.className = `badge rounded-pill backend-badge ${backendInfo.isFallback ? "badge-soft-warning" : "badge-soft-info"}`;
    bkBadge.textContent = backendInfo.label;

    confWrap.append(progWrap, pctSpan, bkBadge);
    tdConf.appendChild(confWrap);

    const tdTime = document.createElement("td");
    tdTime.className = "small fw-semibold-num";
    tdTime.textContent = `${dateStr} \u00b7 ${timeStr}`;

    tr.append(tdTrack, tdPerson, tdDept, tdIdentity, tdEvent, tdConf, tdTime);

    const firstRow = tbody.querySelector("tr[data-recognition-row]");
    if (firstRow) {
      tbody.insertBefore(tr, firstRow);
    } else {
      const emptyRow = tbody.querySelector("tr[data-empty-row]");
      tbody.insertBefore(tr, emptyRow || null);
    }

    const allRows = tbody.querySelectorAll("tr[data-recognition-row]");
    for (let i = 200; i < allRows.length; i++) {
      allRows[i].remove();
    }

    if (typeof table._ahrApplyFilters === "function") {
      table._ahrApplyFilters();
    }
  }

  function initCameraAndRecognition() {
    const streamImg = document.getElementById("liveCameraStream");
    const webcamVideo = document.getElementById("browserWebcamVideo");
    const camPlaceholder = document.getElementById("cameraOfflinePlaceholder");
    const camSelector = document.getElementById("cameraSourceSelect");
    const toggleFeedBtn = document.getElementById("toggleCameraFeedBtn");
    const browserCamBtn = document.getElementById("useBrowserWebcamBtn");
    const snapshotBtn = document.getElementById("captureSnapshotBtn");
    const statusPill = document.getElementById("cameraFeedStatusPill");
    let localStream = null;
    let browserAnalyzeTimer = null;
    let feedPaused = toggleFeedBtn ? toggleFeedBtn.getAttribute("data-live-paused") === "1" : false;

    const stopBrowserAnalyzer = () => {
      if (browserAnalyzeTimer) {
        browserAnalyzeTimer.stop();
        browserAnalyzeTimer = null;
      }
    };

    const setStatusPill = (online, text) => {
      if (!statusPill) return;
      statusPill.innerHTML = `<span class="status-dot ${online ? "online" : "offline"}"></span><span>${text}</span>`;
    };

    const applyLiveFeedPausedUi = (paused) => {
      feedPaused = Boolean(paused);
      if (toggleFeedBtn) {
        toggleFeedBtn.setAttribute("data-live-paused", feedPaused ? "1" : "0");
        toggleFeedBtn.className = `btn btn-sm ${feedPaused ? "btn-success" : "btn-outline-danger"}`;
        toggleFeedBtn.innerHTML = feedPaused
          ? '<i class="fa-solid fa-play me-1"></i>Start Webcam'
          : '<i class="fa-solid fa-video-slash me-1"></i>Stop Webcam';
      }
      if (!streamImg) return;
      if (feedPaused) {
        if (!streamImg.getAttribute("data-paused-src") && streamImg.src) {
          streamImg.setAttribute("data-paused-src", streamImg.src);
        }
        streamImg.src = "";
        streamImg.classList.add("d-none");
        if (camPlaceholder && !localStream) camPlaceholder.classList.remove("d-none");
        if (!localStream) setStatusPill(false, "Webcam Stopped (Freed GPU/CPU)");
      } else {
        const base = streamImg.getAttribute("data-paused-src") || streamImg.getAttribute("data-stream-base");
        if (base && (!streamImg.src || streamImg.classList.contains("d-none"))) {
          const cleanBase = base.split("?")[0];
          const camVal = camSelector ? camSelector.value : "";
          const sep = "?";
          streamImg.src = camVal
            ? `${cleanBase}${sep}camera=${encodeURIComponent(camVal)}&t=${Date.now()}`
            : `${cleanBase}${sep}t=${Date.now()}`;
        }
        if (!localStream) {
          streamImg.classList.remove("d-none");
          if (camPlaceholder) camPlaceholder.classList.add("d-none");
          setStatusPill(true, "LIVE AI STREAM");
        }
      }
    };
    window.__ahrApplyLiveFeedPausedUi = applyLiveFeedPausedUi;
    if (feedPaused) applyLiveFeedPausedUi(true);

    if (streamImg) {
      streamImg.addEventListener("error", () => {
        if (!localStream && camPlaceholder) {
          streamImg.classList.add("d-none");
          camPlaceholder.classList.remove("d-none");
          setStatusPill(false, "Stream Standby / Awaiting Flask Feed");
        }
      });
      streamImg.addEventListener("load", () => {
        if (camPlaceholder) camPlaceholder.classList.add("d-none");
        streamImg.classList.remove("d-none");
        setStatusPill(true, "LIVE AI STREAM");
      });
    }

    if (camSelector && streamImg) {
      camSelector.addEventListener("change", () => {
        const baseSrc = streamImg.getAttribute("data-stream-base") || streamImg.src;
        const camIndex = camSelector.value;
        if (baseSrc) {
          const sep = baseSrc.includes("?") ? "&" : "?";
          streamImg.src = `${baseSrc.split("?")[0]}${sep}camera=${encodeURIComponent(camIndex)}&t=${Date.now()}`;
        }
        showToast(`Switched feed to Camera #${camIndex}`, "info");
      });
    }

    if (toggleFeedBtn && streamImg) {
      toggleFeedBtn.addEventListener("click", async () => {
        const targetPaused = !feedPaused;
        const canControl = toggleFeedBtn.getAttribute("data-can-control") === "1";
        if (!canControl) {
          applyLiveFeedPausedUi(targetPaused);
          return;
        }
        toggleFeedBtn.disabled = true;
        try {
          const endpoint = targetPaused ? "/api/cameras/stop-live" : "/api/cameras/start-live";
          const resp = await fetch(endpoint, {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-CSRFToken": getCsrfToken(),
            },
            body: JSON.stringify({}),
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) {
            throw new Error(data.error || "Unable to update webcam pipeline state.");
          }
          applyLiveFeedPausedUi(Boolean(data.live_feeds_paused));
          showToast(
            data.live_feeds_paused
              ? "Live webcam stopped — GPU/CPU freed for faster video processing."
              : "Live webcam feed resumed.",
            data.live_feeds_paused ? "info" : "success"
          );
        } catch (err) {
          showToast(err.message || "Failed toggling live webcam feed.", "danger");
        } finally {
          toggleFeedBtn.disabled = false;
        }
      });
    }

    if (browserCamBtn && webcamVideo) {
      browserCamBtn.addEventListener("click", async () => {
        if (localStream) {
          window.__ahrBrowserCamActive = false;
          stopBrowserAnalyzer();
          localStream.getTracks().forEach((t) => t.stop());
          localStream = null;
          webcamVideo.classList.add("d-none");
          if (streamImg) streamImg.classList.remove("d-none");
          browserCamBtn.innerHTML = '<i class="fa-solid fa-camera me-1"></i>Browser Cam';
          setStatusPill(true, "Flask Stream Mode");
          return;
        }
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          showToast("Browser webcam API unavailable in this context.", "warning");
          return;
        }
        try {
          localStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
          window.__ahrBrowserCamActive = true;
          webcamVideo.srcObject = localStream;
          webcamVideo.classList.remove("d-none");
          if (streamImg) streamImg.classList.add("d-none");
          if (camPlaceholder) camPlaceholder.classList.add("d-none");
          browserCamBtn.innerHTML = '<i class="fa-solid fa-stop me-1"></i>Stop Cam';
          if (isCloudDashboardOnly()) {
            setStatusPill(true, "Browser Cam (Preview Only)");
            showToast("Browser camera active (preview only in Cloud Dashboard mode).", "info");
          } else {
            setStatusPill(true, "Browser Cam + AI Analysis");
            showToast("Local browser camera connected with live AI frame analysis.", "success");
            const sendCanvas = document.createElement("canvas");
            let analyzeInFlight = false;
            browserAnalyzeTimer = pollWithBackoff(
              async () => {
                if (!localStream || webcamVideo.readyState < 2 || analyzeInFlight) return;
                analyzeInFlight = true;
                try {
                  sendCanvas.width = webcamVideo.videoWidth || 640;
                  sendCanvas.height = webcamVideo.videoHeight || 480;
                  sendCanvas.getContext("2d").drawImage(webcamVideo, 0, 0, sendCanvas.width, sendCanvas.height);
                  const blob = await new Promise((res) => sendCanvas.toBlob(res, "image/jpeg", 0.8));
                  if (!blob) return;
                  const fd = new FormData();
                  fd.append("frame", blob, "browser_frame.jpg");
                  const resp = await fetch("/api/recognition/analyze-frame", {
                    method: "POST",
                    headers: { "X-CSRFToken": getCsrfToken() },
                    body: fd,
                  });
                  if (!resp.ok) {
                    throw new Error(`Analyze frame failed (${resp.status})`);
                  }
                  const data = await resp.json();
                  if (data.active_alert_count !== undefined) {
                    updateLiveSecurityAlertUI(data.active_alert_count, data.recent_alerts);
                  }
                  if (data.latest_detection) {
                    window.__ahrPanelPinnedFromLog = false;
                    updateDetectedPersonPanel(data.latest_detection);
                    const sig = buildDetectionSignature(data.latest_detection);
                    if (sig && sig !== window.__ahrLastDetectionSig) {
                      prependRecognitionLogRow(data.latest_detection);
                      window.__ahrLastDetectionSig = sig;
                    }
                  }
                } finally {
                  analyzeInFlight = false;
                }
              },
              600,
              {
                immediate: false,
                pauseWhenHidden: true,
                maxBackoffFactor: 4,
              }
            );
          }
        } catch (err) {
          showToast("Unable to access webcam: " + err.message, "danger");
        }
      });
    }

    if (snapshotBtn) {
      snapshotBtn.addEventListener("click", () => {
        const canvas = document.createElement("canvas");
        const activeVideo =
          webcamVideo && !webcamVideo.classList.contains("d-none") ? webcamVideo : null;
        const activeImg =
          streamImg && !streamImg.classList.contains("d-none") && streamImg.naturalWidth > 0
            ? streamImg
            : null;
        const source = activeVideo || activeImg;
        if (!source) {
          showToast("No active video frame available for snapshot.", "warning");
          return;
        }
        canvas.width = activeVideo ? activeVideo.videoWidth || 1040 : activeImg.naturalWidth;
        canvas.height = activeVideo ? activeVideo.videoHeight || 560 : activeImg.naturalHeight;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
        const link = document.createElement("a");
        link.href = canvas.toDataURL("image/png");
        link.download = `recognition_snapshot_${Date.now()}.png`;
        link.click();
        showToast("Snapshot captured and downloaded.", "success");
      });
    }

    // Recognition Log Row Selection -> Updates Detected Person Panel (delegated for live rows)
    const recTable = document.getElementById("recognitionLogTable");
    const recTbody = recTable ? recTable.querySelector("tbody") : null;
    const selectRecognitionRow = (row) => {
      if (!row || !recTbody) return;
      window.__ahrPanelPinnedFromLog = true;
      recTbody.querySelectorAll("tr[data-recognition-row]").forEach((r) => r.classList.remove("table-active"));
      row.classList.add("table-active");
      updateDetectedPersonPanel({
        person_name: row.getAttribute("data-person-name") || "Unknown Person",
        person_id: row.getAttribute("data-person-id") || "UNKNOWN",
        department: row.getAttribute("data-department") || "Unassigned",
        position: row.getAttribute("data-position") || "Visitor / Unregistered",
        person_type: row.getAttribute("data-person-type") || "UNKNOWN",
        event_type: row.getAttribute("data-event-type") || "ENTRY",
        confidence: parseFloat(row.getAttribute("data-confidence") || "0"),
        backend: row.getAttribute("data-backend") || getDefaultRecognitionBackend(),
        camera_name: row.getAttribute("data-camera-name") || "Main Camera",
        time: row.getAttribute("data-time") || "--:--:--",
        track_id: row.getAttribute("data-track-id") || "-",
      });
    };
    if (recTbody) {
      recTbody.addEventListener("click", (e) => {
        const row = e.target.closest("tr[data-recognition-row]");
        if (row) selectRecognitionRow(row);
      });
      recTbody.addEventListener("keydown", (e) => {
        if (e.key !== "Enter" && e.key !== " ") return;
        const row = e.target.closest("tr[data-recognition-row]");
        if (row) {
          e.preventDefault();
          selectRecognitionRow(row);
        }
      });
    }
  }

  /* ------------------------------------------------------------------------
     9. Security Alerts Actions & Snapshot Modal
     ------------------------------------------------------------------------ */
  function initSecurityAlerts() {
    const snapModal = document.getElementById("alertSnapshotModal");
    if (snapModal) {
      snapModal.addEventListener("show.bs.modal", (event) => {
        const trigger = event.relatedTarget;
        if (!trigger) return;
        const imgUrl = trigger.getAttribute("data-snapshot-url") || "";
        const title = trigger.getAttribute("data-snapshot-title") || "Security Snapshot";
        const meta = trigger.getAttribute("data-snapshot-meta") || "";

        const titleEl = document.getElementById("alertSnapshotTitle");
        const metaEl = document.getElementById("alertSnapshotMeta");
        const imgEl = document.getElementById("alertSnapshotImage");

        if (titleEl) titleEl.textContent = title;
        if (metaEl) metaEl.textContent = meta;
        if (imgEl) {
          imgEl.src = imgUrl;
          imgEl.style.transform = "";
          imgEl.style.cursor = "zoom-in";
        }
      });
      const imgEl = document.getElementById("alertSnapshotImage");
      if (imgEl) {
        imgEl.addEventListener("click", () => {
          const zoomed = imgEl.style.transform === "scale(1.8)";
          imgEl.style.transform = zoomed ? "" : "scale(1.8)";
          imgEl.style.cursor = zoomed ? "zoom-in" : "zoom-out";
        });
      }
    }

    const hideResolvedCheck = document.getElementById("hideResolvedAlertsToggle");
    const alertsTable = document.getElementById("securityAlertsTable");
    const syncActiveOnlyFilter = () => {
      if (hideResolvedCheck) {
        hideResolvedCheck.dispatchEvent(new Event("change"));
      }
    };

    const applyRowAlertStatus = (row, action, newStatus) => {
      if (!row) return;
      row.setAttribute("data-status", newStatus);
      const statusCell = row.querySelector("[data-alert-status-badge]");
      if (statusCell) {
        statusCell.className =
          action === "acknowledge"
            ? "badge rounded-pill badge-soft-success"
            : "badge rounded-pill badge-soft-secondary";
        statusCell.textContent = newStatus;
      }
      row
        .querySelectorAll('[data-alert-action], [data-bs-target="#enrollSnapshotModal"]')
        .forEach((b) => {
          b.disabled = true;
        });
      syncActiveOnlyFilter();
      showToast(`Alert marked as ${newStatus}.`, action === "acknowledge" ? "success" : "secondary");
    };

    const postAlertStateChange = async (url, row, action) => {
      if (url && !url.startsWith("#")) {
        try {
          const resp = await fetch(url, {
            method: "POST",
            headers: {
              "X-Requested-With": "XMLHttpRequest",
              "X-CSRFToken": getCsrfToken(),
            },
          });
          if (!resp.ok) throw new Error("Request failed");
        } catch (err) {
          showToast("Failed to update alert on server.", "danger");
          return false;
        }
      }
      const newStatus = action === "acknowledge" ? "ACKNOWLEDGED" : "DISMISSED";
      applyRowAlertStatus(row, action, newStatus);
      return true;
    };

    const enrollSnapModal = document.getElementById("enrollSnapshotModal");
    if (enrollSnapModal) {
      const form = document.getElementById("enrollSnapshotForm");
      const img = document.getElementById("enrollSnapshotPreview");
      const missingBox = document.getElementById("enrollSnapshotMissing");
      const titleEl = document.getElementById("enrollSnapshotModalTitle");
      const metaEl = document.getElementById("enrollSnapshotMeta");
      const modeInput = document.getElementById("enrollAssignModeInput");
      const modeExisting = document.getElementById("enrollModeExisting");
      const modeNew = document.getElementById("enrollModeNew");
      const existingWrap = document.getElementById("enrollExistingFields");
      const newWrap = document.getElementById("enrollNewFields");
      const existingSel = document.getElementById("enrollExistingEmpSelect");
      const snapNameInput = document.getElementById("enrollSnapName");
      const ackOnlyBtn = document.getElementById("enrollAcknowledgeOnlyBtn");

      let activeAlertRow = null;
      let currentAckUrl = "";

      const syncAssignMode = (mode) => {
        const chosen = mode === "existing" && modeExisting && !modeExisting.disabled ? "existing" : "new";
        if (modeInput) modeInput.value = chosen;
        if (existingWrap) existingWrap.classList.toggle("d-none", chosen !== "existing");
        if (newWrap) newWrap.classList.toggle("d-none", chosen !== "new");
        if (existingSel) {
          if (existingSel._empSearch) {
            existingSel._empSearch.setRequired(chosen === "existing");
          } else {
            existingSel.required = chosen === "existing";
          }
        }
        if (snapNameInput) snapNameInput.required = chosen === "new";
      };

      [modeExisting, modeNew].forEach((radio) => {
        if (!radio) return;
        radio.addEventListener("change", () => {
          if (radio.checked) syncAssignMode(radio.value);
        });
      });

      enrollSnapModal.addEventListener("show.bs.modal", (event) => {
        const trigger = event.relatedTarget;
        if (!trigger) return;
        const enrollUrl = trigger.getAttribute("data-enroll-url") || "";
        const ackUrl = trigger.getAttribute("data-acknowledge-url") || "";
        const snapUrl = trigger.getAttribute("data-snap-url") || "";
        const modalTitle = trigger.getAttribute("data-modal-title") || "Approve & Assign Person";
        const modalMeta =
          trigger.getAttribute("data-modal-meta") ||
          "Select who this person is to approve and update recognition.";

        activeAlertRow = trigger.closest("tr");
        currentAckUrl = ackUrl;

        if (form && enrollUrl) form.action = enrollUrl;
        if (titleEl) titleEl.textContent = modalTitle;
        if (metaEl) metaEl.textContent = modalMeta;

        if (img) {
          img.src = snapUrl;
          img.classList.toggle("d-none", !snapUrl);
        }
        if (missingBox) {
          missingBox.classList.toggle("d-none", Boolean(snapUrl));
        }
        if (ackOnlyBtn) {
          ackOnlyBtn.classList.toggle("d-none", !ackUrl || ackUrl === "#");
        }
        const suggestedEmpId = trigger.getAttribute("data-suggested-emp-id") || "";
        if (existingSel) {
          existingSel.value = suggestedEmpId;
          existingSel._empSearch?.sync();
        }
        if (snapNameInput) snapNameInput.value = "";

        const defaultMode = modeExisting && !modeExisting.disabled ? "existing" : "new";
        if (modeExisting) modeExisting.checked = defaultMode === "existing";
        if (modeNew) modeNew.checked = defaultMode === "new";
        syncAssignMode(defaultMode);
      });

      if (ackOnlyBtn) {
        ackOnlyBtn.addEventListener("click", async () => {
          if (!currentAckUrl) return;
          ackOnlyBtn.disabled = true;
          const ok = await postAlertStateChange(currentAckUrl, activeAlertRow, "acknowledge");
          ackOnlyBtn.disabled = false;
          if (ok) {
            const modalInst = bootstrap.Modal.getInstance(enrollSnapModal);
            if (modalInst) modalInst.hide();
          }
        });
      }
    }

    document.querySelectorAll("[data-alert-action]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const action = btn.getAttribute("data-alert-action");
        const url = btn.getAttribute("data-action-url");
        const row = btn.closest("tr");
        await postAlertStateChange(url, row, action);
      });
    });

    // Grouped Unknown-Person Clusters: Multi-Image Viewer + Wrong-Image Delete + Bulk Approve
    const clustersScript = document.getElementById("alertClustersData");
    const clusterModalEl = document.getElementById("clusterReviewModal");
    let clustersList = [];
    if (clustersScript) {
      try {
        clustersList = JSON.parse(clustersScript.textContent || "[]");
      } catch (_) {
        clustersList = [];
      }
    }

    if (clusterModalEl && Array.isArray(clustersList)) {
      const clusterMap = new Map(clustersList.map((c) => [c.cluster_id, c]));
      const mainImg = document.getElementById("clusterViewerMainImg");
      const counterEl = document.getElementById("clusterViewerCounter");
      const imgMetaEl = document.getElementById("clusterViewerImgMeta");
      const galleryGrid = document.getElementById("clusterGalleryGrid");
      const keptCountEl = document.getElementById("clusterKeptCount");
      const prevBtn = document.getElementById("clusterPrevImgBtn");
      const nextBtn = document.getElementById("clusterNextImgBtn");
      const zoomBtn = document.getElementById("clusterZoomBtn");
      const removeCurBtn = document.getElementById("clusterRemoveCurrentBtn");
      const selectAllBtn = document.getElementById("clusterSelectAllBtn");
      const bulkForm = document.getElementById("clusterBulkAssignForm");
      const bulkSubmitBtn = document.getElementById("clusterBulkSubmitBtn");
      const modeExisting = document.getElementById("clusterModeExisting");
      const modeNew = document.getElementById("clusterModeNew");
      const existingWrap = document.getElementById("clusterExistingFields");
      const newWrap = document.getElementById("clusterNewFields");
      const existingSel = document.getElementById("clusterExistingEmpSelect");
      const newNameInput = document.getElementById("clusterNewName");
      const suggBanner = document.getElementById("clusterSuggestionBanner");

      let activeCluster = null;
      let activeIndex = 0;
      const keptIds = new Set();

      const syncBulkMode = (mode) => {
        const chosen = mode === "existing" && modeExisting && !modeExisting.disabled ? "existing" : "new";
        if (existingWrap) existingWrap.classList.toggle("d-none", chosen !== "existing");
        if (newWrap) newWrap.classList.toggle("d-none", chosen !== "new");
        if (existingSel) {
          if (existingSel._empSearch) {
            existingSel._empSearch.setRequired(chosen === "existing");
          } else {
            existingSel.required = chosen === "existing";
          }
        }
        if (newNameInput) newNameInput.required = chosen === "new";
      };

      [modeExisting, modeNew].forEach((r) => {
        if (r) r.addEventListener("change", () => r.checked && syncBulkMode(r.value));
      });

      const updateKeptCounters = () => {
        const photoCount = activeCluster ? activeCluster.captures.filter((it) => keptIds.has(it.alert_id)).length : 0;
        if (keptCountEl) keptCountEl.textContent = String(photoCount);
        // Looked up each time: the submit button's markup is rebuilt after a failed request.
        const submitCountEl = document.getElementById("clusterSubmitCount");
        if (submitCountEl) submitCountEl.textContent = String(photoCount);
        if (bulkSubmitBtn) bulkSubmitBtn.disabled = keptIds.size === 0;
      };

      const setMainZoom = (zoomed) => {
        if (!mainImg) return;
        mainImg.classList.toggle("is-zoomed", Boolean(zoomed));
        if (zoomBtn) {
          zoomBtn.innerHTML = zoomed
            ? '<i class="fa-solid fa-magnifying-glass-minus me-1"></i>Reset'
            : '<i class="fa-solid fa-magnifying-glass-plus me-1"></i>Zoom';
        }
      };

      const renderViewerItem = () => {
        if (!activeCluster || !activeCluster.captures.length) return;
        activeIndex = Math.max(0, Math.min(activeIndex, activeCluster.captures.length - 1));
        const item = activeCluster.captures[activeIndex];
        if (mainImg) {
          mainImg.src = item.snapshot_url;
          setMainZoom(false);
        }
        if (counterEl) counterEl.textContent = `${activeIndex + 1} / ${activeCluster.captures.length}`;
        if (imgMetaEl) {
          imgMetaEl.textContent = `Alert #${item.alert_id} · Track #${item.track_id ?? "-"} · ${item.camera_name} · ${item.date} ${item.time}`;
        }
        if (galleryGrid) {
          galleryGrid.querySelectorAll("[data-thumb-idx]").forEach((card) => {
            const idx = parseInt(card.getAttribute("data-thumb-idx") || "0", 10);
            card.classList.toggle("is-active", idx === activeIndex);
          });
        }
      };

      // Card thumbnails and counts are server-rendered, so reload once review ends if anything was deleted.
      let photosRemoved = false;
      clusterModalEl.addEventListener("hidden.bs.modal", () => {
        if (photosRemoved) window.location.reload();
      });

      const removePhotoFromCluster = async (photo) => {
        if (!activeCluster) return;
        const alertId = photo.alert_id;
        const extraFile = photo.extraFile || "";
        const warning = extraFile
          ? "Delete this photo? This cannot be undone."
          : "Delete this photo? Its alert and other angles are dismissed and this cannot be undone.";
        if (!window.confirm(warning)) return;
        try {
          const resp = await fetch("/security-alerts/snapshot/remove", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-CSRFToken": getCsrfToken(),
            },
            body: JSON.stringify({ alert_id: alertId, extra_file: extraFile }),
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) throw new Error(data.error || "Unable to remove image.");

          photosRemoved = true;
          const gone = (it) => it.alert_id === alertId && (!extraFile || it.extraFile === extraFile);
          clusterMap.forEach((c) => {
            c.captures = c.captures.filter((it) => !gone(it));
          });
          activeCluster.captures = activeCluster.captures.filter((it) => !gone(it));
          if (!extraFile) keptIds.delete(alertId);

          // Update alert history row if rendered
          if (alertsTable && !extraFile) {
            const row = alertsTable.querySelector(`tr[data-alert-id="${alertId}"]`);
            if (row) applyRowAlertStatus(row, "dismiss", "DISMISSED");
          }

          // Update card count badge
          const cardBadge = document.querySelector(`[data-cluster-count="${activeCluster.cluster_id}"]`);
          if (cardBadge) {
            const c = activeCluster.captures.length;
            cardBadge.textContent = `${c} photo${c === 1 ? "" : "s"}`;
          }

          if (activeCluster.captures.length === 0) {
            const cardCol = document.querySelector(`[data-cluster-card="${activeCluster.cluster_id}"]`);
            if (cardCol) cardCol.remove();
            const inst = bootstrap.Modal.getInstance(clusterModalEl);
            if (inst) inst.hide();
            showToast("All photos removed from this group.", "info");
            return;
          }

          renderGalleryGrid();
          renderViewerItem();
          updateKeptCounters();
          showToast(extraFile ? "Photo deleted." : "Photo removed from group and dismissed.", "info");
        } catch (err) {
          showToast(err.message || "Failed to remove photo.", "danger");
        }
      };

      const renderGalleryGrid = () => {
        if (!galleryGrid || !activeCluster) return;
        galleryGrid.setAttribute("role", "list");
        galleryGrid.setAttribute("aria-label", "Cluster snapshot thumbnails");
        galleryGrid.innerHTML = "";
        activeCluster.captures.forEach((item, idx) => {
          const isKept = keptIds.has(item.alert_id);
          const card = document.createElement("div");
          card.className = `cluster-thumb-card ${idx === activeIndex ? "is-active" : ""} ${isKept ? "" : "is-skipped"}`;
          card.setAttribute("data-thumb-idx", String(idx));
          card.setAttribute("role", "listitem");

          const thumbImg = document.createElement("img");
          thumbImg.src = item.snapshot_url;
          thumbImg.alt = `Alert #${item.alert_id} snapshot`;
          thumbImg.setAttribute("role", "button");
          thumbImg.setAttribute("tabindex", "0");
          thumbImg.setAttribute("aria-label", `View Alert #${item.alert_id} snapshot (${item.time || ""})`);

          const cbWrap = document.createElement("div");
          cbWrap.className = "position-absolute top-0 start-0 p-1";
          const cb = document.createElement("input");
          cb.type = "checkbox";
          cb.className = "form-check-input shadow-sm";
          cb.setAttribute("data-keep-id", String(item.alert_id));
          cb.checked = isKept;
          cb.title = "Include photo in assignment";
          cb.setAttribute("aria-label", `Include Alert #${item.alert_id} photo in assignment`);
          cbWrap.appendChild(cb);

          const delBtn = document.createElement("button");
          delBtn.type = "button";
          delBtn.className = "btn btn-danger btn-xs position-absolute top-0 end-0 m-1 py-0 px-1";
          delBtn.setAttribute("data-del-id", String(item.alert_id));
          delBtn.title = "Delete photo";
          delBtn.setAttribute("aria-label", `Delete photo for Alert #${item.alert_id}`);
          delBtn.style.fontSize = "0.7rem";
          delBtn.innerHTML = '<i class="fa-solid fa-trash-can" aria-hidden="true"></i>';

          const caption = document.createElement("div");
          caption.className = "bg-dark bg-opacity-75 text-light px-1 text-truncate";
          caption.style.fontSize = "0.65rem";
          caption.textContent = `#${item.alert_id} \u00b7 ${item.time}`;

          card.append(thumbImg, cbWrap, delBtn, caption);

          const openThumb = () => {
            activeIndex = idx;
            renderViewerItem();
          };
          thumbImg.addEventListener("click", openThumb);
          thumbImg.addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              openThumb();
            }
          });
          cb.addEventListener("change", () => {
            if (cb.checked) keptIds.add(item.alert_id);
            else keptIds.delete(item.alert_id);
            // The box includes the whole alert, so its other angles follow.
            renderGalleryGrid();
            updateKeptCounters();
          });
          delBtn.addEventListener("click", () => removePhotoFromCluster(item));
          galleryGrid.appendChild(card);
        });
      };

      if (mainImg) {
        mainImg.addEventListener("click", () => {
          setMainZoom(!mainImg.classList.contains("is-zoomed"));
        });
      }
      if (zoomBtn && mainImg) {
        zoomBtn.addEventListener("click", () => {
          setMainZoom(!mainImg.classList.contains("is-zoomed"));
        });
      }
      if (prevBtn) {
        prevBtn.addEventListener("click", () => {
          if (!activeCluster || !activeCluster.captures.length) return;
          activeIndex = (activeIndex - 1 + activeCluster.captures.length) % activeCluster.captures.length;
          renderViewerItem();
        });
      }
      if (nextBtn) {
        nextBtn.addEventListener("click", () => {
          if (!activeCluster || !activeCluster.captures.length) return;
          activeIndex = (activeIndex + 1) % activeCluster.captures.length;
          renderViewerItem();
        });
      }
      if (removeCurBtn) {
        removeCurBtn.addEventListener("click", () => {
          if (!activeCluster || !activeCluster.captures.length) return;
          const cur = activeCluster.captures[activeIndex];
          if (cur) removePhotoFromCluster(cur);
        });
      }
      if (selectAllBtn) {
        selectAllBtn.addEventListener("click", () => {
          if (!activeCluster) return;
          activeCluster.captures.forEach((it) => keptIds.add(it.alert_id));
          renderGalleryGrid();
          updateKeptCounters();
        });
      }

      const selectNoneBtn = document.getElementById("clusterSelectNoneBtn");
      if (selectNoneBtn) {
        selectNoneBtn.addEventListener("click", () => {
          keptIds.clear();
          renderGalleryGrid();
          updateKeptCounters();
        });
      }

      document.addEventListener("keydown", (e) => {
        if (!clusterModalEl.classList.contains("show")) return;
        if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
        if (e.key === "ArrowLeft" && prevBtn) prevBtn.click();
        else if (e.key === "ArrowRight" && nextBtn) nextBtn.click();
      });

      const openReview = (grp, startIdx) => {
        if (!grp || !grp.captures.length) return;
        activeCluster = grp;
        activeIndex = startIdx;
        // Each alert can carry extra angles of the same visitor: show every one as its own photo.
        grp.captures = grp.captures.flatMap((it) => {
          const extras = (it.extras || []).map((x) => ({ ...it, extras: [], extraFile: x.file, snapshot_url: x.url }));
          return [{ ...it, extras: [] }, ...extras];
        });
        keptIds.clear();
        grp.captures.forEach((it) => keptIds.add(it.alert_id));

        const hasExisting = Boolean(modeExisting && !modeExisting.disabled);
        const suggestedId = grp.suggestion?.employee_id || "";
        if (suggBanner) {
          suggBanner.textContent = suggestedId
            ? `AI Suggestion: ${grp.suggestion.name} (${grp.suggestion.score_pct || 0}% match)`
            : "";
          suggBanner.classList.toggle("d-none", !suggestedId);
        }
        const mode = hasExisting ? "existing" : "new";
        if (modeExisting) modeExisting.checked = mode === "existing";
        if (modeNew) modeNew.checked = mode === "new";
        syncBulkMode(mode);
        if (existingSel) {
          existingSel.value = hasExisting ? suggestedId : "";
          existingSel._empSearch?.sync();
        }

        renderGalleryGrid();
        renderViewerItem();
        updateKeptCounters();
        bootstrap.Modal.getOrCreateInstance(clusterModalEl).show();
      };

      document.querySelectorAll("[data-open-cluster]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const startIdx = parseInt(btn.getAttribute("data-start-index") || "0", 10) || 0;
          openReview(clusterMap.get(btn.getAttribute("data-open-cluster")), startIdx);
        });
      });

      const dismissGroups = async (groups, btn) => {
        const ids = [...new Set(groups.flatMap((g) => g.captures.map((it) => it.alert_id)))];
        if (!ids.length) return;
        const what = groups.length === 1 ? groups[0].label : `${groups.length} groups`;
        if (!window.confirm(`Dismiss ${ids.length} alert(s) in ${what}?`)) return;
        btn.disabled = true;
        try {
          const resp = await fetch("/security-alerts/bulk-dismiss", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-CSRFToken": getCsrfToken(),
            },
            body: JSON.stringify({ alert_ids: ids }),
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) throw new Error("Dismiss failed.");
          showToast(`Dismissed ${data.dismissed_count} alert(s).`, "info");
          setTimeout(() => window.location.reload(), 600);
        } catch (err) {
          showToast(err.message || "Error dismissing group.", "danger");
          btn.disabled = false;
        }
      };

      document.querySelectorAll("[data-cluster-dismiss]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const grp = clusterMap.get(btn.getAttribute("data-cluster-dismiss"));
          if (grp) dismissGroups([grp], btn);
        });
      });

      // Multi-group selection: merge or dismiss several groups in one step.
      const groupBoxes = Array.from(document.querySelectorAll("[data-cluster-select]"));
      const allGroupsBox = document.getElementById("clusterSelectAllGroups");
      const assignSelectedBtn = document.getElementById("clusterAssignSelectedBtn");
      const dismissSelectedBtn = document.getElementById("clusterDismissSelectedBtn");
      const selectedGroups = () =>
        groupBoxes
          .filter((box) => box.checked)
          .map((box) => clusterMap.get(box.getAttribute("data-cluster-select")))
          .filter((g) => g && g.captures.length);

      const syncGroupSelection = () => {
        const count = selectedGroups().length;
        const countEl = document.getElementById("clusterSelectedGroupCount");
        if (countEl) countEl.textContent = String(count);
        if (assignSelectedBtn) assignSelectedBtn.disabled = count === 0;
        if (dismissSelectedBtn) dismissSelectedBtn.disabled = count === 0;
        if (allGroupsBox) {
          allGroupsBox.checked = count > 0 && count === groupBoxes.length;
          allGroupsBox.indeterminate = count > 0 && count < groupBoxes.length;
        }
      };

      groupBoxes.forEach((box) => box.addEventListener("change", syncGroupSelection));
      if (allGroupsBox) {
        allGroupsBox.addEventListener("change", () => {
          groupBoxes.forEach((box) => (box.checked = allGroupsBox.checked));
          syncGroupSelection();
        });
      }
      if (assignSelectedBtn) {
        assignSelectedBtn.addEventListener("click", () => {
          const groups = selectedGroups();
          if (!groups.length) return;
          // Pre-fill a suggestion only when every suggested group agrees on the same person.
          const hints = groups.map((g) => g.suggestion).filter(Boolean);
          const agreed = new Set(hints.map((h) => h.employee_id)).size === 1;
          openReview(
            {
              cluster_id: "selected",
              captures: groups.flatMap((g) => g.captures),
              suggestion: agreed ? hints[0] : null,
            },
            0
          );
        });
      }
      if (dismissSelectedBtn) {
        dismissSelectedBtn.addEventListener("click", () => dismissGroups(selectedGroups(), dismissSelectedBtn));
      }

      if (bulkForm) {
        bulkForm.addEventListener("submit", async (e) => {
          e.preventDefault();
          if (keptIds.size === 0) {
            showToast("Keep at least one image to approve and assign.", "warning");
            return;
          }
          const isExisting = modeExisting && modeExisting.checked && !modeExisting.disabled;
          if (isExisting && (!existingSel || !existingSel.value)) {
            showToast("Search and select an employee from the suggestions.", "warning");
            existingSel?._empSearch?.focus();
            return;
          }
          const payload = {
            alert_ids: Array.from(keptIds),
            assign_mode: isExisting ? "existing" : "new",
            existing_employee_id: existingSel ? existingSel.value : "",
            name: newNameInput ? newNameInput.value.trim() : "",
            employee_id: document.getElementById("clusterNewId")?.value || "",
            department: document.getElementById("clusterNewDept")?.value || "",
            position: document.getElementById("clusterNewPos")?.value || "",
          };

          if (bulkSubmitBtn) {
            bulkSubmitBtn.disabled = true;
            bulkSubmitBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span>Bulk Approving...';
          }
          try {
            const resp = await fetch("/security-alerts/bulk-approve-assign", {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "X-CSRFToken": getCsrfToken(),
              },
              body: JSON.stringify(payload),
            });
            const data = await resp.json();
            if (!resp.ok || !data.ok) throw new Error(data.error || "Bulk assignment failed.");
            showToast(data.message || "Bulk approved and assigned!", "success");
            photosRemoved = false;
            setTimeout(() => window.location.reload(), 700);
          } catch (err) {
            showToast(err.message || "Bulk assignment failed.", "danger");
            if (bulkSubmitBtn) {
              bulkSubmitBtn.disabled = false;
              bulkSubmitBtn.innerHTML = `<i class="fa-solid fa-check-double me-1"></i>Approve &amp; Assign (<span id="clusterSubmitCount">${keptIds.size}</span>)`;
            }
          }
        });
      }
    }

    // System / non-photo alert groups in Bulk View + multi-select bulk actions in List View
    const runBulkStatusAction = async (action, ids, triggerBtn) => {
      if (!ids || !ids.length) return;
      const isAck = action === "acknowledge";
      const verb = isAck ? "Acknowledge" : "Dismiss";
      if (!window.confirm(`${verb} ${ids.length} selected alert(s)?`)) return;
      if (triggerBtn) triggerBtn.disabled = true;
      try {
        const resp = await fetch(
          isAck ? "/security-alerts/bulk-acknowledge" : "/security-alerts/bulk-dismiss",
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-CSRFToken": getCsrfToken(),
            },
            body: JSON.stringify({ alert_ids: ids }),
          }
        );
        const data = await resp.json();
        if (!resp.ok || !data.ok) throw new Error(data.error || `${verb} failed.`);
        const count = isAck ? data.acknowledged_count : data.dismissed_count;
        showToast(`${verb}d ${count} alert(s).`, isAck ? "success" : "info");
        setTimeout(() => window.location.reload(), 500);
      } catch (err) {
        showToast(err.message || `Failed to ${verb.toLowerCase()} alerts.`, "danger");
        if (triggerBtn) triggerBtn.disabled = false;
      }
    };

    document.querySelectorAll("[data-sys-group-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const action = btn.getAttribute("data-sys-group-action") || "dismiss";
        const ids = (btn.getAttribute("data-sys-alert-ids") || "")
          .split(",")
          .map((s) => parseInt(s, 10))
          .filter((n) => !Number.isNaN(n));
        runBulkStatusAction(action, ids, btn);
      });
    });

    const listBoxes = Array.from(document.querySelectorAll("[data-list-alert-select]"));
    const listAllBox = document.getElementById("listSelectAllAlerts");
    const listAckBtn = document.getElementById("listAckSelectedBtn");
    const listDismissBtn = document.getElementById("listDismissSelectedBtn");
    const listCountEl = document.getElementById("listSelectedAlertCount");

    const getVisibleEnabledListBoxes = () =>
      listBoxes.filter((b) => {
        if (b.disabled) return false;
        const row = b.closest("tr");
        return !row || !row.classList.contains("d-none");
      });

    const syncListSelection = () => {
      const checked = listBoxes.filter((b) => b.checked && !b.disabled);
      if (listCountEl) listCountEl.textContent = String(checked.length);
      if (listAckBtn) listAckBtn.disabled = checked.length === 0;
      if (listDismissBtn) listDismissBtn.disabled = checked.length === 0;
      if (listAllBox) {
        const vis = getVisibleEnabledListBoxes();
        const visChecked = vis.filter((b) => b.checked).length;
        listAllBox.checked = vis.length > 0 && visChecked === vis.length;
        listAllBox.indeterminate = visChecked > 0 && visChecked < vis.length;
      }
    };

    listBoxes.forEach((b) => b.addEventListener("change", syncListSelection));
    if (listAllBox) {
      listAllBox.addEventListener("change", () => {
        getVisibleEnabledListBoxes().forEach((b) => {
          b.checked = listAllBox.checked;
        });
        syncListSelection();
      });
    }
    if (listAckBtn) {
      listAckBtn.addEventListener("click", () => {
        const ids = listBoxes
          .filter((b) => b.checked && !b.disabled)
          .map((b) => parseInt(b.getAttribute("data-list-alert-select") || "0", 10))
          .filter((n) => n > 0);
        runBulkStatusAction("acknowledge", ids, listAckBtn);
      });
    }
    if (listDismissBtn) {
      listDismissBtn.addEventListener("click", () => {
        const ids = listBoxes
          .filter((b) => b.checked && !b.disabled)
          .map((b) => parseInt(b.getAttribute("data-list-alert-select") || "0", 10))
          .filter((n) => n > 0);
        runBulkStatusAction("dismiss", ids, listDismissBtn);
      });
    }
    if (hideResolvedCheck) {
      hideResolvedCheck.addEventListener("change", syncListSelection);
    }
    syncListSelection();
  }

  /* ------------------------------------------------------------------------
     10. Occupancy Monitoring Chart.js Integration
     ------------------------------------------------------------------------ */
  let occupancyChartInstance = null;

  function renderOccupancyChart() {
    const canvas = document.getElementById("occupancyHourlyChart");
    if (!canvas || typeof Chart === "undefined") return;

    const isDark = document.documentElement.getAttribute("data-bs-theme") === "dark";
    const gridColor = isDark ? "rgba(148, 163, 184, 0.14)" : "rgba(15, 23, 42, 0.08)";
    const textColor = isDark ? "#cbd5e1" : "#475569";

    let labels = ["08:00", "09:00", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00", "16:00", "17:00"];
    let entries = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let exits = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let occupancy = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

    try {
      if (canvas.dataset.labels) labels = JSON.parse(canvas.dataset.labels);
      if (canvas.dataset.entries) entries = JSON.parse(canvas.dataset.entries);
      if (canvas.dataset.exits) exits = JSON.parse(canvas.dataset.exits);
      if (canvas.dataset.occupancy) occupancy = JSON.parse(canvas.dataset.occupancy);
    } catch (_) {
      /* keep safe defaults */
    }

    if (occupancyChartInstance) {
      occupancyChartInstance.destroy();
    }

    occupancyChartInstance = new Chart(canvas, {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Occupancy Inside",
            data: occupancy,
            borderColor: "#2563eb",
            backgroundColor: "rgba(37, 99, 235, 0.14)",
            fill: true,
            tension: 0.35,
            borderWidth: 2.5,
          },
          {
            label: "Entries",
            data: entries,
            borderColor: "#10b981",
            backgroundColor: "transparent",
            tension: 0.35,
            borderWidth: 2,
          },
          {
            label: "Exits",
            data: exits,
            borderColor: "#ef4444",
            backgroundColor: "transparent",
            borderDash: [5, 4],
            tension: 0.35,
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: {
            labels: { color: textColor, usePointStyle: true, boxWidth: 8 },
          },
        },
        scales: {
          x: {
            grid: { color: gridColor },
            ticks: { color: textColor },
          },
          y: {
            beginAtZero: true,
            grid: { color: gridColor },
            ticks: { color: textColor, precision: 0 },
          },
        },
      },
    });
  }

  /* ------------------------------------------------------------------------
     11. Automatic Face Capture & End-of-Capture Naming Modal
     ------------------------------------------------------------------------ */
  function initAutoFaceCapture() {
    const modalEl = document.getElementById("autoCaptureModal");
    if (!modalEl) return;

    const step1El = document.getElementById("autoCaptureStep1");
    const step2El = document.getElementById("autoCaptureStep2");
    const sourceSel = document.getElementById("autoCaptureSourceSelect");
    const targetSel = document.getElementById("autoCaptureTargetCount");
    const startBtn = document.getElementById("startAutoCaptureBtn");
    const stopBtn = document.getElementById("stopAutoCaptureBtn");
    const serverImg = document.getElementById("autoCaptureServerPreview");
    const browserVid = document.getElementById("autoCaptureBrowserVideo");
    const statusBadge = document.getElementById("autoCaptureStatusBadge");
    const counterBadge = document.getElementById("autoCaptureCounterBadge");
    const progressBar = document.getElementById("autoCaptureProgressBar");
    const feedbackEl = document.getElementById("autoCaptureFeedback");
    const thumbGrid = document.getElementById("autoCaptureThumbGrid");
    const nextStepBtn = document.getElementById("autoCaptureNextStepBtn");
    const backBtn = document.getElementById("autoCaptureBackBtn");
    const saveBtn = document.getElementById("autoCaptureSaveBtn");
    const finalCountEl = document.getElementById("autoCaptureFinalCount");
    const modeSel = document.getElementById("autoEnrollModeSelect");
    const newWrap = document.getElementById("autoEnrollNewWrap");
    const existingWrap = document.getElementById("autoEnrollExistingWrap");
    const nameInput = document.getElementById("autoEnrollName");

    let captureSessionId = "";
    let captureCount = 0;
    let captureTimer = null;
    let browserStream = null;

    const setStatus = (online, text) => {
      if (statusBadge) {
        statusBadge.innerHTML = `<span class="status-dot ${online ? "online" : "offline"}"></span><span>${text}</span>`;
      }
    };

    const updateProgress = (count, target) => {
      captureCount = count;
      const pct = Math.min(100, Math.round((count / Math.max(1, target)) * 100));
      if (counterBadge) counterBadge.textContent = `${count} / ${target} captured`;
      if (progressBar) progressBar.style.width = `${pct}%`;
      if (finalCountEl) finalCountEl.textContent = String(count);
      if (nextStepBtn && step1El && !step1El.classList.contains("d-none")) {
        nextStepBtn.classList.toggle("d-none", count < 1);
      }
    };

    const stopCaptureLoop = () => {
      if (captureTimer) {
        captureTimer.stop();
        captureTimer = null;
      }
      if (startBtn) startBtn.classList.remove("d-none");
      if (stopBtn) stopBtn.classList.add("d-none");
    };

    const stopBrowserCam = () => {
      if (browserStream) {
        browserStream.getTracks().forEach((t) => t.stop());
        browserStream = null;
      }
      if (browserVid) {
        browserVid.srcObject = null;
        browserVid.classList.add("d-none");
      }
    };

    const showStep1 = () => {
      step1El.classList.remove("d-none");
      step2El.classList.add("d-none");
      backBtn.classList.add("d-none");
      saveBtn.classList.add("d-none");
      nextStepBtn.classList.toggle("d-none", captureCount < 1);
    };

    const showStep2 = () => {
      stopCaptureLoop();
      step1El.classList.add("d-none");
      step2El.classList.remove("d-none");
      nextStepBtn.classList.add("d-none");
      backBtn.classList.remove("d-none");
      saveBtn.classList.remove("d-none");
      if (nameInput && modeSel && modeSel.value === "new") {
        setTimeout(() => nameInput.focus(), 120);
      }
    };

    const parseSourceMode = (rawVal) => {
      if (!rawVal || rawVal === "server") return { kind: "server", cameraId: null };
      if (rawVal === "browser") return { kind: "browser", cameraId: null };
      if (rawVal === "video_file") return { kind: "video_file", cameraId: null };
      if (rawVal.startsWith("server:")) {
        return { kind: "server", cameraId: rawVal.slice(7) || null };
      }
      return { kind: "server", cameraId: null };
    };

    const videoFileWrap = document.getElementById("autoCaptureVideoFileWrap");
    const videoFileInput = document.getElementById("autoCaptureVideoFileInput");

    const setupCameraSource = async () => {
      stopCaptureLoop();
      stopBrowserCam();
      const parsed = parseSourceMode(sourceSel ? sourceSel.value : "server");
      if (videoFileWrap) {
        videoFileWrap.classList.toggle("d-none", parsed.kind !== "video_file");
      }
      if (parsed.kind === "video_file") {
        if (browserVid) browserVid.classList.add("d-none");
        if (serverImg) {
          serverImg.src = "";
          serverImg.classList.add("d-none");
        }
        setStatus(true, "Pick Video & Click Start Capture");
        return true;
      } else if (parsed.kind === "browser") {
        if (serverImg) {
          serverImg.src = "";
          serverImg.classList.add("d-none");
        }
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          setStatus(false, "Browser webcam unavailable");
          return false;
        }
        try {
          browserStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
          browserVid.srcObject = browserStream;
          browserVid.classList.remove("d-none");
          setStatus(true, "Browser Webcam Ready");
          return true;
        } catch (err) {
          setStatus(false, "Webcam error: " + err.message);
          return false;
        }
      } else {
        if (browserVid) browserVid.classList.add("d-none");
        if (serverImg) {
          const base = serverImg.getAttribute("data-stream-url") || "/video_feed";
          const camParam = parsed.cameraId ? `camera=${encodeURIComponent(parsed.cameraId)}&` : "";
          serverImg.src = `${base.split("?")[0]}?${camParam}t=${Date.now()}`;
          serverImg.classList.remove("d-none");
        }
        setStatus(true, parsed.cameraId === "cam_video" ? "Imported Video Replay Ready" : "Server Camera Ready");
        return true;
      }
    };

    const captureSingleAttempt = async () => {
      const parsed = parseSourceMode(sourceSel ? sourceSel.value : "server");
      const mode = parsed.kind;
      const target = parseInt(targetSel ? targetSel.value : "10", 10) || 10;

      const fd = new FormData();
      fd.append("capture_session_id", captureSessionId);
      fd.append("target_count", String(target));
      fd.append("source", mode);
      if (parsed.cameraId) {
        fd.append("camera_index", parsed.cameraId);
      }

      if (mode === "browser") {
        if (!browserStream || browserVid.readyState < 2) {
          return;
        }
        const c = document.createElement("canvas");
        c.width = browserVid.videoWidth || 640;
        c.height = browserVid.videoHeight || 480;
        c.getContext("2d").drawImage(browserVid, 0, 0, c.width, c.height);
        const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.9));
        if (!blob) {
          return;
        }
        fd.append("frame", blob, "webcam_auto.jpg");
      }

      const resp = await fetch("/api/employees/auto-capture-frame", {
        method: "POST",
        headers: { "X-CSRFToken": getCsrfToken() },
        body: fd,
      });
      const data = await resp.json();
      if (!resp.ok && !data.reason) {
        throw new Error(`HTTP ${resp.status}`);
      }
      if (data.capture_session_id) captureSessionId = data.capture_session_id;

      if (data.accepted) {
        updateProgress(data.count, data.target || target);
        if (feedbackEl) feedbackEl.textContent = data.reason || `Captured ${data.count}/${target}`;
        setStatus(true, `Auto-Capturing (${data.count}/${target})`);
        if (data.preview_data_url && thumbGrid) {
          const box = document.createElement("div");
          box.className = "face-preview-item";
          box.setAttribute("role", "listitem");
          const im = document.createElement("img");
          im.src = data.preview_data_url;
          im.alt = `Captured face sample ${data.count}`;
          box.appendChild(im);
          thumbGrid.appendChild(box);
        }
        if (data.completed) {
          showToast(`Captured ${data.count} face images. Set name to finish!`, "success");
          showStep2();
        }
      } else {
        if (feedbackEl && data.reason) feedbackEl.textContent = data.reason;
        if (data.completed) {
          showStep2();
        }
      }
    };

    modalEl.addEventListener("show.bs.modal", async (event) => {
      captureSessionId = "cap_" + Date.now() + "_" + Math.random().toString(16).slice(2, 8);
      if (thumbGrid) thumbGrid.innerHTML = "";

      const trigger = event.relatedTarget;
      const presetEmpId = trigger ? trigger.getAttribute("data-auto-emp-id") || "" : "";
      const existingSel = document.getElementById("autoEnrollExistingSelect");
      if (modeSel) {
        modeSel.value = presetEmpId ? "existing" : "new";
        modeSel.dispatchEvent(new Event("change"));
      }
      if (existingSel) {
        existingSel.value = presetEmpId;
        existingSel._empSearch?.sync();
      }

      updateProgress(0, parseInt(targetSel ? targetSel.value : "10", 10) || 10);
      showStep1();
      await setupCameraSource();
    });

    modalEl.addEventListener("hidden.bs.modal", () => {
      stopCaptureLoop();
      stopBrowserCam();
      if (serverImg) serverImg.src = "";
    });

    if (sourceSel) {
      sourceSel.addEventListener("change", setupCameraSource);
    }

    if (startBtn) {
      startBtn.addEventListener("click", async () => {
        const parsed = parseSourceMode(sourceSel ? sourceSel.value : "server");
        if (parsed.kind === "video_file") {
          const clip = videoFileInput && videoFileInput.files && videoFileInput.files[0];
          if (!clip) {
            showToast("Choose a video file first.", "warning");
            return;
          }
          const target = parseInt(targetSel ? targetSel.value : "10", 10) || 10;
          startBtn.disabled = true;
          startBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span>Extracting...';
          setStatus(true, "Extracting Best Faces...");
          if (feedbackEl) feedbackEl.textContent = "Scanning video frames for crisp, diverse face angles...";
          try {
            const fd = new FormData();
            fd.append("capture_session_id", captureSessionId);
            fd.append("target_count", String(target));
            fd.append("video_file", clip);
            const resp = await fetch("/api/employees/extract-faces-from-video", {
              method: "POST",
              headers: { "X-CSRFToken": getCsrfToken() },
              body: fd,
            });
            const data = await resp.json();
            if (!resp.ok || !data.ok) {
              throw new Error(data.error || "No usable faces extracted.");
            }
            if (data.capture_session_id) captureSessionId = data.capture_session_id;
            if (thumbGrid) thumbGrid.innerHTML = "";
            if (Array.isArray(data.previews)) {
              data.previews.forEach((src, i) => {
                if (!src || !thumbGrid) return;
                const box = document.createElement("div");
                box.className = "face-preview-item";
                box.setAttribute("role", "listitem");
                const im = document.createElement("img");
                im.src = src;
                im.alt = `Extracted face sample ${i + 1}`;
                box.appendChild(im);
                thumbGrid.appendChild(box);
              });
            }
            updateProgress(data.count || 0, data.target || target);
            if (videoFileInput) videoFileInput.value = "";
            setStatus(true, `Extracted ${data.count} faces (video deleted)`);
            showToast(`Extracted ${data.count} diverse face samples and deleted the video.`, "success");
            showStep2();
          } catch (err) {
            setStatus(false, "Extraction failed");
            if (feedbackEl) feedbackEl.textContent = err.message;
            showToast(err.message || "Video face extraction failed.", "danger");
          } finally {
            startBtn.disabled = false;
            startBtn.innerHTML = '<i class="fa-solid fa-play me-1"></i>Start Capture';
          }
          return;
        }
        if (sourceSel && sourceSel.value === "browser" && !browserStream) {
          const ok = await setupCameraSource();
          if (!ok) return;
        }
        startBtn.classList.add("d-none");
        if (stopBtn) stopBtn.classList.remove("d-none");
        setStatus(true, "Auto-Capturing Active...");
        if (captureTimer) captureTimer.stop();
        captureTimer = pollWithBackoff(captureSingleAttempt, 480, {
          immediate: true,
          pauseWhenHidden: true,
          maxBackoffFactor: 4,
          onFailure: (err) => {
            if (feedbackEl) {
              feedbackEl.textContent = "Capture error: " + (err && err.message ? err.message : "Request failed");
            }
          },
        });
      });
    }

    if (stopBtn) {
      stopBtn.addEventListener("click", () => {
        stopCaptureLoop();
        setStatus(true, "Capture Paused");
      });
    }

    if (nextStepBtn) nextStepBtn.addEventListener("click", showStep2);
    if (backBtn) backBtn.addEventListener("click", showStep1);

    if (modeSel) {
      modeSel.addEventListener("change", () => {
        const isExisting = modeSel.value === "existing";
        if (newWrap) newWrap.classList.toggle("d-none", isExisting);
        if (existingWrap) existingWrap.classList.toggle("d-none", !isExisting);
        document.getElementById("autoEnrollExistingSelect")?._empSearch?.setRequired(isExisting);
      });
    }

    if (saveBtn) {
      saveBtn.addEventListener("click", async () => {
        const isExisting = modeSel && modeSel.value === "existing";
        const existingId = isExisting ? (document.getElementById("autoEnrollExistingSelect")?.value || "") : "";
        const fullName = (nameInput?.value || "").trim();
        if (!isExisting && !fullName) {
          showToast("Please enter the person's Full Name.", "warning");
          nameInput?.focus();
          return;
        }
        if (isExisting && !existingId) {
          showToast("Search and select an existing employee.", "warning");
          document.getElementById("autoEnrollExistingSelect")?._empSearch?.focus();
          return;
        }

        saveBtn.disabled = true;
        saveBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span>Saving & Training...';
        try {
          const resp = await fetch("/api/employees/complete-auto-capture", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-CSRFToken": getCsrfToken(),
            },
            body: JSON.stringify({
              capture_session_id: captureSessionId,
              existing_employee_id: existingId,
              name: fullName,
              employee_id: document.getElementById("autoEnrollId")?.value || "",
              department: document.getElementById("autoEnrollDept")?.value || "",
              position: document.getElementById("autoEnrollPos")?.value || "",
            }),
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) {
            showToast(data.error || "Failed to save enrollment.", "danger");
            saveBtn.disabled = false;
            saveBtn.innerHTML = '<i class="fa-solid fa-floppy-disk me-1"></i>Save Name &amp; Train Model';
            return;
          }
          window.location.href = data.redirect || "/employees";
        } catch (err) {
          showToast("Enrollment failed: " + err.message, "danger");
          saveBtn.disabled = false;
          saveBtn.innerHTML = '<i class="fa-solid fa-floppy-disk me-1"></i>Save Name &amp; Train Model';
        }
      });
    }
  }

  /* ------------------------------------------------------------------------
     Click a person on the live video to view, edit or enroll them
     ------------------------------------------------------------------------ */
  function initTrackProfilePanel() {
    const stream = document.getElementById("liveCameraStream");
    const panel = document.getElementById("trackProfilePanel");
    if (!stream || !panel) return;

    const byId = (id) => document.getElementById(id);
    const canEdit = panel.getAttribute("data-can-edit") === "1";
    const canEnroll = panel.getAttribute("data-can-enroll") === "1";
    const form = byId("trackProfileForm");
    const existing = byId("trackExisting");
    let current = null;

    const show = (profile, employees) => {
      current = profile;
      const emp = profile.employee;
      byId("trackProfileTitle").textContent = emp ? emp.name : profile.person_name;

      const photo = byId("trackProfilePhoto");
      const live = `${profile.live_photo_url}&t=${Date.now()}`;
      photo.onerror = () => {
        photo.onerror = null;
        photo.src = live;
      };
      photo.src = (emp && emp.photo_url) || live;

      const facts = [
        ["Status", profile.person_type],
        ["Track", `#${profile.track_id}`],
        ["Camera", profile.camera_name],
        ["First seen", profile.first_seen],
        ["On camera", `${profile.seconds_visible}s`],
      ];
      if (emp) {
        facts.push(
          ["Employee ID", emp.employee_id],
          ["Match", `${Math.round(profile.confidence)}%`],
          ["Checked in today", emp.check_in || "---"],
          ["Days present", emp.days_present],
          ["Face photos", emp.photo_count],
          ["Consent", emp.consent_date || "---"]
        );
      }
      const list = byId("trackProfileFacts");
      list.replaceChildren();
      facts.forEach(([label, value]) => {
        const dt = document.createElement("dt");
        dt.className = "col-6 text-body-secondary fw-normal";
        dt.textContent = label;
        const dd = document.createElement("dd");
        dd.className = "col-6 fw-semibold mb-1";
        dd.textContent = String(value);
        list.append(dt, dd);
      });

      form.classList.toggle("d-none", emp ? !canEdit : !canEnroll);
      byId("trackAssignMode").classList.toggle("d-none", Boolean(emp));
      byId("trackFields").classList.remove("d-none");
      byId("trackName").value = emp ? emp.name : "";
      byId("trackDept").value = emp ? emp.department : "";
      byId("trackPos").value = emp ? emp.position : "";
      byId("trackSaveBtn").textContent = emp ? "Save changes" : "Enroll this person";
      existing.replaceChildren(new Option("A new person", ""));
      (employees || []).forEach((e) => {
        const label = e.department ? `${e.name} (${e.employee_id}) — ${e.department}` : `${e.name} (${e.employee_id})`;
        existing.add(new Option(label, e.employee_id));
      });
      existing._empSearch?.refresh();
    };

    existing.addEventListener("change", () => {
      byId("trackFields").classList.toggle("d-none", Boolean(existing.value));
    });

    stream.style.cursor = "pointer";
    stream.addEventListener("click", async (event) => {
      if (!stream.naturalWidth) return;
      // The video is drawn with object-fit: cover, so undo the crop to get frame coordinates.
      const box = stream.getBoundingClientRect();
      const scale = Math.max(box.width / stream.naturalWidth, box.height / stream.naturalHeight);
      const width = stream.naturalWidth * scale;
      const height = stream.naturalHeight * scale;
      const x = (event.clientX - box.left - (box.width - width) / 2) / width;
      const y = (event.clientY - box.top - (box.height - height) / 2) / height;
      const selected = byId("cameraSourceSelect");
      const camera =
        new URL(stream.src, window.location.href).searchParams.get("camera") || (selected && selected.value) || "cam_0";
      try {
        const resp = await fetch(`/api/cameras/${encodeURIComponent(camera)}/track-at?x=${x}&y=${y}`, { cache: "no-store" });
        const data = await resp.json();
        if (!resp.ok || !data.ok) return;
        show(data.profile, data.employees);
        bootstrap.Offcanvas.getOrCreateInstance(panel).show();
      } catch (err) {
        showToast("Could not load that person.", "danger");
      }
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (!current) return;
      const emp = current.employee;
      const fields = {
        name: byId("trackName").value.trim(),
        department: byId("trackDept").value.trim(),
        position: byId("trackPos").value.trim(),
      };
      let url;
      let body;
      const headers = { "X-CSRFToken": getCsrfToken(), "X-Requested-With": "XMLHttpRequest" };
      if (emp) {
        url = `/employees/${encodeURIComponent(emp.employee_id)}/edit`;
        body = new URLSearchParams(fields);
      } else {
        if (!existing.value && !fields.name) {
          showToast("Enter a name or pick an existing employee.", "warning");
          return;
        }
        url = `/api/cameras/${encodeURIComponent(current.camera_id)}/tracks/${current.track_id}/assign`;
        headers["Content-Type"] = "application/json";
        body = JSON.stringify({
          ...fields,
          assign_mode: existing.value ? "existing" : "new",
          existing_employee_id: existing.value,
        });
      }
      const button = byId("trackSaveBtn");
      button.disabled = true;
      try {
        const resp = await fetch(url, { method: "POST", headers, body });
        const data = await resp.json();
        if (!resp.ok || !data.ok) throw new Error(data.error || "Unable to save.");
        showToast(data.message, "success");
        bootstrap.Offcanvas.getOrCreateInstance(panel).hide();
      } catch (err) {
        showToast(err.message || "Unable to save.", "danger");
      } finally {
        button.disabled = false;
      }
    });
  }

  /* ------------------------------------------------------------------------
     12. Multi-Camera Grid Polling & Live Telemetry
     ------------------------------------------------------------------------ */
  function initMultiCameraGrid() {
    const grid = document.getElementById("multiCameraGrid");
    const focusBox = document.getElementById("singleFocusViewport");
    const toggleBtn = document.getElementById("toggleGridModeBtn");
    const streamImg = document.getElementById("liveCameraStream");
    const camSelector = document.getElementById("cameraSourceSelect");
    if (!grid || !focusBox) return;

    const showGrid = () => {
      grid.classList.remove("d-none");
      focusBox.classList.add("d-none");
      if (streamImg) {
        streamImg.setAttribute("data-paused-src", streamImg.src);
        streamImg.removeAttribute("src");
      }
      if (toggleBtn) toggleBtn.innerHTML = '<i class="fa-solid fa-expand me-1"></i>Focus';
    };

    const showFocus = (camId) => {
      grid.classList.add("d-none");
      focusBox.classList.remove("d-none");
      if (camSelector && camId) camSelector.value = camId;
      if (streamImg) {
        const base = streamImg.getAttribute("data-stream-base") || "/video_feed";
        const targetCam = camId || (camSelector ? camSelector.value : "cam_0");
        streamImg.src = `${base.split("?")[0]}?camera=${encodeURIComponent(targetCam)}&t=${Date.now()}`;
      }
      if (toggleBtn) toggleBtn.innerHTML = '<i class="fa-solid fa-table-cells-large me-1"></i>Grid';
    };

    grid.querySelectorAll(".cam-grid-tile").forEach((tile) => {
      const cid = tile.getAttribute("data-cam-id");
      if (!tile.hasAttribute("role")) tile.setAttribute("role", "button");
      if (!tile.hasAttribute("tabindex")) tile.setAttribute("tabindex", "0");
      if (!tile.getAttribute("aria-label")) {
        const camName = tile.getAttribute("data-cam-name") || cid || "Camera";
        tile.setAttribute("aria-label", `Focus camera ${camName}`);
      }
      tile.addEventListener("click", () => {
        showFocus(cid);
      });
      tile.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          showFocus(cid);
        }
      });
    });

    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => {
        if (grid.classList.contains("d-none")) {
          showGrid();
        } else {
          showFocus(camSelector ? camSelector.value : null);
        }
      });
    }

    // Sequential snapshot polling per tile (~350ms) so requests never pile up or pin Waitress threads
    const snapTemplate = grid.getAttribute("data-snapshot-base") || "/api/cameras/__CAM__/snapshot.jpg";
    grid.querySelectorAll("img.cam-grid-img").forEach((imgEl) => {
      const camId = imgEl.getAttribute("data-cam-id");
      if (!camId) return;
      pollWithBackoff(
        () => {
          if (grid.classList.contains("d-none")) return;
          return new Promise((resolve, reject) => {
            const url = `${snapTemplate.replace("__CAM__", encodeURIComponent(camId))}?t=${Date.now()}`;
            const loader = new Image();
            loader.onload = () => {
              imgEl.src = url;
              resolve();
            };
            loader.onerror = () => {
              reject(new Error(`Snapshot load failed for ${camId}`));
            };
            loader.src = url;
          });
        },
        350,
        {
          immediate: false,
          pauseWhenHidden: true,
          maxBackoffFactor: 4,
        }
      );
    });
  }

  function initLiveTelemetryPolling() {
    const hasDash = Boolean(document.getElementById("kpiTotalEmp"));
    const hasOcc = Boolean(document.getElementById("occCurrentVal"));
    const hasGrid = Boolean(document.getElementById("multiCameraGrid"));
    const hasRec = Boolean(
      document.getElementById("recognitionLogTable") || document.getElementById("detectedPersonName")
    );
    const hasAlertsUi = Boolean(
      document.getElementById("navbarAlertBadge") || document.getElementById("sidebarAlertBadge")
    );
    if (!hasDash && !hasOcc && !hasGrid && !hasRec && !hasAlertsUi) return;

    const setText = (id, val) => {
      const el = document.getElementById(id);
      if (el && val !== undefined && val !== null) el.textContent = String(val);
    };

    const getBannerHost = () => document.querySelector("main.app-content") || document.body;

    const removeBanner = (id) => {
      const existing = document.getElementById(id);
      if (existing) existing.remove();
    };

    const upsertWarningBanner = (id, titleText, detailText, dismissible, onDismiss) => {
      const host = getBannerHost();
      if (!host) return;
      let banner = document.getElementById(id);
      if (!banner) {
        banner = document.createElement("div");
        banner.id = id;
        banner.className =
          "alert alert-warning d-flex align-items-center justify-content-between gap-2 shadow-sm mb-3 ahr-telemetry-banner";
        banner.setAttribute("role", "alert");
        banner.setAttribute("aria-live", "polite");

        const body = document.createElement("div");
        body.className = "d-flex align-items-center gap-2";
        const icon = document.createElement("i");
        icon.className = "fa-solid fa-triangle-exclamation flex-shrink-0";
        icon.setAttribute("aria-hidden", "true");
        const msgWrap = document.createElement("div");
        const strongEl = document.createElement("strong");
        strongEl.setAttribute("data-banner-title", "");
        const detailEl = document.createElement("span");
        detailEl.setAttribute("data-banner-detail", "");
        msgWrap.append(strongEl, document.createTextNode(" "), detailEl);
        body.append(icon, msgWrap);
        banner.appendChild(body);

        if (dismissible) {
          const closeBtn = document.createElement("button");
          closeBtn.type = "button";
          closeBtn.className = "btn-close";
          closeBtn.setAttribute("aria-label", "Dismiss warning");
          closeBtn.addEventListener("click", () => {
            banner.remove();
            if (typeof onDismiss === "function") onDismiss();
          });
          banner.appendChild(closeBtn);
        }

        host.insertBefore(banner, host.firstChild);
      }
      const titleEl = banner.querySelector("[data-banner-title]");
      const detailEl = banner.querySelector("[data-banner-detail]");
      if (titleEl) titleEl.textContent = titleText;
      if (detailEl) detailEl.textContent = detailText;
    };

    let staleBannerDismissed = false;
    let lastUpdatedStr = new Date().toLocaleTimeString([], {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });

    // Seed initial detection signature from top server-rendered row to avoid duplicate prepend on first poll
    if (!window.__ahrLastDetectionSig) {
      window.__ahrLastDetectionSig = null;
      const firstExistingRow = document.querySelector("#recognitionLogTable tbody tr[data-recognition-row]");
      if (firstExistingRow) {
        window.__ahrLastDetectionSig = [
          firstExistingRow.getAttribute("data-person-id") || "",
          firstExistingRow.getAttribute("data-person-name") || "",
          firstExistingRow.getAttribute("data-person-type") || "",
          firstExistingRow.getAttribute("data-track-id") || "",
          firstExistingRow.getAttribute("data-confidence") || "",
          firstExistingRow.getAttribute("data-camera-name") || "",
        ].join("|");
      }
    }
    let emptyDetectionPolls = 0;

    const pollLiveStatus = async () => {
      const resp = await fetch("/api/live-status", { cache: "no-store" });
      if (!resp.ok) {
        throw new Error(`Live status request failed (${resp.status})`);
      }
      const data = await resp.json();
      if (!data || !data.ok || !data.kpis) {
        throw new Error("Invalid live status payload");
      }

      updateLiveSecurityAlertUI(
        data.active_alert_count !== undefined ? data.active_alert_count : data.kpis.active_alerts,
        data.recent_alerts
      );
      if (
        typeof window.__ahrApplyLiveFeedPausedUi === "function" &&
        typeof data.live_feeds_paused === "boolean" &&
        !(data.cameras || []).some((c) => (c.id || c.index) === "cam_video")
      ) {
        window.__ahrApplyLiveFeedPausedUi(data.live_feeds_paused);
      }

      const k = data.kpis;
      if (hasDash) {
        setText("kpiTotalEmp", k.total_employees);
        setText("kpiPresentToday", k.present_today);
        setText("kpiAbsentToday", k.absent_today);
        setText("kpiAttRate", k.attendance_rate);
        setText("kpiUnknownFaces", k.unknown_inside);
        setText("kpiActiveAlerts", k.active_alerts);
        setText("kpiInsideNow", k.current_occupancy);
        setText("kpiKnownInside", k.known_inside);
        setText("kpiPeakToday", k.peak_occupancy);
        setText("hudOccText", k.current_occupancy);
        setText("hudFlowText", `Entries: ${k.total_entries} \u00b7 Exits: ${k.total_exits}`);
      }
      if (hasOcc) {
        setText("occCurrentVal", k.current_occupancy);
        setText("occEntriesVal", k.total_entries);
        setText("occExitsVal", k.total_exits);
        setText("occPeakVal", k.peak_occupancy);
        setText("occKnownVal", k.known_inside);
        setText("occUnknownVal", k.unknown_inside);
      }

      if (Array.isArray(data.cameras)) {
        const grid = document.getElementById("multiCameraGrid");
        const snapTemplate = grid ? grid.getAttribute("data-snapshot-base") : null;
        const gridVisible = Boolean(grid && !grid.classList.contains("d-none"));
        const simCams = [];
        const nowTs = Date.now();

        data.cameras.forEach((cam) => {
          const cid = cam.id || cam.index;
          const statusText = String(cam.status || (cam.online ? "ONLINE" : "OFFLINE")).toUpperCase();
          const isSim =
            Boolean(cam.using_simulated) ||
            Boolean(cam.simulated) ||
            statusText === "SIMULATED";
          if (isSim) {
            simCams.push(cam.name || String(cid));
          }

          const badge = document.querySelector(`[data-cam-badge="${cid}"]`);
          if (badge) {
            badge.textContent = statusText;
            badge.className = `badge rounded-pill ${
              isSim ? "bg-warning text-dark" : (cam.online ? "bg-success" : "bg-secondary")
            }`;
          }
          const tile = document.querySelector(`.cam-grid-tile[data-cam-id="${cid}"]`);
          if (tile) {
            const camLabel = cam.name || tile.getAttribute("data-cam-name") || String(cid);
            tile.setAttribute("aria-label", `Focus camera ${camLabel} (${statusText})`);
          }
          const fpsEl = document.querySelector(`[data-cam-fps="${cid}"]`);
          if (fpsEl) fpsEl.textContent = `${cam.pipeline_fps ?? 0} FPS`;
          const msEl = document.querySelector(`[data-cam-ms="${cid}"]`);
          if (msEl) msEl.textContent = `${cam.inference_ms ?? 0} ms`;

          if (gridVisible && cid) {
            const imgEl = grid.querySelector(`.cam-grid-img[data-cam-id="${cid}"]`);
            if (imgEl) {
              const baseSnap = snapTemplate
                ? snapTemplate.replace("__CAM__", encodeURIComponent(cid))
                : (imgEl.getAttribute("src") || "").split("?")[0];
              if (baseSnap) {
                imgEl.src = `${baseSnap}?t=${nowTs}`;
              }
            }
          }
        });

        if (simCams.length > 0) {
          upsertWarningBanner(
            "ahrSimulatedCameraBanner",
            "Simulated Failover Video Active:",
            `Camera(s) running on synthetic failover feed instead of live hardware (${simCams.join(", ")}).`,
            false
          );
        } else {
          removeBanner("ahrSimulatedCameraBanner");
        }
      }

      if (hasRec && data.latest_detection) {
        emptyDetectionPolls = 0;
        window.__ahrPanelPinnedFromLog = false;
        const det = data.latest_detection;
        const sig = buildDetectionSignature(det);

        updateDetectedPersonPanel(det);
        if (sig && sig !== window.__ahrLastDetectionSig) {
          prependRecognitionLogRow(det);
          window.__ahrLastDetectionSig = sig;
        }
      } else if (hasRec && !data.latest_detection && !window.__ahrBrowserCamActive && !window.__ahrPanelPinnedFromLog) {
        emptyDetectionPolls += 1;
        if (emptyDetectionPolls >= 2) {
          clearDetectedPersonPanel();
        }
      }
    };

    pollWithBackoff(pollLiveStatus, 4000, {
      immediate: true,
      pauseWhenHidden: true,
      maxBackoffFactor: 6,
      onSuccess: () => {
        staleBannerDismissed = false;
        lastUpdatedStr = new Date().toLocaleTimeString([], {
          hour12: false,
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        });
        removeBanner("ahrStaleDataBanner");
      },
      onFailure: (_err, failures) => {
        if (failures >= 3 && !staleBannerDismissed) {
          upsertWarningBanner(
            "ahrStaleDataBanner",
            "Live data unavailable",
            `\u2014 last updated ${lastUpdatedStr}`,
            true,
            () => {
              staleBannerDismissed = true;
            }
          );
        }
      },
    });
  }

  /* ------------------------------------------------------------------------
     13. Video File Import & Live AI Replay
     ------------------------------------------------------------------------ */
  function initVideoImport() {
    const modalEl = document.getElementById("importVideoModal");
    const form = document.getElementById("importVideoForm");
    const fileInput = document.getElementById("importVideoFileInput");
    const existingSel = document.getElementById("existingVideoSelect");
    const submitBtn = document.getElementById("importVideoSubmitBtn");
    const stopBtn = document.getElementById("stopVideoReplayBtn");
    const statusMsg = document.getElementById("importVideoStatusMsg");
    const camSelector = document.getElementById("cameraSourceSelect");
    const streamImg = document.getElementById("liveCameraStream");
    const grid = document.getElementById("multiCameraGrid");
    const focusBox = document.getElementById("singleFocusViewport");
    const toggleGridBtn = document.getElementById("toggleGridModeBtn");

    if (!modalEl && !stopBtn) return;

    const syncCameraDropdown = (cameras, selectId) => {
      if (!camSelector || !Array.isArray(cameras)) return;
      camSelector.innerHTML = "";
      cameras.forEach((cam) => {
        const cid = cam.id || cam.index;
        const opt = document.createElement("option");
        opt.value = String(cid);
        opt.textContent = cam.name || `Camera ${cid}`;
        if (selectId && String(cid) === String(selectId)) {
          opt.selected = true;
        }
        camSelector.appendChild(opt);
      });
    };

    const focusCameraStream = (camId, streamUrl) => {
      if (grid) grid.classList.add("d-none");
      if (focusBox) focusBox.classList.remove("d-none");
      if (toggleGridBtn) toggleGridBtn.innerHTML = '<i class="fa-solid fa-table-cells-large me-1"></i>Grid';
      if (streamImg) {
        const base = streamUrl || streamImg.getAttribute("data-stream-base") || "/video_feed";
        const sep = base.includes("?") ? "&" : "?";
        const targetSrc = streamUrl
          ? `${streamUrl}${sep}t=${Date.now()}`
          : `${base.split("?")[0]}?camera=${encodeURIComponent(camId)}&t=${Date.now()}`;
        streamImg.src = targetSrc;
        streamImg.classList.remove("d-none");
      }
      const placeholder = document.getElementById("cameraOfflinePlaceholder");
      if (placeholder) placeholder.classList.add("d-none");
    };

    if (modalEl) {
      modalEl.addEventListener("show.bs.modal", async () => {
        if (statusMsg) {
          statusMsg.classList.add("d-none");
          statusMsg.textContent = "";
        }
        if (fileInput) fileInput.value = "";
        if (existingSel) {
          existingSel.innerHTML = '<option value="">Loading available videos...</option>';
          try {
            const resp = await fetch("/api/videos");
            const data = await resp.json();
            existingSel.innerHTML = '<option value="">-- Select a saved video in videos/ --</option>';
            if (Array.isArray(data.videos)) {
              data.videos.forEach((v) => {
                const opt = document.createElement("option");
                opt.value = v.path_rel;
                opt.textContent = `${v.path_rel} (${v.size_mb} MB)`;
                existingSel.appendChild(opt);
              });
            }
          } catch (_) {
            existingSel.innerHTML = '<option value="">-- No saved videos found --</option>';
          }
        }
      });
    }

    const modeSelect = document.getElementById("importVideoModeSelect");
    const loopWrap = document.getElementById("importVideoLoopWrap");
    const cleanupBtn = document.getElementById("cleanupVideosBtn");

    if (modeSelect && submitBtn) {
      const syncModeUi = () => {
        const isLive = modeSelect.value === "live_replay";
        if (loopWrap) loopWrap.classList.toggle("d-none", !isLive);
        submitBtn.innerHTML = isLive
          ? '<i class="fa-solid fa-play me-1"></i>Start AI Video Replay'
          : '<i class="fa-solid fa-bolt me-1"></i>Process Video';
      };
      modeSelect.addEventListener("change", syncModeUi);
      syncModeUi();
    }

    if (cleanupBtn) {
      cleanupBtn.addEventListener("click", async () => {
        cleanupBtn.disabled = true;
        try {
          const resp = await fetch("/api/videos/cleanup", {
            method: "POST",
            headers: { "X-CSRFToken": getCsrfToken() },
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) throw new Error(data.error || "Cleanup failed.");
          if (existingSel) {
            existingSel.innerHTML = '<option value="">-- Select a saved video in videos/ --</option>';
            (data.videos || []).forEach((v) => {
              const opt = document.createElement("option");
              opt.value = v.path_rel;
              opt.textContent = `${v.path_rel} (${v.size_mb} MB)`;
              existingSel.appendChild(opt);
            });
          }
          showToast(`Removed ${data.removed_count} old upload(s), freed ${data.freed_mb} MB.`, "info");
        } catch (err) {
          showToast(err.message || "Unable to clean uploads.", "danger");
        } finally {
          cleanupBtn.disabled = false;
        }
      });
    }

    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const hasFile = fileInput && fileInput.files && fileInput.files.length > 0;
        const hasExisting = existingSel && existingSel.value;
        if (!hasFile && !hasExisting) {
          showToast("Choose a video file to upload or pick an existing saved video.", "warning");
          return;
        }

        const isLiveReplay = modeSelect && modeSelect.value === "live_replay";
        if (submitBtn) {
          submitBtn.disabled = true;
          submitBtn.innerHTML = isLiveReplay
            ? '<i class="fa-solid fa-spinner fa-spin me-1"></i>Starting Replay...'
            : '<i class="fa-solid fa-spinner fa-spin me-1"></i>Extracting & Cleaning Up...';
        }
        if (statusMsg) {
          statusMsg.classList.remove("d-none");
          statusMsg.textContent = isLiveReplay
            ? "Uploading and validating video frames..."
            : "Scanning frames once, extracting detections/attendance, and cleaning up video...";
        }

        const progress = document.getElementById("importVideoProgress");
        const bar = document.getElementById("importVideoProgressBar");
        let progressTimer = null;
        let feedSrc = "";
        if (!isLiveReplay) {
          // Close every camera view while the video is processed, to free memory.
          if (window.__ahrBrowserCamActive) document.getElementById("useBrowserWebcamBtn")?.click();
          if (streamImg) {
            feedSrc = streamImg.getAttribute("src") || "";
            streamImg.src = "";
            streamImg.classList.add("d-none");
            document.getElementById("cameraOfflinePlaceholder")?.classList.remove("d-none");
          }
          if (progress && bar) {
            progress.classList.remove("d-none");
            bar.style.width = "100%";
            bar.textContent = "Uploading...";
            progressTimer = setInterval(async () => {
              try {
                const p = await (await fetch("/api/videos/progress", { cache: "no-store" })).json();
                if (!p.active || !progressTimer) return;
                const known = p.percent !== null;
                bar.style.width = known ? `${p.percent}%` : "100%";
                bar.textContent = known ? `${p.percent}%` : `${p.frames_done} frames`;
                progress.setAttribute("aria-valuenow", known ? p.percent : "");
                if (statusMsg) {
                  statusMsg.textContent = known
                    ? `Processing frame ${p.frames_done} of ${p.frames_total}. Camera is closed until this finishes.`
                    : `Processed ${p.frames_done} frames. Camera is closed until this finishes.`;
                }
              } catch (_) {
                /* keep the last value; the next tick retries */
              }
            }, 700);
          }
        }

        try {
          const fd = new FormData(form);
          const resp = await fetch("/api/videos/import", {
            method: "POST",
            headers: { "X-CSRFToken": getCsrfToken() },
            body: fd,
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) {
            throw new Error(data.error || "Video import failed.");
          }

          if (window.bootstrap && modalEl) {
            const inst = window.bootstrap.Modal.getInstance(modalEl);
            if (inst) inst.hide();
          }

          if (data.mode === "process_once") {
            const s = data.summary || {};
            const delText = data.deleted_file ? " Video deleted from disk." : "";
            showToast(
              `Processed ${s.frames_analyzed || 0} sampled frames (${s.recognized_count || 0} recognized).${delText}`,
              "success"
            );
            setTimeout(() => window.location.reload(), 1000);
          } else {
            syncCameraDropdown(data.cameras, data.camera_id || "cam_video");
            focusCameraStream(data.camera_id || "cam_video", data.stream_url);
            if (stopBtn) stopBtn.classList.remove("d-none");
            showToast(`Video replay started: ${data.video?.filename || "cam_video"}`, "success");
          }
        } catch (err) {
          if (statusMsg) {
            statusMsg.classList.remove("d-none");
            statusMsg.textContent = err.message;
          }
          showToast(err.message || "Unable to import video.", "danger");
          if (streamImg && feedSrc) {
            streamImg.src = feedSrc;
            streamImg.classList.remove("d-none");
          }
        } finally {
          clearInterval(progressTimer);
          progressTimer = null;
          if (progress) progress.classList.add("d-none");
          if (submitBtn) {
            submitBtn.disabled = false;
            const liveNow = modeSelect && modeSelect.value === "live_replay";
            submitBtn.innerHTML = liveNow
              ? '<i class="fa-solid fa-play me-1"></i>Start AI Video Replay'
              : '<i class="fa-solid fa-bolt me-1"></i>Process Video';
          }
        }
      });
    }

    if (stopBtn) {
      stopBtn.addEventListener("click", async () => {
        stopBtn.disabled = true;
        try {
          const resp = await fetch("/api/videos/stop", {
            method: "POST",
            headers: { "X-CSRFToken": getCsrfToken() },
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) {
            throw new Error(data.error || "Failed to stop video replay.");
          }
          stopBtn.classList.add("d-none");
          const firstCam = Array.isArray(data.cameras) && data.cameras.length > 0
            ? (data.cameras[0].id || data.cameras[0].index)
            : "cam_0";
          syncCameraDropdown(data.cameras, firstCam);
          focusCameraStream(firstCam, null);
          showToast("Stopped video replay and switched back to live camera.", "info");
        } catch (err) {
          showToast(err.message || "Error stopping video replay.", "danger");
        } finally {
          stopBtn.disabled = false;
        }
      });
    }
  }

  /* ------------------------------------------------------------------------
     14. Inflow / Outflow Toggle Control
     ------------------------------------------------------------------------ */
  function initFlowCountingToggles() {
    const toggles = document.querySelectorAll("[data-flow-toggle]");
    if (!toggles.length) return;

    const applyFlowUiState = (enabled) => {
      document.querySelectorAll("[data-flow-toggle]").forEach((el) => {
        el.checked = Boolean(enabled);
      });
      document.querySelectorAll("[data-flow-ui]").forEach((el) => {
        el.classList.toggle("d-none", !enabled);
      });
      document.querySelectorAll("[data-flow-status-badge]").forEach((badge) => {
        badge.textContent = enabled ? "ENABLED" : "PAUSED";
        badge.className = `badge rounded-pill ${enabled ? "badge-soft-success" : "badge-soft-secondary"}`;
      });
    };

    toggles.forEach((toggleEl) => {
      toggleEl.addEventListener("change", async () => {
        const targetState = Boolean(toggleEl.checked);
        toggleEl.disabled = true;
        try {
          const resp = await fetch("/api/settings/flow-counting", {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-CSRFToken": getCsrfToken(),
            },
            body: JSON.stringify({ enabled: targetState }),
          });
          const data = await resp.json();
          if (!resp.ok || !data.ok) {
            throw new Error(data.error || "Failed to update inflow/outflow setting.");
          }
          const finalState = Boolean(data.flow_counting_enabled);
          applyFlowUiState(finalState);
          showToast(
            `Inflow / Outflow monitoring turned ${finalState ? "ON" : "OFF"}.`,
            finalState ? "success" : "info"
          );
        } catch (err) {
          toggleEl.checked = !targetState;
          showToast(err.message || "Unable to toggle Inflow/Outflow setting.", "danger");
        } finally {
          toggleEl.disabled = false;
        }
      });
    });
  }

  function initDataCleanseModal() {
    const form = document.getElementById("fullDataCleanseForm");
    if (!form) return;
    const phraseInput = document.getElementById("cleanseConfirmPhrase");
    const submitBtn = document.getElementById("cleanseSubmitBtn");
    const backupCheck = document.getElementById("cleanseSafetyBackupCheck");
    const clearBackupsCheck = document.getElementById("cleanseClearBackupsCheck");
    const modalEl = document.getElementById("fullDataCleanseModal");

    const syncState = () => {
      if (backupCheck && clearBackupsCheck) {
        const wipeBackups = Boolean(clearBackupsCheck.checked);
        backupCheck.disabled = wipeBackups;
        if (wipeBackups) backupCheck.checked = false;
      }
      if (phraseInput && submitBtn) {
        const match = phraseInput.value.trim().toUpperCase() === "DELETE ALL DATA";
        submitBtn.disabled = !match;
      }
    };

    if (phraseInput) phraseInput.addEventListener("input", syncState);
    if (clearBackupsCheck) clearBackupsCheck.addEventListener("change", syncState);
    if (modalEl) {
      modalEl.addEventListener("show.bs.modal", () => {
        if (phraseInput) phraseInput.value = "";
        syncState();
      });
    }
    syncState();
  }

  function initAlertsViewSwitcher() {
    const bulkBtn = document.getElementById("alertsBulkViewBtn");
    const listBtn = document.getElementById("alertsListViewBtn");
    const splitBtn = document.getElementById("alertsSplitViewBtn");
    const bulkSec = document.getElementById("alertsBulkViewSection");
    const listSec = document.getElementById("alertsListViewSection");
    if (!bulkSec || !listSec || (!bulkBtn && !listBtn)) return;

    const applyView = (mode) => {
      const m = mode === "bulk" || mode === "list" ? mode : "split";
      try {
        localStorage.setItem("ahr_alerts_view_mode", m);
      } catch (_) {}

      if (m === "bulk") {
        bulkSec.className = "col-12";
        listSec.className = "col-12 d-none";
      } else if (m === "list") {
        bulkSec.className = "col-12 d-none";
        listSec.className = "col-12";
      } else {
        bulkSec.className = "col-12 col-xxl-5";
        listSec.className = "col-12 col-xxl-7";
      }

      [
        [bulkBtn, m === "bulk"],
        [listBtn, m === "list"],
        [splitBtn, m === "split"],
      ].forEach(([btn, active]) => {
        if (!btn) return;
        btn.classList.toggle("btn-primary", active);
        btn.classList.toggle("btn-outline-primary", !active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      });
    };

    [bulkBtn, listBtn, splitBtn].forEach((btn) => {
      if (!btn) return;
      btn.addEventListener("click", () => {
        applyView(btn.getAttribute("data-alerts-view") || "split");
      });
    });

    let saved = "split";
    try {
      const stored = localStorage.getItem("ahr_alerts_view_mode");
      if (stored === "bulk" || stored === "list" || stored === "split") {
        saved = stored;
      }
    } catch (_) {}
    applyView(saved);
  }

  function initDetectionTargetingControls() {
    const form = document.getElementById("detectionTargetingForm");
    const quickMode = document.querySelector("[data-quick-target-mode]");
    const quickConf = document.querySelector("[data-quick-yolo-conf]");
    const modeBadge = document.getElementById("sysTargetModeBadge");

    const formatModeLabel = (mode) => {
      if (mode === "face_focused") return "Face-Focused (Name)";
      if (mode === "body_only") return "Body-Only (Counting)";
      return "Face + Body (Balanced)";
    };

    const pushUpdate = async (payload) => {
      const resp = await fetch("/api/settings/detection-targeting", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-CSRFToken": getCsrfToken(),
          "X-Requested-With": "XMLHttpRequest",
        },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "Failed updating detection targeting settings.");
      }
      if (modeBadge) modeBadge.textContent = `Mode: ${formatModeLabel(data.target_mode)}`;
      const simLabel = document.getElementById("recSimThreshValue");
      if (simLabel && data.similarity_threshold !== undefined) {
        simLabel.textContent = Number(data.similarity_threshold).toFixed(2);
      }
      if (quickMode) quickMode.value = data.target_mode;
      if (quickConf) quickConf.value = Number(data.yolo_conf).toFixed(2);
      showToast(
        `AI Target updated: ${formatModeLabel(data.target_mode)} · Conf >= ${Number(data.yolo_conf).toFixed(2)}`,
        "success"
      );
      return data;
    };

    if (form) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const fd = new FormData(form);
        const btn = form.querySelector('button[type="submit"]');
        if (btn) btn.disabled = true;
        try {
          await pushUpdate({
            target_mode: fd.get("target_mode"),
            yolo_conf: parseFloat(fd.get("yolo_conf")),
            min_box_area_pct: parseFloat(fd.get("min_box_area_pct")),
            similarity_threshold: parseFloat(fd.get("similarity_threshold")),
          });
        } catch (err) {
          showToast(err.message || "Unable to save detection settings.", "danger");
        } finally {
          if (btn) btn.disabled = false;
        }
      });
    }

    if (quickMode) {
      quickMode.addEventListener("change", async () => {
        quickMode.disabled = true;
        try {
          await pushUpdate({ target_mode: quickMode.value });
        } catch (err) {
          showToast(err.message || "Unable to change target mode.", "danger");
        } finally {
          quickMode.disabled = false;
        }
      });
    }

    if (quickConf) {
      quickConf.addEventListener("change", async () => {
        quickConf.disabled = true;
        try {
          await pushUpdate({ yolo_conf: parseFloat(quickConf.value) });
        } catch (err) {
          showToast(err.message || "Unable to change minimum confidence.", "danger");
        } finally {
          quickConf.disabled = false;
        }
      });
    }
  }

  /* ------------------------------------------------------------------------
     Bootstrap Initialization
     ------------------------------------------------------------------------ */
  document.addEventListener("DOMContentLoaded", () => {
    initThemeToggle();
    initSidebar();
    initLiveClock();
    initLoginPage();
    initTableFilters();
    initPredictiveEmployeeSelects();
    initExportButtons();
    initEmployeeManagement();
    initCameraAndRecognition();
    initSecurityAlerts();
    initAutoFaceCapture();
    initMultiCameraGrid();
    initTrackProfilePanel();
    initVideoImport();
    initFlowCountingToggles();
    initAlertsViewSwitcher();
    initDetectionTargetingControls();
    initDataCleanseModal();
    initLiveTelemetryPolling();
    renderOccupancyChart();

    document.addEventListener("ahr:themechange", () => {
      renderOccupancyChart();
    });
  });

  window.AHRApp = {
    showToast,
    applyTheme,
    exportTableToExcel,
    exportTableToCsv,
    pollWithBackoff,
  };
})();

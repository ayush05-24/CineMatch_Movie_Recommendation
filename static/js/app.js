/* CineMatch v3 Frontend Controller (CSP-safe, zero innerHTML XSS sinks) */

const STORAGE_KEYS = {
    watchlist: "cinematch_watchlist_v3",
    dislikes: "cinematch_dislikes_v3",
    excludeWatchlist: "cinematch_exclude_wl_v3",
};

function readJsonStore(key, fallback) {
    try {
        const raw = window.localStorage.getItem(key);
        return raw ? JSON.parse(raw) : fallback;
    } catch {
        return fallback;
    }
}

function writeJsonStore(key, value) {
    try {
        window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
        // Ignore storage quota errors
    }
}

function getWatchlist() {
    return readJsonStore(STORAGE_KEYS.watchlist, []);
}

function getDislikes() {
    return readJsonStore(STORAGE_KEYS.dislikes, []);
}

function shouldExcludeWatchlist() {
    return Boolean(readJsonStore(STORAGE_KEYS.excludeWatchlist, false));
}

function debounce(fn, delay) {
    let timer = null;
    return (...args) => {
        window.clearTimeout(timer);
        timer = window.setTimeout(() => fn(...args), delay);
    };
}

function clearElement(el) {
    while (el.firstChild) {
        el.removeChild(el.firstChild);
    }
}

function buildTextEl(tag, className, text) {
    const el = document.createElement(tag);
    if (className) {
        el.className = className;
    }
    el.textContent = text;
    return el;
}

/* Global safe image fallback listener (zero inline onerror needed) */
function initPosterErrorFallback() {
    document.addEventListener(
        "error",
        (event) => {
            const target = event.target;
            if (!(target instanceof HTMLImageElement)) {
                return;
            }
            if (!target.classList.contains("poster-img")) {
                return;
            }
            const parent = target.parentElement;
            if (!parent) {
                return;
            }
            const titleText = target.alt || "CineMatch";
            target.remove();
            if (!parent.querySelector(".poster-fallback")) {
                const fallback = document.createElement("div");
                fallback.className = "poster-fallback";
                const span = document.createElement("span");
                span.textContent = titleText;
                fallback.appendChild(span);
                parent.prepend(fallback);
            }
        },
        true
    );
}

/* Mode tabs (By Film / Blend Films / By Mood or Plot) & Collapsible Filters */
function initSearchConsole() {
    const consoleRoot = document.querySelector("[data-search-console]");
    if (!consoleRoot) {
        return;
    }

    const tabs = consoleRoot.querySelectorAll("[data-mode-tab]");
    const panes = consoleRoot.querySelectorAll("[data-mode-pane]");
    const movieInput = consoleRoot.querySelector("[data-autocomplete-input]");
    const movieIdInput = consoleRoot.querySelector("[data-movie-id-input]");
    const blendIdsInput = consoleRoot.querySelector("[data-blend-ids-input]");
    const moodInput = consoleRoot.querySelector("[data-mood-input]");

    const switchMode = (targetMode) => {
        tabs.forEach((tab) => {
            const active = tab.getAttribute("data-mode-tab") === targetMode;
            tab.classList.toggle("is-active", active);
            tab.setAttribute("aria-selected", active ? "true" : "false");
        });
        panes.forEach((pane) => {
            pane.classList.toggle("is-active", pane.getAttribute("data-mode-pane") === targetMode);
        });

        if (targetMode === "mood" && movieInput && movieIdInput) {
            movieInput.value = "";
            movieIdInput.value = "";
            if (blendIdsInput) blendIdsInput.value = "";
        } else if (targetMode === "blend" && movieInput && movieIdInput) {
            movieInput.value = "";
            movieIdInput.value = "";
            if (moodInput) moodInput.value = "";
        } else if (targetMode === "title") {
            if (blendIdsInput) blendIdsInput.value = "";
            if (moodInput) moodInput.value = "";
        }
    };

    tabs.forEach((tab) => {
        tab.addEventListener("click", () => switchMode(tab.getAttribute("data-mode-tab")));
    });

    document.querySelectorAll("[data-nav-mode]").forEach((navLink) => {
        navLink.addEventListener("click", () => {
            switchMode(navLink.getAttribute("data-nav-mode"));
        });
    });

    // Mood prompt quick pills
    consoleRoot.querySelectorAll("[data-mood-preset]").forEach((pill) => {
        pill.addEventListener("click", () => {
            if (moodInput) {
                switchMode("mood");
                moodInput.value = pill.getAttribute("data-mood-preset") || "";
                moodInput.focus();
            }
        });
    });

    // Collapsible Filters Drawer
    const filtersToggle = consoleRoot.querySelector("[data-filters-toggle]");
    const filtersDrawer = consoleRoot.querySelector("[data-filters-drawer]");
    if (filtersToggle && filtersDrawer) {
        filtersToggle.addEventListener("click", () => {
            const isOpen = filtersDrawer.classList.toggle("is-open");
            filtersToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
        });
    }

    // Inject localStorage exclude_ids & dislike_ids before form submit
    const form = consoleRoot.querySelector("[data-search-form]");
    const excludeInput = consoleRoot.querySelector("[data-exclude-ids-input]");
    const dislikeInput = consoleRoot.querySelector("[data-dislike-ids-input]");
    if (form) {
        form.addEventListener("submit", () => {
            if (excludeInput) {
                const wlIds = shouldExcludeWatchlist() ? getWatchlist().map((m) => m.id) : [];
                excludeInput.value = wlIds.join(",");
            }
            if (dislikeInput) {
                dislikeInput.value = getDislikes().join(",");
            }
        });
    }
}

/* Accessible Keyboard Combobox Autocomplete + "Did you mean?" */
function attachAutocomplete({ input, list, endpoint, onSelect }) {
    if (!input || !list || !endpoint) {
        return;
    }

    let items = [];
    let highlighted = -1;
    let activeController = null;

    const closeDropdown = () => {
        list.classList.remove("is-visible");
        input.setAttribute("aria-expanded", "false");
        highlighted = -1;
    };

    const renderDropdown = (payload) => {
        clearElement(list);
        const results = Array.isArray(payload.items) && payload.items.length
            ? payload.items
            : (payload.movies || []).map((t) => ({ display_title: t, title: t }));
        items = results;
        highlighted = -1;

        if (!results.length && !payload.did_you_mean) {
            closeDropdown();
            return;
        }

        if (payload.did_you_mean) {
            const dymDiv = document.createElement("div");
            dymDiv.className = "ac-dym-header";
            dymDiv.appendChild(document.createTextNode("Did you mean "));
            const strong = document.createElement("strong");
            strong.textContent = payload.did_you_mean.display_title || payload.did_you_mean.title;
            dymDiv.appendChild(strong);
            dymDiv.appendChild(document.createTextNode("?"));
            list.appendChild(dymDiv);
        }

        results.forEach((movie, idx) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "ac-item";
            btn.setAttribute("role", "option");
            btn.setAttribute("data-ac-index", String(idx));

            if (movie.poster_url) {
                const img = document.createElement("img");
                img.src = movie.poster_url;
                img.alt = "";
                img.className = "ac-item__thumb";
                img.loading = "lazy";
                btn.appendChild(img);
            }

            const meta = document.createElement("div");
            meta.className = "ac-item__meta";
            meta.appendChild(buildTextEl("div", "ac-item__title", movie.display_title || movie.title));
            const subParts = [];
            if (movie.year) subParts.push(String(movie.year));
            if (Array.isArray(movie.genres) && movie.genres.length) {
                subParts.push(movie.genres.slice(0, 2).join(", "));
            }
            meta.appendChild(buildTextEl("div", "ac-item__sub", subParts.join(" · ") || "Film"));
            btn.appendChild(meta);

            if (movie.rating) {
                btn.appendChild(buildTextEl("span", "ac-item__rating", `★ ${movie.rating}`));
            }

            btn.addEventListener("pointerdown", (event) => {
                event.preventDefault();
                closeDropdown();
                onSelect(movie);
            });

            list.appendChild(btn);
        });

        list.classList.add("is-visible");
        input.setAttribute("aria-expanded", "true");
    };

    const fetchSuggestions = debounce(async () => {
        const q = input.value.trim();
        if (q.length < 2) {
            clearElement(list);
            closeDropdown();
            return;
        }

        if (activeController) {
            activeController.abort();
        }
        activeController = new AbortController();

        try {
            const resp = await fetch(`${endpoint}?q=${encodeURIComponent(q)}`, {
                signal: activeController.signal,
            });
            if (!resp.ok) {
                return;
            }
            const data = await resp.json();
            renderDropdown(data);
        } catch (err) {
            if (err && err.name !== "AbortError") {
                closeDropdown();
            }
        }
    }, 150);

    input.addEventListener("input", () => {
        const movieIdInput = document.querySelector("[data-movie-id-input]");
        if (movieIdInput && input.hasAttribute("data-autocomplete-input")) {
            movieIdInput.value = "";
        }
        fetchSuggestions();
    });

    input.addEventListener("keydown", (event) => {
        const optionNodes = list.querySelectorAll(".ac-item");
        if (!optionNodes.length || !list.classList.contains("is-visible")) {
            return;
        }

        if (event.key === "ArrowDown") {
            event.preventDefault();
            highlighted = (highlighted + 1) % optionNodes.length;
        } else if (event.key === "ArrowUp") {
            event.preventDefault();
            highlighted = highlighted <= 0 ? optionNodes.length - 1 : highlighted - 1;
        } else if (event.key === "Enter" && highlighted >= 0 && items[highlighted]) {
            event.preventDefault();
            const chosen = items[highlighted];
            closeDropdown();
            onSelect(chosen);
            return;
        } else if (event.key === "Escape") {
            closeDropdown();
            return;
        } else {
            return;
        }

        optionNodes.forEach((node, idx) => {
            node.classList.toggle("is-highlighted", idx === highlighted);
        });
        optionNodes[highlighted]?.scrollIntoView({ block: "nearest" });
    });

    input.addEventListener("blur", () => {
        window.setTimeout(closeDropdown, 160);
    });
}

function initTitleAndBlendAutocompletes() {
    const titleInput = document.querySelector("[data-autocomplete-input]");
    const titleList = document.querySelector("[data-suggestions]");
    const movieIdInput = document.querySelector("[data-movie-id-input]");

    if (titleInput && titleList) {
        attachAutocomplete({
            input: titleInput,
            list: titleList,
            endpoint: titleInput.getAttribute("data-endpoint"),
            onSelect: (movie) => {
                titleInput.value = movie.display_title || movie.title;
                if (movieIdInput && movie.id) {
                    movieIdInput.value = String(movie.id);
                }
                titleInput.focus();
            },
        });
    }

    // Multi-Seed Blend Autocomplete
    const blendInput = document.querySelector("[data-blend-input]");
    const blendList = document.querySelector("[data-blend-suggestions]");
    const blendChips = document.querySelector("[data-blend-chips]");
    const blendHidden = document.querySelector("[data-blend-ids-input]");
    if (!blendInput || !blendList || !blendChips || !blendHidden) {
        return;
    }

    let selectedSeeds = [];

    const syncBlendUI = () => {
        clearElement(blendChips);
        blendHidden.value = selectedSeeds.map((m) => m.id).join(",");

        if (!selectedSeeds.length) {
            blendChips.appendChild(
                buildTextEl("span", "blend-placeholder", "Add 2 to 5 films to compute a hybrid taste blend...")
            );
            return;
        }

        selectedSeeds.forEach((movie) => {
            const chip = document.createElement("span");
            chip.className = "blend-chip";
            chip.appendChild(document.createTextNode(movie.display_title || movie.title));
            const rem = document.createElement("button");
            rem.type = "button";
            rem.className = "blend-chip__remove";
            rem.setAttribute("aria-label", `Remove ${movie.title}`);
            rem.textContent = "×";
            rem.addEventListener("click", () => {
                selectedSeeds = selectedSeeds.filter((s) => s.id !== movie.id);
                syncBlendUI();
            });
            chip.appendChild(rem);
            blendChips.appendChild(chip);
        });
    };

    attachAutocomplete({
        input: blendInput,
        list: blendList,
        endpoint: blendInput.getAttribute("data-endpoint"),
        onSelect: (movie) => {
            if (!movie.id || selectedSeeds.length >= 5 || selectedSeeds.some((s) => s.id === movie.id)) {
                blendInput.value = "";
                return;
            }
            selectedSeeds.push(movie);
            blendInput.value = "";
            syncBlendUI();
            blendInput.focus();
        },
    });
}

/* Non-reloading background catalog warmup status check */
function initWarmupPolling() {
    const consoleRoot = document.querySelector("[data-search-console]");
    const pill = document.querySelector("[data-warmup-pill]");
    const pct = document.querySelector("[data-warmup-pct]");
    if (!consoleRoot || !pill || consoleRoot.getAttribute("data-model-status") === "ready") {
        return;
    }

    const tick = async () => {
        try {
            const resp = await fetch("/api/model-status/");
            const data = await resp.json();
            if (typeof data.progress === "number" && pct) {
                pct.textContent = `${data.progress}%`;
            }
            if (data.loaded) {
                pill.classList.add("is-hidden");
                consoleRoot.setAttribute("data-model-status", "ready");
                return;
            }
            if (data.status === "error") {
                pill.textContent = "Catalog unavailable";
                return;
            }
        } catch {
            // Retry silently
        }
        window.setTimeout(tick, 800);
    };

    tick();
}

/* Horizontal Shelf Rail Scroll Controls */
function initShelfRails() {
    document.querySelectorAll("[data-rail-prev], [data-rail-next]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const isPrev = btn.hasAttribute("data-rail-prev");
            const railId = btn.getAttribute(isPrev ? "data-rail-prev" : "data-rail-next");
            const rail = document.querySelector(`[data-rail="${railId}"]`);
            if (rail) {
                const delta = Math.max(320, rail.clientWidth * 0.78);
                rail.scrollBy({ left: isPrev ? -delta : delta, behavior: "smooth" });
            }
        });
    });
}

/* Interactive Steering Chips & Share Link on Results Page */
function initResultsControls() {
    document.querySelectorAll("[data-steer-param]").forEach((chip) => {
        chip.addEventListener("click", () => {
            const param = chip.getAttribute("data-steer-param");
            const val = chip.getAttribute("data-steer-val");
            if (!param) return;

            const url = new URL(window.location.href);
            if (url.pathname === "/" || url.pathname === "") {
                url.pathname = "/recommendations/";
                const titleEl = document.querySelector(".results-title");
                if (titleEl && !url.searchParams.get("movie") && !url.searchParams.get("movie_id")) {
                    url.searchParams.set("movie", titleEl.textContent.trim());
                }
            }

            if (param === "mode") {
                url.searchParams.set("mode", val);
            } else if (url.searchParams.get(param) === val) {
                url.searchParams.delete(param);
            } else {
                url.searchParams.set(param, val);
            }
            window.location.assign(url.toString());
        });
    });

    const copyBtn = document.querySelector("[data-copy-share-url]");
    if (copyBtn) {
        copyBtn.addEventListener("click", async () => {
            try {
                await navigator.clipboard.writeText(window.location.href);
                copyBtn.textContent = "Link Copied";
                window.setTimeout(() => {
                    copyBtn.textContent = "Copy Share Link";
                }, 1800);
            } catch {
                copyBtn.textContent = "Copy from URL bar";
            }
        });
    }

    // Dislike / "Hide" button updates localStorage & hides card immediately
    document.querySelectorAll("[data-dislike-movie]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const movieId = Number(btn.getAttribute("data-dislike-movie"));
            if (!movieId) return;
            const current = getDislikes();
            if (!current.includes(movieId)) {
                current.push(movieId);
                writeJsonStore(STORAGE_KEYS.dislikes, current.slice(-100));
            }
            const card = btn.closest(".movie-card");
            if (card) {
                card.remove();
            }
        });
    });
}

/* Watchlist Drawer & Session Taste Shelf */
function initWatchlistAndSessionTaste() {
    const drawer = document.querySelector("[data-watchlist-drawer]");
    const countBadge = document.querySelector("[data-watchlist-count]");
    const listWrap = document.querySelector("[data-watchlist-items]");
    const excludeCheckbox = document.querySelector("[data-exclude-watchlist]");

    const syncButtons = () => {
        const wl = getWatchlist();
        const wlIds = new Set(wl.map((m) => Number(m.id)));
        if (countBadge) {
            countBadge.textContent = String(wl.length);
        }
        document.querySelectorAll("[data-watchlist-toggle]").forEach((btn) => {
            const id = Number(btn.getAttribute("data-watchlist-toggle"));
            const saved = wlIds.has(id);
            btn.textContent = saved ? "✓ Saved" : "+ List";
            btn.classList.toggle("btn--active-list", saved);
        });
    };

    const renderDrawer = () => {
        if (!listWrap) return;
        const wl = getWatchlist();
        clearElement(listWrap);

        if (!wl.length) {
            listWrap.appendChild(
                buildTextEl("p", "blend-placeholder", "Save films using '+ List' to build your queue and personalize recommendations.")
            );
            return;
        }

        wl.forEach((movie) => {
            const row = document.createElement("div");
            row.className = "wl-item";

            if (movie.poster) {
                const img = document.createElement("img");
                img.src = movie.poster;
                img.alt = "";
                img.className = "wl-item__img";
                row.appendChild(img);
            }

            const info = document.createElement("div");
            info.className = "wl-item__info";
            const link = document.createElement("a");
            link.href = `/movies/${encodeURIComponent(movie.id)}/`;
            link.className = "wl-item__title";
            link.textContent = movie.title;
            info.appendChild(link);
            info.appendChild(
                buildTextEl("div", "wl-item__sub", `${movie.year || ""} · ★ ${movie.rating || ""}`)
            );
            row.appendChild(info);

            const rmBtn = document.createElement("button");
            rmBtn.type = "button";
            rmBtn.className = "micro-btn";
            rmBtn.textContent = "Remove";
            rmBtn.addEventListener("click", () => {
                const updated = getWatchlist().filter((m) => Number(m.id) !== Number(movie.id));
                writeJsonStore(STORAGE_KEYS.watchlist, updated);
                syncButtons();
                renderDrawer();
            });
            row.appendChild(rmBtn);
            listWrap.appendChild(row);
        });
    };

    const openDrawer = () => {
        if (!drawer) return;
        renderDrawer();
        drawer.classList.add("is-open");
        drawer.setAttribute("aria-hidden", "false");
    };

    const closeDrawer = () => {
        if (!drawer) return;
        drawer.classList.remove("is-open");
        drawer.setAttribute("aria-hidden", "true");
    };

    document.querySelectorAll("[data-watchlist-open]").forEach((btn) => btn.addEventListener("click", openDrawer));
    document.querySelectorAll("[data-watchlist-close]").forEach((btn) => btn.addEventListener("click", closeDrawer));

    if (excludeCheckbox) {
        excludeCheckbox.checked = shouldExcludeWatchlist();
        excludeCheckbox.addEventListener("change", () => {
            writeJsonStore(STORAGE_KEYS.excludeWatchlist, excludeCheckbox.checked);
        });
    }

    document.querySelector("[data-watchlist-recommend]")?.addEventListener("click", () => {
        const wl = getWatchlist().slice(0, 5);
        if (!wl.length) return;
        const ids = wl.map((m) => m.id).join(",");
        const ex = shouldExcludeWatchlist() ? `&exclude_ids=${encodeURIComponent(getWatchlist().map((m) => m.id).join(","))}` : "";
        window.location.assign(`/recommendations/?blend_ids=${encodeURIComponent(ids)}${ex}`);
    });

    document.querySelector("[data-watchlist-export]")?.addEventListener("click", () => {
        const blob = new Blob([JSON.stringify(getWatchlist(), null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "cinematch-watchlist.json";
        a.click();
        URL.revokeObjectURL(url);
    });

    document.querySelector("[data-watchlist-clear]")?.addEventListener("click", () => {
        writeJsonStore(STORAGE_KEYS.watchlist, []);
        syncButtons();
        renderDrawer();
    });

    // Global delegated toggle for "+ List" buttons
    document.addEventListener("click", (event) => {
        const btn = event.target instanceof Element ? event.target.closest("[data-watchlist-toggle]") : null;
        if (!btn) return;
        const container = btn.closest("[data-movie-id]") || btn;
        const id = Number(btn.getAttribute("data-watchlist-toggle") || container.getAttribute("data-movie-id"));
        if (!id) return;

        const wl = getWatchlist();
        const exists = wl.some((m) => Number(m.id) === id);
        const updated = exists
            ? wl.filter((m) => Number(m.id) !== id)
            : [
                {
                    id,
                    title: container.getAttribute("data-movie-title") || `Film #${id}`,
                    poster: container.getAttribute("data-movie-poster") || "",
                    year: container.getAttribute("data-movie-year") || "",
                    rating: container.getAttribute("data-movie-rating") || "",
                },
                ...wl,
            ];
        writeJsonStore(STORAGE_KEYS.watchlist, updated);
        syncButtons();
        renderDrawer();
    });

    syncButtons();
    loadSessionTasteShelf();
}

async function loadSessionTasteShelf() {
    const shelf = document.querySelector("[data-session-shelf]");
    const rail = document.querySelector("[data-session-rail]");
    if (!shelf || !rail) return;

    const wl = getWatchlist();
    if (!wl.length) return;

    const seedIds = wl.slice(0, 5).map((m) => m.id).join(",");
    const dislikes = getDislikes().join(",");
    const excludeIds = wl.map((m) => m.id).join(",");

    try {
        const params = new URLSearchParams({
            blend_ids: seedIds,
            dislike_ids: dislikes,
            exclude_ids: excludeIds,
            count: "12",
        });
        const resp = await fetch(`/api/v1/taste-recommendations/?${params.toString()}`);
        if (!resp.ok) return;
        const data = await resp.json();
        const recs = Array.isArray(data.recommendations) ? data.recommendations : [];
        if (!recs.length) return;

        clearElement(rail);
        recs.forEach((item) => {
            const card = document.createElement("article");
            card.className = "rail-card";
            card.setAttribute("data-movie-id", String(item.id));
            card.setAttribute("data-movie-title", item.display_title);
            card.setAttribute("data-movie-poster", item.poster_thumb || "");
            card.setAttribute("data-movie-year", item.release_date || "");
            card.setAttribute("data-movie-rating", String(item.rating_num || ""));

            const link = document.createElement("a");
            link.href = `/recommendations/?movie_id=${encodeURIComponent(item.id)}`;
            const frame = document.createElement("div");
            frame.className = "poster-frame poster-frame--2x3";
            if (item.poster_url) {
                const img = document.createElement("img");
                img.src = item.poster_url;
                img.alt = item.display_title;
                img.loading = "lazy";
                img.className = "poster-img";
                frame.appendChild(img);
            } else {
                const fb = document.createElement("div");
                fb.className = "poster-fallback";
                fb.appendChild(buildTextEl("span", "", item.title));
                frame.appendChild(fb);
            }
            frame.appendChild(buildTextEl("span", "poster-badge poster-badge--match", `${item.match_pct}% Match`));
            frame.appendChild(buildTextEl("span", "poster-badge poster-badge--rating", `★ ${item.rating_num}`));
            link.appendChild(frame);
            card.appendChild(link);

            const meta = document.createElement("div");
            meta.className = "rail-card__meta";
            const h3 = document.createElement("h3");
            h3.className = "rail-card__title";
            const titleLink = document.createElement("a");
            titleLink.href = `/movies/${encodeURIComponent(item.id)}/`;
            titleLink.textContent = item.display_title;
            h3.appendChild(titleLink);
            meta.appendChild(h3);
            meta.appendChild(buildTextEl("p", "rail-card__sub", `${item.release_date} · ${item.language}`));
            card.appendChild(meta);
            rail.appendChild(card);
        });
        shelf.classList.remove("is-hidden");
    } catch {
        // Non-blocking optional shelf
    }
}

/* Quick Movie Detail Slide-Over Modal */
function initDetailModal() {
    const modal = document.querySelector("[data-detail-modal]");
    const body = document.querySelector("[data-modal-body]");
    if (!modal || !body) return;

    const closeModal = () => {
        modal.classList.remove("is-open");
        modal.setAttribute("aria-hidden", "true");
    };

    document.querySelectorAll("[data-modal-close]").forEach((btn) => btn.addEventListener("click", closeModal));
    document.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && modal.classList.contains("is-open")) {
            closeModal();
        }
    });

    document.addEventListener("click", async (event) => {
        const trigger = event.target instanceof Element ? event.target.closest("[data-detail-open]") : null;
        if (!trigger) return;
        const tmdbId = trigger.getAttribute("data-detail-open");
        if (!tmdbId) return;

        clearElement(body);
        body.appendChild(buildTextEl("p", "results-sub", "Loading film details..."));
        modal.classList.add("is-open");
        modal.setAttribute("aria-hidden", "false");

        try {
            const resp = await fetch(`/api/v1/movies/${encodeURIComponent(tmdbId)}/`);
            if (!resp.ok) {
                clearElement(body);
                body.appendChild(buildTextEl("p", "results-sub", "Details unavailable right now."));
                return;
            }
            const data = await resp.json();
            const m = data.movie;
            clearElement(body);

            const layout = document.createElement("div");
            layout.className = "modal-movie";

            if (m.poster_url) {
                const img = document.createElement("img");
                img.src = m.poster_url;
                img.alt = m.display_title;
                img.className = "modal-movie__poster";
                layout.appendChild(img);
            }

            const info = document.createElement("div");
            const h2 = buildTextEl("h2", "results-title", m.display_title);
            h2.id = "modal-movie-title";
            info.appendChild(h2);
            if (m.tagline) {
                info.appendChild(buildTextEl("p", "detail-tagline", `"${m.tagline}"`));
            }
            const metaLine = [m.release_date, m.runtime ? `${m.runtime} min` : null, `★ ${m.rating}`, m.production]
                .filter(Boolean)
                .join(" · ");
            info.appendChild(buildTextEl("p", "results-sub", metaLine));

            const creditBits = [];
            if (Array.isArray(m.directors) && m.directors.length) {
                creditBits.push(`Directed by ${m.directors.slice(0, 2).join(", ")}`);
            }
            if (Array.isArray(m.cast) && m.cast.length) {
                creditBits.push(`Starring ${m.cast.slice(0, 3).join(", ")}`);
            }
            if (creditBits.length) {
                info.appendChild(buildTextEl("p", "results-sub", creditBits.join(" · ")));
            }

            const tags = document.createElement("div");
            tags.className = "genre-tags";
            (m.genres || []).forEach((g) => tags.appendChild(buildTextEl("span", "genre-tag", g)));
            info.appendChild(tags);

            info.appendChild(buildTextEl("p", "detail-overview", m.overview));

            const actions = document.createElement("div");
            actions.className = "modal-movie__actions";
            const simLink = document.createElement("a");
            simLink.href = `/recommendations/?movie_id=${encodeURIComponent(m.id)}`;
            simLink.className = "btn btn--primary btn--sm";
            simLink.textContent = "Find Similar Films";
            actions.appendChild(simLink);

            const fullLink = document.createElement("a");
            fullLink.href = `/movies/${encodeURIComponent(m.id)}/`;
            fullLink.className = "btn btn--surface btn--sm";
            fullLink.textContent = "Full Page";
            actions.appendChild(fullLink);

            if (m.imdb_link) {
                const imdb = document.createElement("a");
                imdb.href = m.imdb_link;
                imdb.target = "_blank";
                imdb.rel = "noopener noreferrer";
                imdb.className = "btn btn--ghost btn--sm";
                imdb.textContent = "IMDb";
                actions.appendChild(imdb);
            }

            info.appendChild(actions);
            layout.appendChild(info);
            body.appendChild(layout);
        } catch {
            clearElement(body);
            body.appendChild(buildTextEl("p", "results-sub", "Could not fetch movie details."));
        }
    });
}

document.addEventListener("DOMContentLoaded", () => {
    initPosterErrorFallback();
    initSearchConsole();
    initTitleAndBlendAutocompletes();
    initWarmupPolling();
    initShelfRails();
    initResultsControls();
    initWatchlistAndSessionTaste();
    initDetailModal();
});

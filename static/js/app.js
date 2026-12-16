/* CineMatch v3.1 Frontend Controller (CSP-safe, zero innerHTML XSS sinks) */

const STORAGE_KEYS = {
    watchlist: "cinematch_watchlist_v3",
    dislikes: "cinematch_dislikes_v3",
    excludeWatchlist: "cinematch_exclude_wl_v3",
    recent: "cinematch_recent_v3",
};

const HERO_ROTATIONS = [
    {
        headline: "Find Your Next Film Obsession",
        quote: "Great movies stay with you long after the final credits fade.",
        cite: "Cinema Discovery Across Over a Million Titles",
    },
    {
        headline: "Blend Favorites Into Something New",
        quote: "Do not go gentle into that good night; rage, rage against the dying of the light.",
        cite: "Interstellar (2014)",
    },
    {
        headline: "Turn Tonight\u2019s Mood Into a Watchlist",
        quote: "Once you\u2019ve met someone you never really forget them.",
        cite: "Spirited Away (2001)",
    },
    {
        headline: "Hidden Gems & Enduring Classics",
        quote: "Here\u2019s looking at you, kid.",
        cite: "Casablanca (1942)",
    },
    {
        headline: "Search by Story, Director, or Feeling",
        quote: "Carpe diem. Seize the day, boys. Make your lives extraordinary.",
        cite: "Dead Poets Society (1989)",
    },
];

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

function readJsonScript(id) {
    const el = document.getElementById(id);
    if (!el || !el.textContent) return null;
    try {
        return JSON.parse(el.textContent);
    } catch {
        return null;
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

/* Non-intrusive toast feedback */
function showToast(message) {
    const region = document.querySelector("[data-toast-region]");
    if (!region || !message) return;
    while (region.children.length >= 3) {
        region.removeChild(region.firstChild);
    }
    const toast = buildTextEl("div", "toast", message);
    region.appendChild(toast);
    window.setTimeout(() => {
        toast.remove();
    }, 2600);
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
                fallback.appendChild(buildTextEl("span", "", titleText));
                parent.prepend(fallback);
            }
        },
        true
    );
}

/* Rotating Catalog Spotlight Backdrop & Curated Cinema Quotes */
function initHeroSpotlightAndQuotes() {
    const spots = readJsonScript("spotlight-pool");
    const imgA = document.querySelector("[data-spotlight-img-a]");
    const imgB = document.querySelector("[data-spotlight-img-b]");
    const linkEl = document.querySelector("[data-spotlight-link]");
    const titleEl = document.querySelector("[data-spotlight-title]");
    const yearEl = document.querySelector("[data-spotlight-year]");
    const ratingEl = document.querySelector("[data-spotlight-rating]");
    const headlineEl = document.querySelector("[data-hero-headline]");
    const quoteWrap = document.querySelector("[data-hero-quote-wrap]");
    const quoteTextEl = document.querySelector("[data-hero-quote]");
    const quoteCiteEl = document.querySelector("[data-hero-quote-cite]");
    const heroSection = document.getElementById("search-console");

    const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let spotIndex = 0;
    let quoteIndex = Math.floor(Math.random() * HERO_ROTATIONS.length);
    let activeLayerA = true;
    let paused = false;

    const applySpotlight = (idx) => {
        if (!Array.isArray(spots) || !spots.length) return;
        spotIndex = (idx + spots.length) % spots.length;
        const s = spots[spotIndex];
        if (!s) return;

        if (linkEl && s.id) {
            linkEl.href = `/recommendations/?movie_id=${encodeURIComponent(s.id)}`;
        }
        if (titleEl) titleEl.textContent = s.title || s.display_title || "";
        if (yearEl) yearEl.textContent = s.release_date || "";
        if (ratingEl) ratingEl.textContent = s.rating_num ? `★ ${s.rating_num}` : "";

        if (s.backdrop_url && imgA && imgB) {
            const nextImg = activeLayerA ? imgB : imgA;
            const curImg = activeLayerA ? imgA : imgB;
            if (curImg.getAttribute("src") !== s.backdrop_url) {
                const loader = new Image();
                loader.onload = () => {
                    nextImg.src = s.backdrop_url;
                    nextImg.classList.add("is-visible");
                    curImg.classList.remove("is-visible");
                    activeLayerA = !activeLayerA;
                };
                loader.src = s.backdrop_url;
            }
        }
        // Preload upcoming backdrop cleanly
        const upcoming = spots[(spotIndex + 1) % spots.length];
        if (upcoming && upcoming.backdrop_url) {
            const preload = new Image();
            preload.src = upcoming.backdrop_url;
        }
    };

    const applyQuote = (idx, animate) => {
        if (!quoteTextEl || !quoteCiteEl || !headlineEl) return;
        quoteIndex = (idx + HERO_ROTATIONS.length) % HERO_ROTATIONS.length;
        const item = HERO_ROTATIONS[quoteIndex];
        if (!item) return;

        const commit = () => {
            headlineEl.textContent = item.headline;
            quoteTextEl.textContent = `“${item.quote}”`;
            quoteCiteEl.textContent = item.cite;
            headlineEl.classList.remove("is-fading");
            if (quoteWrap) quoteWrap.classList.remove("is-fading");
        };

        if (!animate || reduceMotion) {
            commit();
            return;
        }
        headlineEl.classList.add("is-fading");
        if (quoteWrap) quoteWrap.classList.add("is-fading");
        window.setTimeout(commit, 240);
    };

    // Start on a dynamic initial quote each load
    applyQuote(quoteIndex, false);

    document.querySelector("[data-spotlight-prev]")?.addEventListener("click", () => {
        applySpotlight(spotIndex - 1);
    });
    document.querySelector("[data-spotlight-next]")?.addEventListener("click", () => {
        applySpotlight(spotIndex + 1);
    });

    if (heroSection) {
        heroSection.addEventListener("mouseenter", () => {
            paused = true;
        });
        heroSection.addEventListener("mouseleave", () => {
            paused = false;
        });
    }

    if (!reduceMotion && ((Array.isArray(spots) && spots.length > 1) || HERO_ROTATIONS.length > 1)) {
        window.setInterval(() => {
            if (paused || document.hidden) return;
            if (Array.isArray(spots) && spots.length > 1) {
                applySpotlight(spotIndex + 1);
            }
            applyQuote(quoteIndex + 1, true);
        }, 6800);
    }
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

    // Surprise Me button picks a curated spotlight or shelf film at random
    const surpriseBtn = consoleRoot.querySelector("[data-surprise-me]");
    if (surpriseBtn) {
        surpriseBtn.addEventListener("click", () => {
            const pool = new Set();
            const spots = readJsonScript("spotlight-pool") || [];
            spots.forEach((s) => s && s.id && pool.add(Number(s.id)));
            document.querySelectorAll(".rail-card[data-movie-id]").forEach((el) => {
                const id = Number(el.getAttribute("data-movie-id"));
                if (id) pool.add(id);
            });
            const ids = pool.size ? Array.from(pool) : [27205, 157336, 496243, 129, 680, 155, 238, 120, 603, 550];
            const picked = ids[Math.floor(Math.random() * ids.length)];
            window.location.assign(`/recommendations/?movie_id=${encodeURIComponent(picked)}`);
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

    // Keyboard shortcut `/` focuses active search box cleanly
    document.addEventListener("keydown", (event) => {
        if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey) return;
        const active = document.activeElement;
        if (active && ["INPUT", "TEXTAREA", "SELECT"].includes(active.tagName)) return;
        event.preventDefault();
        const visibleInput = consoleRoot.querySelector(".console-pane.is-active input[type='text']");
        if (visibleInput) {
            visibleInput.focus();
            visibleInput.scrollIntoView({ behavior: "smooth", block: "center" });
        }
    });
}

/* Recent Explorations History (`localStorage`) */
function initRecentExplorations() {
    const queryCtx = readJsonScript("results-query-context");
    if (queryCtx && queryCtx.label && queryCtx.url && String(queryCtx.url).startsWith("/")) {
        const list = readJsonStore(STORAGE_KEYS.recent, []);
        const entry = {
            label: String(queryCtx.label).slice(0, 48),
            url: String(queryCtx.url),
        };
        const updated = [entry, ...list.filter((r) => r.label !== entry.label)].slice(0, 5);
        writeJsonStore(STORAGE_KEYS.recent, updated);
    }

    const recentBar = document.querySelector("[data-recent-bar]");
    const recentChips = document.querySelector("[data-recent-chips]");
    if (!recentBar || !recentChips) return;

    const renderRecent = () => {
        const items = readJsonStore(STORAGE_KEYS.recent, []);
        clearElement(recentChips);
        if (!items.length) {
            recentBar.classList.add("is-hidden");
            return;
        }
        items.forEach((item) => {
            if (!item || typeof item.url !== "string" || !item.url.startsWith("/")) return;
            const link = document.createElement("a");
            link.href = item.url;
            link.className = "recent-chip";
            link.textContent = item.label;
            recentChips.appendChild(link);
        });
        const clearBtn = document.createElement("button");
        clearBtn.type = "button";
        clearBtn.className = "recent-chip__clear";
        clearBtn.textContent = "Clear";
        clearBtn.addEventListener("click", () => {
            writeJsonStore(STORAGE_KEYS.recent, []);
            renderRecent();
        });
        recentChips.appendChild(clearBtn);
        recentBar.classList.remove("is-hidden");
    };

    renderRecent();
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
                pill.textContent = "Catalog Unavailable";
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

/* Inline Read More / Show Less toggles on Movie Card Synopses */
function syncSynopsisToggleVisibility(scope) {
    const root = scope || document;
    window.requestAnimationFrame(() => {
        root.querySelectorAll("[data-synopsis-wrap]").forEach((wrap) => {
            const textEl = wrap.querySelector("[data-synopsis-text]");
            const btn = wrap.querySelector("[data-synopsis-toggle]");
            if (!textEl || !btn) return;
            if (textEl.classList.contains("is-expanded")) return;
            const clipped = textEl.scrollHeight > textEl.clientHeight + 2;
            btn.classList.toggle("is-hidden", !clipped);
        });
    });
}

function initSynopsisToggles() {
    syncSynopsisToggleVisibility(document);
    document.addEventListener("click", (event) => {
        const toggle = event.target instanceof Element ? event.target.closest("[data-synopsis-toggle]") : null;
        if (!toggle) return;
        const wrap = toggle.closest("[data-synopsis-wrap]");
        const textEl = wrap ? wrap.querySelector("[data-synopsis-text]") : null;
        if (!textEl) return;
        const expanded = textEl.classList.toggle("is-expanded");
        toggle.textContent = expanded ? "Show Less" : "Read More";
        toggle.setAttribute("aria-expanded", expanded ? "true" : "false");
    });
}

/* Build a CSP-safe Movie Card Node for "Show More" Pagination */
function buildResultCardNode(movie) {
    const article = document.createElement("article");
    article.className = "movie-card";
    article.setAttribute("data-movie-id", String(movie.id));
    article.setAttribute("data-movie-title", movie.display_title || movie.title);
    article.setAttribute("data-movie-poster", movie.poster_thumb || "");
    article.setAttribute("data-movie-year", movie.release_date || "");
    article.setAttribute("data-movie-rating", String(movie.rating_num || ""));

    const posterLink = document.createElement("a");
    posterLink.href = `/movies/${encodeURIComponent(movie.id)}/`;
    posterLink.className = "movie-card__poster-wrap";
    const frame = document.createElement("div");
    frame.className = "poster-frame poster-frame--2x3";
    if (movie.poster_url) {
        const img = document.createElement("img");
        img.src = movie.poster_url;
        img.alt = movie.display_title || movie.title;
        img.loading = "lazy";
        img.decoding = "async";
        img.className = "poster-img";
        frame.appendChild(img);
    } else {
        const fb = document.createElement("div");
        fb.className = "poster-fallback";
        fb.appendChild(buildTextEl("span", "", movie.title));
        frame.appendChild(fb);
    }
    posterLink.appendChild(frame);
    article.appendChild(posterLink);

    const body = document.createElement("div");
    body.className = "movie-card__body";

    const scoreRow = document.createElement("div");
    scoreRow.className = "movie-card__score-row";
    scoreRow.appendChild(buildTextEl("span", "card-rank", `#${movie.rank}`));
    scoreRow.appendChild(buildTextEl("span", "card-match", `${movie.match_pct}% Match`));
    scoreRow.appendChild(buildTextEl("span", "card-rating star-inline", `★ ${movie.rating_num}`));
    body.appendChild(scoreRow);

    const head = document.createElement("div");
    head.className = "movie-card__head";
    const h2 = document.createElement("h2");
    h2.className = "movie-card__title";
    const titleAnchor = document.createElement("a");
    titleAnchor.href = `/movies/${encodeURIComponent(movie.id)}/`;
    titleAnchor.textContent = movie.display_title || movie.title;
    h2.appendChild(titleAnchor);
    head.appendChild(h2);

    const metaParts = [movie.release_date];
    if (movie.runtime) metaParts.push(`${movie.runtime} min`);
    metaParts.push(movie.language_label || movie.language);
    if (movie.votes) metaParts.push(`${movie.votes} Votes`);
    if (Array.isArray(movie.directors) && movie.directors.length) {
        metaParts.push(`Dir. ${movie.directors[0]}`);
    }
    head.appendChild(buildTextEl("p", "movie-card__meta", metaParts.filter(Boolean).join(" · ")));
    body.appendChild(head);

    if (Array.isArray(movie.match_reasons) && movie.match_reasons.length) {
        const reasonsDiv = document.createElement("div");
        reasonsDiv.className = "match-reasons";
        movie.match_reasons.forEach((r) => reasonsDiv.appendChild(buildTextEl("span", "reason-tag", r)));
        body.appendChild(reasonsDiv);
    }

    if (Array.isArray(movie.genres) && movie.genres.length) {
        body.appendChild(buildTextEl("p", "genre-line", movie.genres.slice(0, 3).join(" · ")));
    }

    const fullOverview = movie.overview || movie.description || "";
    const synWrap = document.createElement("div");
    synWrap.className = "synopsis-wrap";
    synWrap.setAttribute("data-synopsis-wrap", "");
    const synP = buildTextEl("p", "movie-card__synopsis", fullOverview);
    synP.setAttribute("data-synopsis-text", "");
    synWrap.appendChild(synP);
    if (fullOverview.length > 150) {
        const toggle = buildTextEl("button", "synopsis-toggle", "Read More");
        toggle.type = "button";
        toggle.setAttribute("data-synopsis-toggle", "");
        toggle.setAttribute("aria-expanded", "false");
        synWrap.appendChild(toggle);
    }
    body.appendChild(synWrap);

    const actions = document.createElement("div");
    actions.className = "movie-card__actions";
    const moreLike = document.createElement("a");
    moreLike.href = `/recommendations/?movie_id=${encodeURIComponent(movie.id)}`;
    moreLike.className = "btn btn--primary btn--sm";
    moreLike.textContent = "More Like This";
    actions.appendChild(moreLike);

    const detailBtn = buildTextEl("button", "btn btn--surface btn--sm", "Details");
    detailBtn.type = "button";
    detailBtn.setAttribute("data-detail-open", String(movie.id));
    actions.appendChild(detailBtn);

    const listBtn = buildTextEl("button", "btn btn--ghost btn--sm", "+ List");
    listBtn.type = "button";
    listBtn.setAttribute("data-watchlist-toggle", String(movie.id));
    actions.appendChild(listBtn);

    const hideBtn = buildTextEl("button", "btn btn--ghost btn--sm", "Hide");
    hideBtn.type = "button";
    hideBtn.setAttribute("data-dislike-movie", String(movie.id));
    hideBtn.title = "Hide and steer away from similar films";
    actions.appendChild(hideBtn);
    body.appendChild(actions);

    const ext = document.createElement("div");
    ext.className = "movie-card__ext";
    if (movie.google_search) {
        const gLink = document.createElement("a");
        gLink.href = movie.google_search;
        gLink.target = "_blank";
        gLink.rel = "noopener noreferrer";
        gLink.textContent = "Google";
        ext.appendChild(gLink);
    }
    if (movie.imdb_link) {
        const iLink = document.createElement("a");
        iLink.href = movie.imdb_link;
        iLink.target = "_blank";
        iLink.rel = "noopener noreferrer";
        iLink.textContent = "IMDb";
        ext.appendChild(iLink);
    }
    body.appendChild(ext);

    article.appendChild(body);
    return article;
}

/* Interactive Steering Chips, Load More (up to 30), Share Link & Dislikes */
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
                showToast("Shareable recommendation link copied");
                window.setTimeout(() => {
                    copyBtn.textContent = "Copy Share Link";
                }, 1800);
            } catch {
                copyBtn.textContent = "Copy From URL Bar";
            }
        });
    }

    const updateShownCount = () => {
        const grid = document.querySelector("[data-results-grid]");
        const counter = document.querySelector("[data-shown-count]");
        if (grid && counter) {
            counter.textContent = String(grid.querySelectorAll(".movie-card").length);
        }
    };

    // Delegated Dislike / "Hide" handler works on both initial and "Show More" cards
    document.addEventListener("click", (event) => {
        const btn = event.target instanceof Element ? event.target.closest("[data-dislike-movie]") : null;
        if (!btn) return;
        const movieId = Number(btn.getAttribute("data-dislike-movie"));
        if (!movieId) return;
        const current = getDislikes();
        if (!current.includes(movieId)) {
            current.push(movieId);
            writeJsonStore(STORAGE_KEYS.dislikes, current.slice(-100));
        }
        const card = btn.closest(".movie-card");
        const title = card ? card.getAttribute("data-movie-title") : "";
        if (card) {
            card.remove();
            updateShownCount();
        }
        showToast(title ? `Hidden ${title} from future picks` : "Film hidden");
    });

    // "Show More Similar Films (Up to 30)" Pagination
    const loadMoreBtn = document.querySelector("[data-load-more]");
    const paginationWrap = document.querySelector("[data-pagination-wrap]");
    const grid = document.querySelector("[data-results-grid]");
    const queryCtx = readJsonScript("results-query-context");
    if (loadMoreBtn && grid && queryCtx) {
        loadMoreBtn.addEventListener("click", async () => {
            const existingCards = grid.querySelectorAll(".movie-card");
            const existingIds = new Set(
                Array.from(existingCards).map((el) => Number(el.getAttribute("data-movie-id")))
            );
            const currentCount = existingCards.length;
            const remaining = Math.min(15, Math.max(0, 30 - currentCount));
            if (!remaining) {
                paginationWrap?.remove();
                return;
            }

            loadMoreBtn.disabled = true;
            loadMoreBtn.textContent = "Loading More Films...";

            const params = new URLSearchParams();
            if (queryCtx.movie_id) params.set("movie_id", String(queryCtx.movie_id));
            else if (queryCtx.movie) params.set("movie", String(queryCtx.movie));
            if (queryCtx.mood) params.set("mood", String(queryCtx.mood));
            if (queryCtx.blend_ids) params.set("blend_ids", String(queryCtx.blend_ids));
            if (queryCtx.mode) params.set("mode", String(queryCtx.mode));
            if (queryCtx.genres) params.set("genres", String(queryCtx.genres));
            if (queryCtx.min_rating !== null && queryCtx.min_rating !== undefined) {
                params.set("min_rating", String(queryCtx.min_rating));
            }
            if (queryCtx.min_year) params.set("min_year", String(queryCtx.min_year));
            if (queryCtx.max_year) params.set("max_year", String(queryCtx.max_year));
            if (queryCtx.max_runtime) params.set("max_runtime", String(queryCtx.max_runtime));
            if (queryCtx.language) params.set("language", String(queryCtx.language));
            if (queryCtx.exclude_same_company) params.set("exclude_same_company", "true");
            if (queryCtx.exclude_ids) params.set("exclude_ids", String(queryCtx.exclude_ids));
            const combinedDislikes = Array.from(
                new Set([
                    ...(queryCtx.dislike_ids ? String(queryCtx.dislike_ids).split(",").map(Number).filter(Boolean) : []),
                    ...getDislikes(),
                ])
            );
            if (combinedDislikes.length) params.set("dislike_ids", combinedDislikes.join(","));
            params.set("offset", String(currentCount));
            params.set("count", String(remaining));

            try {
                const resp = await fetch(`/api/v1/recommendations/?${params.toString()}`);
                if (!resp.ok) {
                    throw new Error("Load failed");
                }
                const data = await resp.json();
                const recs = Array.isArray(data.recommendations) ? data.recommendations : [];
                let added = 0;
                recs.forEach((movie) => {
                    if (!movie || !movie.id || existingIds.has(Number(movie.id))) return;
                    if (grid.querySelectorAll(".movie-card").length >= 30) return;
                    existingIds.add(Number(movie.id));
                    grid.appendChild(buildResultCardNode(movie));
                    added += 1;
                });

                updateShownCount();
                syncWatchlistButtons();
                syncSynopsisToggleVisibility(grid);

                const totalNow = grid.querySelectorAll(".movie-card").length;
                if (totalNow >= 30 || !data.has_more || added === 0) {
                    paginationWrap?.remove();
                } else {
                    loadMoreBtn.disabled = false;
                    loadMoreBtn.textContent = `Show More Recommendations (Showing ${totalNow} of 30)`;
                }
                if (added > 0) {
                    showToast(`Loaded ${added} more films`);
                }
            } catch {
                loadMoreBtn.disabled = false;
                loadMoreBtn.textContent = "Retry Loading More Films";
                showToast("Could not load additional recommendations");
            }
        });
    }
}

function syncWatchlistButtons() {
    const wl = getWatchlist();
    const wlIds = new Set(wl.map((m) => Number(m.id)));
    const countBadge = document.querySelector("[data-watchlist-count]");
    if (countBadge) {
        countBadge.textContent = String(wl.length);
    }
    document.querySelectorAll("[data-watchlist-toggle]").forEach((btn) => {
        const id = Number(btn.getAttribute("data-watchlist-toggle"));
        const saved = wlIds.has(id);
        btn.textContent = saved ? "✓ Saved" : "+ List";
        btn.classList.toggle("btn--active-list", saved);
    });
}

/* Watchlist Drawer & Session Taste Shelf */
function initWatchlistAndSessionTaste() {
    const drawer = document.querySelector("[data-watchlist-drawer]");
    const listWrap = document.querySelector("[data-watchlist-items]");
    const excludeCheckbox = document.querySelector("[data-exclude-watchlist]");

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
                syncWatchlistButtons();
                renderDrawer();
                showToast(`Removed ${movie.title} from My List`);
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
        showToast("Watchlist exported as JSON");
    });

    document.querySelector("[data-watchlist-clear]")?.addEventListener("click", () => {
        writeJsonStore(STORAGE_KEYS.watchlist, []);
        syncWatchlistButtons();
        renderDrawer();
        showToast("Watchlist cleared");
    });

    // Global delegated toggle for "+ List" buttons
    document.addEventListener("click", (event) => {
        const btn = event.target instanceof Element ? event.target.closest("[data-watchlist-toggle]") : null;
        if (!btn) return;
        const container = btn.closest("[data-movie-id]") || btn;
        const id = Number(btn.getAttribute("data-watchlist-toggle") || container.getAttribute("data-movie-id"));
        if (!id) return;

        const title = container.getAttribute("data-movie-title") || `Film #${id}`;
        const wl = getWatchlist();
        const exists = wl.some((m) => Number(m.id) === id);
        const updated = exists
            ? wl.filter((m) => Number(m.id) !== id)
            : [
                {
                    id,
                    title,
                    poster: container.getAttribute("data-movie-poster") || "",
                    year: container.getAttribute("data-movie-year") || "",
                    rating: container.getAttribute("data-movie-rating") || "",
                },
                ...wl,
            ];
        writeJsonStore(STORAGE_KEYS.watchlist, updated);
        syncWatchlistButtons();
        renderDrawer();
        showToast(exists ? `Removed ${title} from My List` : `Saved ${title} to My List`);
    });

    syncWatchlistButtons();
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

            const sub = document.createElement("p");
            sub.className = "rail-card__sub";
            sub.appendChild(buildTextEl("span", "star-inline", `★ ${item.rating_num}`));
            sub.appendChild(document.createTextNode(` · ${item.release_date} · ${item.match_pct}% Match`));
            meta.appendChild(sub);

            const actRow = document.createElement("div");
            actRow.className = "rail-card__actions";
            const simA = document.createElement("a");
            simA.href = `/recommendations/?movie_id=${encodeURIComponent(item.id)}`;
            simA.className = "micro-link";
            simA.textContent = "Similar Films";
            actRow.appendChild(simA);
            const detBtn = buildTextEl("button", "micro-btn", "Details");
            detBtn.type = "button";
            detBtn.setAttribute("data-detail-open", String(item.id));
            actRow.appendChild(detBtn);
            meta.appendChild(actRow);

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
        body.appendChild(buildTextEl("p", "results-sub", "Loading Film Details..."));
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
    initHeroSpotlightAndQuotes();
    initSearchConsole();
    initRecentExplorations();
    initTitleAndBlendAutocompletes();
    initWarmupPolling();
    initShelfRails();
    initSynopsisToggles();
    initResultsControls();
    initWatchlistAndSessionTaste();
    initDetailModal();
});

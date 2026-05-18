function debounce(fn, delay) {
    let timer = null;
    return (...args) => {
        window.clearTimeout(timer);
        timer = window.setTimeout(() => fn(...args), delay);
    };
}

function initRevealAnimations() {
    const items = document.querySelectorAll("[data-reveal]");
    if (!items.length || !("IntersectionObserver" in window)) {
        items.forEach((item) => item.classList.add("is-visible"));
        return;
    }

    const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (entry.isIntersecting) {
                entry.target.classList.add("is-visible");
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.18 });

    items.forEach((item) => observer.observe(item));
}

function initAutocomplete() {
    const input = document.querySelector("[data-autocomplete-input]");
    const list = document.querySelector("[data-suggestions]");
    const endpoint = input ? input.getAttribute("data-endpoint") : null;
    if (!input || !list || !endpoint) {
        return;
    }

    const renderSuggestions = (movies) => {
        list.innerHTML = "";
        if (!movies.length) {
            list.classList.remove("is-visible");
            return;
        }

        movies.forEach((title) => {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "suggestion-item";
            button.innerHTML = `<span>${title}</span><span class="suggestion-item__hint">Select</span>`;
            const applySuggestion = (event) => {
                event.preventDefault();
                input.value = title;
                list.classList.remove("is-visible");
                input.focus();
            };
            button.addEventListener("pointerdown", applySuggestion);
            button.addEventListener("mousedown", applySuggestion);
            button.addEventListener("click", applySuggestion);
            list.appendChild(button);
        });

        list.classList.add("is-visible");
    };

    const loadSuggestions = debounce(async () => {
        const query = input.value.trim();
        if (query.length < 2) {
            renderSuggestions([]);
            return;
        }

        try {
            const response = await fetch(`${endpoint}?q=${encodeURIComponent(query)}`);
            const data = await response.json();
            renderSuggestions(Array.isArray(data.movies) ? data.movies : []);
        } catch (error) {
            renderSuggestions([]);
        }
    }, 180);

    input.addEventListener("input", loadSuggestions);
    input.addEventListener("focus", loadSuggestions);
    input.addEventListener("blur", () => {
        window.setTimeout(() => list.classList.remove("is-visible"), 140);
    });
}

function initModelLoading() {
    const overlay = document.querySelector("[data-loading-overlay]");
    const badge = document.querySelector("[data-model-badge]");
    const progressBar = document.querySelector("[data-loading-progress]");
    const progressText = document.querySelector("[data-loading-text]");
    const shell = document.body;

    if (!overlay || !badge) {
        return;
    }

    const readyNow = badge.getAttribute("data-state") === "ready";
    if (readyNow) {
        overlay.classList.add("is-hidden");
        shell.classList.remove("is-loading");
        return;
    }

    shell.classList.add("is-loading");

    const pollStatus = async () => {
        try {
            const response = await fetch("/api/model-status/");
            const data = await response.json();

            if (typeof data.progress === "number" && progressBar && progressText) {
                progressBar.style.width = `${data.progress}%`;
                progressText.textContent = `${data.progress}%`;
            }

            if (data.loaded) {
                badge.setAttribute("data-state", "ready");
                badge.innerHTML = '<span class="status-pill__dot"></span><span>Model ready</span>';
                overlay.classList.add("is-hidden");
                shell.classList.remove("is-loading");
                return true;
            }

            if (data.status === "error" && progressText) {
                progressText.textContent = "Could not load the model";
                return true;
            }
        } catch (error) {
            return false;
        }

        return false;
    };

    const tick = async () => {
        const done = await pollStatus();
        if (!done) {
            window.setTimeout(tick, 600);
        }
    };

    tick();
}

function initSearchButtonState() {
    const form = document.querySelector("[data-search-form]");
    const button = document.querySelector("[data-search-button]");
    if (!form || !button) {
        return;
    }

    form.addEventListener("submit", () => {
        button.disabled = true;
        button.textContent = "Searching";
    });
}

document.addEventListener("DOMContentLoaded", () => {
    initRevealAnimations();
    initAutocomplete();
    initModelLoading();
    initSearchButtonState();
});

/* ==========================================================================
   CINEMIND Frontend Application Controller
   Connects Netflix-style Obsidian/Purple UI with FastAPI Hybrid ML Backend
   ========================================================================== */

const STORAGE_KEY = "cinemind_user_ratings_v2";

const state = {
  featured: [],
  heroIndex: 0,
  heroTimer: null,
  presets: [],
  activePresetId: "scifi_mindbenders",
  userRatings: {}, // { movieIdStr: starFloat }
  ratedMeta: {},   // { movieIdStr: { title, poster_url } }
  cfWeight: 0.62,
  cbfWeight: 0.30,
  includeColdStart: true,
  activeGenre: "",
  metrics: {},
};

/* ---------- Initialization ---------- */
document.addEventListener("DOMContentLoaded", async () => {
  loadSavedRatings();
  bindGlobalEvents();
  await loadHomeData();
  await refreshPersonalRecommendations();
});

function loadSavedRatings() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && parsed.ratings && Object.keys(parsed.ratings).length > 0) {
        state.userRatings = parsed.ratings;
        state.ratedMeta = parsed.meta || {};
        state.activePresetId = parsed.presetId || "";
        return;
      }
    }
  } catch (_) {}
  // Default seed profile on first visit: Cerebral Sci-Fi
  state.userRatings = { "27205": 5.0, "157336": 5.0, "603": 5.0, "329865": 4.5 };
}

function persistRatings() {
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        ratings: state.userRatings,
        meta: state.ratedMeta,
        presetId: state.activePresetId,
      })
    );
  } catch (_) {}
  updateRatedBadge();
}

function updateRatedBadge() {
  const count = Object.keys(state.userRatings).length;
  document.getElementById("ratedCountBadge").textContent = String(count);
}

/* ---------- API Calls ---------- */
async function apiGet(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`API error ${res.status}`);
  return res.json();
}

async function loadHomeData() {
  const data = await apiGet("/api/home");
  state.featured = data.featured || [];
  state.presets = data.presets || [];
  state.metrics = data.metrics || {};

  // Populate seed metadata from presets if missing
  for (const p of state.presets) {
    for (const sm of p.seed_movies || []) {
      if (!state.ratedMeta[String(sm.movie_id)]) {
        state.ratedMeta[String(sm.movie_id)] = { title: sm.title, poster_url: sm.poster_url };
      }
    }
  }
  updateRatedBadge();

  renderHero(0);
  startHeroRotation();
  renderPersonaPresets();
  renderCuratedRows(data.rows || []);
}

/* ---------- Hero Billboard ---------- */
function renderHero(idx) {
  if (!state.featured.length) return;
  state.heroIndex = (idx + state.featured.length) % state.featured.length;
  const movie = state.featured[state.heroIndex];

  const backdropEl = document.getElementById("heroBackdrop");
  if (movie.backdrop_url) {
    backdropEl.style.backgroundImage = `url('${movie.backdrop_url}')`;
  }

  document.getElementById("heroMatchBadge").textContent = `${movie.match_pct || 97}% Hybrid Match`;
  document.getElementById("heroRatingBadge").innerHTML = `&#9733; ${movie.vote_average} TMDB`;
  const runtimeTxt = movie.runtime ? ` &bull; ${movie.runtime}m` : "";
  document.getElementById("heroYearRuntime").innerHTML = `${movie.release_year || ""}${runtimeTxt}`;

  document.getElementById("heroTitle").textContent = movie.title;
  const tagEl = document.getElementById("heroTagline");
  tagEl.textContent = movie.tagline || "";
  tagEl.classList.toggle("hidden", !movie.tagline);

  document.getElementById("heroOverview").textContent = movie.overview || "";

  const genresEl = document.getElementById("heroGenres");
  genresEl.innerHTML = (movie.genres || [])
    .slice(0, 4)
    .map((g) => `<span class="genre-mini-pill">${escapeHtml(g)}</span>`)
    .join("");

  document.getElementById("heroDetailsBtn").onclick = () => openMovieModal(movie.movie_id, true);
  document.getElementById("heroSimilarBtn").onclick = () => openMovieModal(movie.movie_id, false);

  renderStarWidget(document.getElementById("heroStars"), movie);

  // Dots
  const dotsEl = document.getElementById("heroDots");
  dotsEl.innerHTML = state.featured
    .map(
      (_, i) =>
        `<button class="hero-dot ${i === state.heroIndex ? "is-active" : ""}" data-idx="${i}" aria-label="Slide ${i + 1}"></button>`
    )
    .join("");
  dotsEl.querySelectorAll(".hero-dot").forEach((btn) => {
    btn.onclick = () => {
      renderHero(Number(btn.dataset.idx));
      startHeroRotation();
    };
  });
}

function startHeroRotation() {
  if (state.heroTimer) clearInterval(state.heroTimer);
  state.heroTimer = setInterval(() => {
    renderHero(state.heroIndex + 1);
  }, 8500);
}

/* ---------- AI Hybrid Studio & Live Recommendations ---------- */
function renderPersonaPresets() {
  const container = document.getElementById("personaRow");
  container.innerHTML = state.presets
    .map(
      (p) => `
      <button class="persona-card ${state.activePresetId === p.id ? "is-active" : ""}" data-preset="${p.id}">
        <div class="persona-card__title">
          <span>${escapeHtml(p.label)}</span>
          <span>&#10024;</span>
        </div>
        <div class="persona-card__sub">${escapeHtml(p.subtitle)}</div>
      </button>
    `
    )
    .join("");

  container.querySelectorAll(".persona-card").forEach((btn) => {
    btn.onclick = async () => {
      const preset = state.presets.find((x) => x.id === btn.dataset.preset);
      if (!preset) return;
      state.activePresetId = preset.id;
      state.userRatings = { ...preset.ratings };
      for (const sm of preset.seed_movies || []) {
        state.ratedMeta[String(sm.movie_id)] = { title: sm.title, poster_url: sm.poster_url };
      }
      persistRatings();
      renderPersonaPresets();
      await refreshPersonalRecommendations();
    };
  });
}

async function refreshPersonalRecommendations() {
  const track = document.getElementById("personalRecTrack");
  const seedsBar = document.getElementById("ratedSeedsBar");

  const entries = Object.entries(state.userRatings);
  if (entries.length === 0) {
    seedsBar.innerHTML = `<span class="section-subtitle">No movies rated yet — click any &#9733; on a movie poster or pick a persona above!</span>`;
    track.innerHTML = "";
    return;
  }

  try {
    const res = await fetch("/api/recommend/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ratings: state.userRatings,
        n: 18,
        cf_weight: state.cfWeight,
        cbf_weight: state.cbfWeight,
        include_cold_start: state.includeColdStart,
      }),
    });
    if (!res.ok) throw new Error("Failed session recommendations");
    const data = await res.json();

    for (const rm of data.rated_movies || []) {
      state.ratedMeta[String(rm.movie_id)] = { title: rm.title, poster_url: rm.poster_url };
    }
    persistRatings();

    // Render removable seed chips
    seedsBar.innerHTML = (data.rated_movies || [])
      .map(
        (rm) => `
        <span class="seed-chip">
          <span onclick="openMovieModal(${rm.movie_id}, false)" style="cursor:pointer">${escapeHtml(rm.title)}</span>
          <span class="seed-chip__stars">${rm.rating}&#9733;</span>
          <button class="seed-chip__remove" data-remove="${rm.movie_id}" title="Remove rating">&times;</button>
        </span>
      `
      )
      .join("");

    seedsBar.querySelectorAll(".seed-chip__remove").forEach((btn) => {
      btn.onclick = async () => {
        delete state.userRatings[String(btn.dataset.remove)];
        state.activePresetId = "";
        persistRatings();
        renderPersonaPresets();
        await refreshPersonalRecommendations();
      };
    });

    track.innerHTML = "";
    for (const movie of data.recommendations || []) {
      track.appendChild(createMovieCardElement(movie, true));
    }
  } catch (err) {
    console.error(err);
  }
}

/* ---------- Curated Swimlanes & Movie Cards ---------- */
function renderCuratedRows(rows) {
  const container = document.getElementById("curatedRowsContainer");
  container.innerHTML = "";

  for (const row of rows) {
    const trackId = `track_${row.id}`;
    const section = document.createElement("section");
    section.className = "curated-row-block";
    section.innerHTML = `
      <div class="row-header">
        <div>
          <span class="row-header__title">${escapeHtml(row.title)}</span>
          <span class="row-header__sub">${escapeHtml(row.subtitle || "")}</span>
        </div>
      </div>
      <div class="swimlane-wrap">
        <button class="carousel-nav carousel-nav--prev" data-target="${trackId}" aria-label="Previous">&#8249;</button>
        <div class="swimlane-track" id="${trackId}"></div>
        <button class="carousel-nav carousel-nav--next" data-target="${trackId}" aria-label="Next">&#8250;</button>
      </div>
    `;
    container.appendChild(section);

    const trackEl = section.querySelector(`#${trackId}`);
    for (const m of row.movies || []) {
      trackEl.appendChild(createMovieCardElement(m, false));
    }
  }

  bindCarouselArrows();
}

function createMovieCardElement(movie, showAiBadges = false) {
  const card = document.createElement("article");
  card.className = "movie-card";

  const posterHtml = movie.poster_url
    ? `<img class="movie-card__poster" src="${movie.poster_url}" alt="${escapeHtml(movie.title)}" loading="lazy" />`
    : `<div class="movie-card__fallback"><span class="movie-card__fallback-title">${escapeHtml(movie.title)}</span></div>`;

  let leftBadge = `<span class="card-pill card-pill--match">${movie.match_pct || 92}% Match</span>`;
  let rightBadge = "";
  if (showAiBadges && movie.is_cold_start_gem) {
    rightBadge = `<span class="card-pill card-pill--gem">Hidden Gem</span>`;
  } else if (showAiBadges && movie.predicted_rating) {
    rightBadge = `<span class="card-pill card-pill--pred">Pred ${movie.predicted_rating}&#9733;</span>`;
  }

  const userRated = state.userRatings[String(movie.movie_id)];
  card.innerHTML = `
    <div class="movie-card__poster-wrap">
      ${posterHtml}
      <div class="movie-card__top-badges">
        ${leftBadge}
        ${rightBadge}
      </div>
      <div class="movie-card__hover-rate ${userRated ? "has-user-rating" : ""}"></div>
    </div>
    <div class="movie-card__body">
      <h3 class="movie-card__title" title="${escapeHtml(movie.title)}">${escapeHtml(movie.title)}</h3>
      <div class="movie-card__meta">
        <span>${movie.release_year || "—"}</span>
        <span class="movie-card__rating">&#9733; ${movie.vote_average}</span>
      </div>
      <div class="movie-card__genres">${escapeHtml((movie.genres || []).slice(0, 3).join(" • "))}</div>
    </div>
  `;

  const hoverRateBox = card.querySelector(".movie-card__hover-rate");
  renderStarWidget(hoverRateBox, movie);

  card.addEventListener("click", (e) => {
    if (e.target.closest(".movie-card__hover-rate")) return;
    openMovieModal(movie.movie_id, false);
  });

  return card;
}

function renderStarWidget(container, movie) {
  const current = Number(state.userRatings[String(movie.movie_id)] || 0);
  container.innerHTML = "";
  for (let s = 1; s <= 5; s++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `star-btn ${s <= Math.round(current) ? "is-lit" : ""}`;
    btn.innerHTML = "&#9733;";
    btn.title = `Rate ${movie.title} ${s} stars`;
    btn.onclick = async (e) => {
      e.stopPropagation();
      state.userRatings[String(movie.movie_id)] = s;
      state.ratedMeta[String(movie.movie_id)] = {
        title: movie.title,
        poster_url: movie.poster_url || "",
      };
      state.activePresetId = "";
      persistRatings();
      renderPersonaPresets();
      renderStarWidget(container, movie);
      container.classList.add("has-user-rating");
      await refreshPersonalRecommendations();
    };
    container.appendChild(btn);
  }
}

/* ---------- Movie Detail & Live TMDB Modal ---------- */
async function openMovieModal(movieId, autoPlayTrailer = false) {
  const modal = document.getElementById("movieModal");
  const trailerBox = document.getElementById("trailerEmbedBox");
  trailerBox.classList.add("hidden");
  trailerBox.innerHTML = "";
  modal.classList.remove("hidden");
  document.body.style.overflow = "hidden";

  document.getElementById("modalTitle").textContent = "Loading...";
  document.getElementById("modalSimilarGrid").innerHTML = "";

  try {
    const data = await apiGet(`/api/movies/${movieId}`);
    const m = data.movie;

    const heroEl = document.getElementById("modalHero");
    heroEl.style.backgroundImage = m.backdrop_url ? `url('${m.backdrop_url}')` : "none";

    const posterFrame = document.getElementById("modalPosterFrame");
    posterFrame.innerHTML = m.poster_url
      ? `<img src="${m.poster_url}" alt="${escapeHtml(m.title)}" />`
      : `<div class="movie-card__fallback"><span class="movie-card__fallback-title">${escapeHtml(m.title)}</span></div>`;

    document.getElementById("modalBadges").innerHTML = `
      <span class="badge-pill badge-pill--match">Bayesian ${m.weighted_rating} / 10</span>
      <span class="badge-pill badge-pill--rating">&#9733; ${m.vote_average} (${(m.vote_count || 0).toLocaleString()} votes)</span>
      ${m.is_cold_start_gem ? '<span class="badge-pill badge-pill--gem">Long-Tail Gem</span>' : ""}
    `;

    document.getElementById("modalTitle").textContent = m.title;
    const tagEl = document.getElementById("modalTagline");
    tagEl.textContent = m.tagline || "";
    tagEl.classList.toggle("hidden", !m.tagline);

    document.getElementById("modalOverview").textContent = m.overview || "No overview available.";

    const pills = [];
    if (m.release_year) pills.push(`${m.release_year}`);
    if (m.runtime) pills.push(`${m.runtime} min`);
    if (m.director) pills.push(`Dir. ${m.director}`);
    for (const g of m.genres || []) pills.push(g);
    document.getElementById("modalMetaPills").innerHTML = pills
      .map((p) => `<span class="genre-mini-pill">${escapeHtml(p)}</span>`)
      .join("");

    renderStarWidget(document.getElementById("modalRateStars"), m);

    // Trailer Button
    const trailerBtn = document.getElementById("modalWatchTrailerBtn");
    if (m.trailer_youtube_key) {
      trailerBtn.classList.remove("hidden");
      const showTrailer = () => {
        trailerBox.classList.remove("hidden");
        trailerBox.innerHTML = `<iframe src="https://www.youtube.com/embed/${encodeURIComponent(
          m.trailer_youtube_key
        )}?autoplay=1&rel=0" allow="autoplay; encrypted-media" allowfullscreen></iframe>`;
      };
      trailerBtn.onclick = showTrailer;
      if (autoPlayTrailer) showTrailer();
    } else {
      trailerBtn.classList.add("hidden");
    }

    // Live TMDB Cast
    const castSec = document.getElementById("modalCastSection");
    const castStrip = document.getElementById("modalCastStrip");
    if (m.cast && m.cast.length > 0) {
      castSec.classList.remove("hidden");
      castStrip.innerHTML = m.cast
        .map(
          (c) => `
          <div class="cast-card">
            ${
              c.profile_url
                ? `<img class="cast-card__avatar" src="${c.profile_url}" alt="${escapeHtml(c.name)}" loading="lazy" />`
                : `<div class="cast-card__avatar"></div>`
            }
            <div class="cast-card__name" title="${escapeHtml(c.name)}">${escapeHtml(c.name)}</div>
            <div class="cast-card__role" title="${escapeHtml(c.character)}">${escapeHtml(c.character || "")}</div>
          </div>
        `
        )
        .join("");
    } else {
      castSec.classList.add("hidden");
    }

    // Hybrid Similar Movies
    const simGrid = document.getElementById("modalSimilarGrid");
    simGrid.innerHTML = "";
    for (const sim of data.similar || []) {
      simGrid.appendChild(createMovieCardElement(sim, true));
    }
  } catch (err) {
    console.error(err);
  }
}

function closeMovieModal() {
  document.getElementById("movieModal").classList.add("hidden");
  document.getElementById("trailerEmbedBox").innerHTML = "";
  document.body.style.overflow = "";
}

/* ---------- ML Metrics & Benchmark Inspector Modal ---------- */
function openMetricsModal() {
  const m = state.metrics || {};
  const cv = m.cross_validation_5fold || {};
  const rk = m.ranking_and_coverage || {};
  const hyb = rk.hybrid || {};
  const cf = rk.cf_only || {};
  const cbf = rk.cbf_only || {};

  document.getElementById("metricsKpiGrid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-card__val">${(m.catalog_size || 29912).toLocaleString()}</div>
      <div class="kpi-card__label">TMDB Movies</div>
      <div class="kpi-card__sub">Cleaned from 1.53M raw rows</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-card__val">${cv.svd_rmse || 0.6575}</div>
      <div class="kpi-card__label">5-Fold CV RMSE</div>
      <div class="kpi-card__sub">vs ${cv.baseline_rmse || 0.8274} Baseline (-20.5%)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-card__val">${hyb.ndcg_at_k || 0.5431}</div>
      <div class="kpi-card__label">Hybrid NDCG@10</div>
      <div class="kpi-card__sub">vs ${cf.ndcg_at_k || 0.4952} Pure SVD</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-card__val">${hyb.catalog_coverage_pct || 99.58}%</div>
      <div class="kpi-card__label">Catalog Coverage</div>
      <div class="kpi-card__sub">vs ${cf.max_catalog_coverage_pct || 31.46}% CF-Only</div>
    </div>
  `;

  const bars = [
    { label: "Weighted Hybrid (0.62 CF + 0.30 CBF + 0.08 Quality)", val: hyb.precision_at_k || 0.5163 },
    { label: "Standalone Collaborative Filtering (Biased SVD)", val: cf.precision_at_k || 0.484 },
    { label: "Standalone Content-Based Filtering (35k TF-IDF)", val: cbf.precision_at_k || 0.4047 },
  ];

  document.getElementById("metricsCompareBars").innerHTML = bars
    .map(
      (b) => `
      <div class="compare-bar-row">
        <div class="compare-bar-row__label">
          <span>${b.label}</span>
          <strong>Precision@10: ${(b.val * 100).toFixed(2)}%</strong>
        </div>
        <div class="compare-bar-track">
          <div class="compare-bar-fill" style="width: ${Math.min(100, b.val * 155)}%"></div>
        </div>
      </div>
    `
    )
    .join("");

  document.getElementById("metricsModal").classList.remove("hidden");
  document.body.style.overflow = "hidden";
}

/* ---------- Search, Genre Filters & UI Events ---------- */
async function triggerSearchOrFilter() {
  const q = document.getElementById("searchInput").value.trim();
  const genre = state.activeGenre;
  const clearBtn = document.getElementById("clearSearchBtn");
  clearBtn.classList.toggle("hidden", !q);

  const searchSec = document.getElementById("searchResultsSection");
  const heroSec = document.getElementById("heroSection");

  if (!q && !genre) {
    searchSec.classList.add("hidden");
    heroSec.classList.remove("hidden");
    return;
  }

  heroSec.classList.add("hidden");
  searchSec.classList.remove("hidden");

  const titleParts = [];
  if (q) titleParts.push(`"${q}"`);
  if (genre) titleParts.push(genre);
  document.getElementById("searchResultsTitle").textContent = `Exploring ${titleParts.join(" in ")}`;

  const data = await apiGet(
    `/api/search?q=${encodeURIComponent(q)}&genre=${encodeURIComponent(genre)}&limit=36`
  );
  const grid = document.getElementById("searchResultsGrid");
  grid.innerHTML = "";
  for (const m of data.results || []) {
    grid.appendChild(createMovieCardElement(m, false));
  }
}

function bindCarouselArrows() {
  document.querySelectorAll(".carousel-nav").forEach((btn) => {
    btn.onclick = () => {
      const track = document.getElementById(btn.dataset.target);
      if (!track) return;
      const dir = btn.classList.contains("carousel-nav--next") ? 1 : -1;
      track.scrollBy({ left: dir * 860, behavior: "smooth" });
    };
  });
}

function bindGlobalEvents() {
  bindCarouselArrows();

  // Debounced search
  let searchTimer = null;
  const searchInput = document.getElementById("searchInput");
  searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(triggerSearchOrFilter, 240);
  });

  document.getElementById("clearSearchBtn").onclick = () => {
    searchInput.value = "";
    triggerSearchOrFilter();
  };

  document.getElementById("exitSearchBtn").onclick = () => {
    searchInput.value = "";
    state.activeGenre = "";
    document.querySelectorAll(".genre-chip").forEach((c) => c.classList.toggle("is-active", c.dataset.genre === ""));
    triggerSearchOrFilter();
  };

  // Genre chips
  document.querySelectorAll(".genre-chip").forEach((chip) => {
    chip.onclick = () => {
      state.activeGenre = chip.dataset.genre;
      document.querySelectorAll(".genre-chip").forEach((c) => c.classList.toggle("is-active", c === chip));
      triggerSearchOrFilter();
    };
  });

  // Top navigation pills
  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll("[data-nav]").forEach((b) => b.classList.toggle("is-active", b === btn));
      const target = btn.dataset.nav;
      if (target === "home") {
        document.getElementById("exitSearchBtn").click();
        window.scrollTo({ top: 0, behavior: "smooth" });
      } else if (target === "studio") {
        document.getElementById("aiStudioSection").scrollIntoView({ behavior: "smooth" });
      } else if (target === "genres") {
        document.getElementById("curatedRowsContainer").scrollIntoView({ behavior: "smooth" });
      }
    };
  });

  document.getElementById("myRatingsJumpBtn").onclick = () => {
    document.getElementById("aiStudioSection").scrollIntoView({ behavior: "smooth" });
  };

  // Weight tuner drawer
  document.getElementById("toggleWeightsBtn").onclick = () => {
    document.getElementById("weightsDrawer").classList.toggle("hidden");
  };

  const cfSlider = document.getElementById("cfWeightSlider");
  const cbfSlider = document.getElementById("cbfWeightSlider");
  const onWeightChange = () => {
    state.cfWeight = Number(cfSlider.value) / 100;
    state.cbfWeight = Number(cbfSlider.value) / 100;
    document.getElementById("cfWeightVal").textContent = `${cfSlider.value}%`;
    document.getElementById("cbfWeightVal").textContent = `${cbfSlider.value}%`;
    refreshPersonalRecommendations();
  };
  cfSlider.addEventListener("change", onWeightChange);
  cbfSlider.addEventListener("change", onWeightChange);

  document.getElementById("coldStartToggle").addEventListener("change", (e) => {
    state.includeColdStart = e.target.checked;
    refreshPersonalRecommendations();
  });

  // Modals
  document.getElementById("closeMovieModalBtn").onclick = closeMovieModal;
  document.getElementById("movieModal").addEventListener("click", (e) => {
    if (e.target.id === "movieModal") closeMovieModal();
  });

  document.getElementById("openMetricsBtn").onclick = openMetricsModal;
  document.getElementById("closeMetricsModalBtn").onclick = () => {
    document.getElementById("metricsModal").classList.add("hidden");
    document.body.style.overflow = "";
  };
  document.getElementById("metricsModal").addEventListener("click", (e) => {
    if (e.target.id === "metricsModal") {
      document.getElementById("metricsModal").classList.add("hidden");
      document.body.style.overflow = "";
    }
  });

  // Benchmark user loader
  document.getElementById("loadBenchmarkUserBtn").onclick = async () => {
    const uid = Number(document.getElementById("benchmarkUserIdInput").value || 42);
    try {
      const data = await apiGet(`/api/recommend/user/${uid}`);
      const nextRatings = {};
      for (const fav of data.top_favorites || []) {
        nextRatings[String(fav.movie_id)] = fav.rating;
        state.ratedMeta[String(fav.movie_id)] = { title: fav.title, poster_url: fav.poster_url };
      }
      state.userRatings = nextRatings;
      state.activePresetId = "";
      persistRatings();
      renderPersonaPresets();
      await refreshPersonalRecommendations();
      document.getElementById("metricsModal").classList.add("hidden");
      document.body.style.overflow = "";
      document.getElementById("aiStudioSection").scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      alert("Enter a user ID between 1 and 1200.");
    }
  };

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeMovieModal();
      document.getElementById("metricsModal").classList.add("hidden");
      document.body.style.overflow = "";
    }
  });
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

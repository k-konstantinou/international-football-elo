const form = document.getElementById("predict-form");
const errorBox = document.getElementById("error");
const resultBox = document.getElementById("result");
const liveToggle = document.getElementById("live-toggle");
const liveInputs = document.getElementById("live-inputs");

// Reveal the live score/minute inputs only when "Match in progress" is set,
// and keep their labels in sync with the chosen teams.
liveToggle.addEventListener("change", () => {
  liveInputs.classList.toggle("hidden", !liveToggle.checked);
  syncLiveLabels();
});
["home_team", "away_team"].forEach((id) =>
  document.getElementById(id).addEventListener("change", syncLiveLabels)
);

function syncLiveLabels() {
  document.getElementById("live-home-label").textContent =
    document.getElementById("home_team").value || "Home";
  document.getElementById("live-away-label").textContent =
    document.getElementById("away_team").value || "Away";
}

function pct(x) {
  return Math.round(x * 100) + "%";
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// ---- W/D/L donut (inline SVG) ----
function drawDonut(pHome, pDraw, pAway) {
  const svg = document.getElementById("wdl-donut");
  const r = 45;
  const c = 2 * Math.PI * r;
  const segs = [
    { frac: pHome, color: cssVar("--home") },
    { frac: pDraw, color: cssVar("--draw") },
    { frac: pAway, color: cssVar("--away") },
  ];
  let offset = 0;
  svg.innerHTML = "";
  for (const s of segs) {
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", 60);
    circle.setAttribute("cy", 60);
    circle.setAttribute("r", r);
    circle.setAttribute("fill", "none");
    circle.setAttribute("stroke", s.color);
    circle.setAttribute("stroke-width", 16);
    circle.setAttribute("stroke-dasharray", `${s.frac * c} ${c}`);
    circle.setAttribute("stroke-dashoffset", -offset * c);
    svg.appendChild(circle);
    offset += s.frac;
  }
  // Center label: the single most likely outcome.
  const outcomes = [
    { p: pHome, label: "Home win" },
    { p: pDraw, label: "Draw" },
    { p: pAway, label: "Away win" },
  ].sort((a, b) => b.p - a.p);
  document.getElementById("donut-center").innerHTML =
    `<span class="donut-top">${pct(outcomes[0].p)}</span>` +
    `<span class="donut-sub">${outcomes[0].label}</span>`;
}

// ---- Scoreline heatmap (CSS grid) ----
function drawHeatmap(grid, homeTeam, awayTeam) {
  const container = document.getElementById("heatmap");
  container.innerHTML = "";
  const rows = grid.home_axis;
  const cols = grid.away_axis;
  container.style.gridTemplateColumns = `auto repeat(${cols.length}, minmax(30px, 1fr))`;

  const byKey = {};
  let maxProb = 0;
  let peakKey = null;
  for (const cell of grid.cells) {
    byKey[`${cell.home}-${cell.away}`] = cell.prob;
    if (cell.prob > maxProb) { maxProb = cell.prob; peakKey = `${cell.home}-${cell.away}`; }
  }

  const homeC = cssVar("--home"), drawC = cssVar("--draw"), awayC = cssVar("--away");
  const mk = (cls, text) => {
    const d = document.createElement("div");
    d.className = "hm-cell " + cls;
    d.textContent = text;
    return d;
  };

  // Header row: empty corner + away-goal column labels.
  container.appendChild(mk("hm-corner", ""));
  for (const a of cols) container.appendChild(mk("hm-axis", a));

  for (const h of rows) {
    container.appendChild(mk("hm-axis", h)); // row label = home goals
    for (const a of cols) {
      const p = byKey[`${h}-${a}`] || 0;
      const region = h > a ? homeC : h < a ? awayC : drawC;
      const alpha = maxProb > 0 ? 0.1 + 0.9 * (p / maxProb) : 0;
      let cls = h === a ? "hm-draw" : "";
      if (`${h}-${a}` === peakKey && p > 0) cls += " hm-peak";
      const cell = mk(cls, p >= 0.03 ? Math.round(p * 100) : "");
      cell.style.background = mixColor(region, alpha);
      container.appendChild(cell);
    }
  }

  document.getElementById("heatmap-home-team").textContent = homeTeam;
  document.getElementById("heatmap-away-team").textContent = awayTeam;
}

// ---- Live win-probability curve (inline SVG) ----
function drawWinProbCurve(curve, currentMinute) {
  const svg = document.getElementById("winprob-curve");
  const W = 340, H = 150, padL = 6, padR = 6, padTop = 8, padBot = 16;
  const plotW = W - padL - padR, plotH = H - padTop - padBot;
  const x = (m) => padL + (m / 90) * plotW;
  const y = (p) => padTop + (1 - p) * plotH;

  const line = (key, color) =>
    `<polyline class="curve-line" stroke="${color}" points="${curve
      .map((pt) => `${x(pt.minute).toFixed(1)},${y(pt[key]).toFixed(1)}`)
      .join(" ")}" />`;

  let svgParts = [];
  // Horizontal gridlines + labels at 25/50/75%.
  for (const g of [0.25, 0.5, 0.75]) {
    svgParts.push(`<line class="grid-line" x1="${padL}" y1="${y(g)}" x2="${W - padR}" y2="${y(g)}" />`);
    svgParts.push(`<text x="${padL + 2}" y="${y(g) - 2}">${Math.round(g * 100)}%</text>`);
  }
  // x-axis minute labels.
  for (const m of [0, 45, 90]) {
    svgParts.push(`<text x="${x(m)}" y="${H - 4}" text-anchor="${m === 0 ? "start" : m === 90 ? "end" : "middle"}">${m}'</text>`);
  }
  svgParts.push(line("p_home_win", cssVar("--home")));
  svgParts.push(line("p_draw", cssVar("--draw")));
  svgParts.push(line("p_away_win", cssVar("--away")));
  // "Now" marker at the current minute.
  if (currentMinute >= 0 && currentMinute <= 90) {
    svgParts.push(`<line class="now-marker" x1="${x(currentMinute)}" y1="${padTop}" x2="${x(currentMinute)}" y2="${padTop + plotH}" />`);
  }
  svg.innerHTML = svgParts.join("");
}

// Blend a hex color over the card background at the given alpha.
function mixColor(hex, alpha) {
  const n = parseInt(hex.replace("#", ""), 16);
  const r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
}

function setBar(elId, fraction) {
  document.getElementById(elId).style.width = pct(fraction);
}

function setBand(elId, band) {
  const el = document.getElementById(elId);
  if (band) {
    el.textContent = `90% range: ${pct(band.lo)}–${pct(band.hi)}`;
  } else {
    el.textContent = "";
  }
}

// Remembered so the in-play minute slider can re-run the same matchup at a
// different minute without the user re-submitting the form.
let lastLivePayload = null;

async function runPrediction(payload) {
  errorBox.classList.add("hidden");
  let resp, data;
  try {
    resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    data = await resp.json();
  } catch (err) {
    errorBox.textContent = "Request failed: " + err;
    errorBox.classList.remove("hidden");
    return;
  }
  if (!resp.ok) {
    errorBox.textContent = data.error || "Prediction failed.";
    errorBox.classList.remove("hidden");
    return;
  }
  renderResult(data);
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  resultBox.classList.add("hidden");

  const payload = {
    home_team: document.getElementById("home_team").value,
    away_team: document.getElementById("away_team").value,
    date: document.getElementById("date").value,
    tier: document.getElementById("tier").value,
    neutral: document.getElementById("neutral").checked,
    uncertainty: document.getElementById("uncertainty").checked,
  };

  if (liveToggle.checked) {
    payload.live = {
      current_home: parseInt(document.getElementById("current_home").value, 10),
      current_away: parseInt(document.getElementById("current_away").value, 10),
      minute: parseFloat(document.getElementById("minute").value),
    };
    lastLivePayload = payload;
  } else {
    lastLivePayload = null;
  }

  await runPrediction(payload);
});

// Minute slider: re-run the live prediction at the scrubbed minute. Debounced
// so a fast drag doesn't queue dozens of requests.
let sliderTimer = null;
document.getElementById("minute-slider").addEventListener("input", (e) => {
  if (!lastLivePayload) return;
  const minute = parseInt(e.target.value, 10);
  document.getElementById("minute-slider-val").textContent = minute + "'";
  lastLivePayload.live.minute = minute;
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => runPrediction(lastLivePayload), 60);
});

function renderResult(data) {
  const isLive = data.pre_p_home_win !== undefined;

  const titleSuffix = isLive
    ? ` — LIVE ${data.current_home}-${data.current_away} at ${Math.round(data.minutes_played)}'`
    : ` — ${data.date}`;
  document.getElementById("result-title").textContent =
    `${data.home_team} vs ${data.away_team}${titleSuffix}`;

  document.getElementById("elo-home-label").textContent =
    `${data.home_team} (${Math.round(data.home_elo)})`;
  document.getElementById("elo-away-label").textContent =
    `${data.away_team} (${Math.round(data.away_elo)})`;

  const eloMax = Math.max(data.home_elo, data.away_elo, 1);
  setBar("elo-home-bar", data.home_elo / eloMax);
  setBar("elo-away-bar", data.away_elo / eloMax);

  setBar("p-home-bar", data.p_home_win);
  setBar("p-draw-bar", data.p_draw);
  setBar("p-away-bar", data.p_away_win);
  document.getElementById("p-home-pct").textContent = pct(data.p_home_win);
  document.getElementById("p-draw-pct").textContent = pct(data.p_draw);
  document.getElementById("p-away-pct").textContent = pct(data.p_away_win);

  drawDonut(data.p_home_win, data.p_draw, data.p_away_win);
  if (data.score_grid) drawHeatmap(data.score_grid, data.home_team, data.away_team);

  if (isLive) {
    // In the band slot, show how each probability has moved since kickoff.
    setKickoffDelta("p-home-band", data.p_home_win, data.pre_p_home_win);
    setKickoffDelta("p-draw-band", data.p_draw, data.pre_p_draw);
    setKickoffDelta("p-away-band", data.p_away_win, data.pre_p_away_win);

    document.getElementById("xg-heading").textContent = "Expected final goals";
    document.getElementById("xg").textContent =
      `${data.expected_final_home.toFixed(2)} – ${data.expected_final_away.toFixed(2)}`;
    document.getElementById("form-heading").textContent = "Current score";
    document.getElementById("form").textContent =
      `${data.current_home}-${data.current_away}  (${Math.round(data.minutes_played)}' played)`;
    document.getElementById("scorelines-heading").textContent = "Most likely final scorelines";
    document.getElementById("heatmap-heading").textContent = "Final scoreline probabilities";

    // Win-probability curve + slider sync.
    document.getElementById("live-curve-section").classList.remove("hidden");
    document.getElementById("legend-home").textContent = data.home_team + " win";
    document.getElementById("legend-away").textContent = data.away_team + " win";
    drawWinProbCurve(data.win_prob_curve, data.minutes_played);
    const slider = document.getElementById("minute-slider");
    const nowMin = Math.round(data.minutes_played);
    // Don't fight the user while they're actively dragging the slider.
    if (document.activeElement !== slider) slider.value = nowMin;
    document.getElementById("minute-slider-val").textContent = nowMin + "'";
  } else {
    const u = data.uncertainty;
    setBand("p-home-band", u && u.p_home_win);
    setBand("p-draw-band", u && u.p_draw);
    setBand("p-away-band", u && u.p_away_win);

    document.getElementById("xg-heading").textContent = "Expected goals";
    document.getElementById("xg").textContent =
      `${data.expected_home_goals.toFixed(2)} – ${data.expected_away_goals.toFixed(2)}`;
    document.getElementById("form-heading").textContent = "Form (last 10)";
    document.getElementById("form").textContent =
      `${data.home_team}: ${pct(data.home_form_winrate)}  ·  ${data.away_team}: ${pct(data.away_form_winrate)}`;
    document.getElementById("scorelines-heading").textContent = "Most likely scorelines";
    document.getElementById("heatmap-heading").textContent = "Scoreline probabilities";
    document.getElementById("live-curve-section").classList.add("hidden");
  }

  const tbody = document.querySelector("#scorelines tbody");
  tbody.innerHTML = "";
  for (const row of data.top_scorelines) {
    const tr = document.createElement("tr");
    const scoreCell = document.createElement("td");
    scoreCell.textContent = `${row.home_goals}-${row.away_goals}`;
    const probCell = document.createElement("td");
    probCell.textContent = pct(row.probability);
    tr.appendChild(scoreCell);
    tr.appendChild(probCell);
    tbody.appendChild(tr);
  }

  resultBox.classList.remove("hidden");
}

function setKickoffDelta(elId, live, kickoff) {
  const deltaPts = Math.round((live - kickoff) * 100);
  const sign = deltaPts > 0 ? "+" : "";
  document.getElementById(elId).textContent =
    `kickoff: ${pct(kickoff)} (${sign}${deltaPts} pts)`;
}

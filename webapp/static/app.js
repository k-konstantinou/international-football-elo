const form = document.getElementById("predict-form");
const errorBox = document.getElementById("error");
const resultBox = document.getElementById("result");
const liveToggle = document.getElementById("live-toggle");
const liveInputs = document.getElementById("live-inputs");
const knockoutToggle = document.getElementById("knockout-toggle");

// Reveal the live score/minute inputs only when "Match in progress" is set,
// and keep their labels in sync with the chosen teams. Live and knockout can
// both be active: a knockout match can be live, in which case extra time
// (minutes 90-120) becomes a valid minute range.
liveToggle.addEventListener("change", () => {
  liveInputs.classList.toggle("hidden", !liveToggle.checked);
  syncLiveLabels();
});
knockoutToggle.addEventListener("change", () => {
  syncMinuteMax();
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

// Extra time (minutes 90-120) is only a valid input when the match is also
// a knockout tie -- a group-stage/friendly match genuinely ends at 90'.
function syncMinuteMax() {
  const max = knockoutToggle.checked ? 120 : 90;
  const minuteInput = document.getElementById("minute");
  const minuteSlider = document.getElementById("minute-slider");
  minuteInput.max = String(max);
  minuteSlider.max = String(max);
  if (parseFloat(minuteInput.value) > max) minuteInput.value = String(max);
  if (parseFloat(minuteSlider.value) > max) minuteSlider.value = String(max);
}

function pct(x) {
  return Math.round(x * 100) + "%";
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// ---- W/D/L donut (inline SVG) ----
// `labels`, if given, overrides the default Home win/Draw/Away win center
// captions (used for the knockout view, where the two outcomes are
// "<team> advances" rather than a 90-minute result).
function drawDonut(pHome, pDraw, pAway, labels) {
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
  const defaultLabels = ["Home win", "Draw", "Away win"];
  const [homeLabel, drawLabel, awayLabel] = labels || defaultLabels;
  const outcomes = [
    { p: pHome, label: homeLabel },
    { p: pDraw, label: drawLabel },
    { p: pAway, label: awayLabel },
  ].sort((a, b) => b.p - a.p);
  document.getElementById("donut-center").innerHTML =
    `<span class="donut-top">${pct(outcomes[0].p)}</span>` +
    `<span class="donut-sub">${outcomes[0].label}</span>`;
}

// ---- Live win-probability curve (inline SVG) ----
// totalMinutes: the x-axis domain -- 90 for a plain live match, 120 for a
// live knockout match (regulation + extra time).
function drawWinProbCurve(curve, currentMinute, totalMinutes = 90) {
  const svg = document.getElementById("winprob-curve");
  const W = 340, H = 150, padL = 6, padR = 6, padTop = 8, padBot = 16;
  const plotW = W - padL - padR, plotH = H - padTop - padBot;
  const x = (m) => padL + (m / totalMinutes) * plotW;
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
  const ticks = totalMinutes > 90 ? [0, 45, 90, totalMinutes] : [0, 45, 90];
  for (const m of ticks) {
    svgParts.push(`<text x="${x(m)}" y="${H - 4}" text-anchor="${m === 0 ? "start" : m === totalMinutes ? "end" : "middle"}">${m}'</text>`);
  }
  svgParts.push(line("p_home_win", cssVar("--home")));
  svgParts.push(line("p_draw", cssVar("--draw")));
  svgParts.push(line("p_away_win", cssVar("--away")));
  // "Now" marker at the current minute.
  if (currentMinute >= 0 && currentMinute <= totalMinutes) {
    svgParts.push(`<line class="now-marker" x1="${x(currentMinute)}" y1="${padTop}" x2="${x(currentMinute)}" y2="${padTop + plotH}" />`);
  }
  svg.innerHTML = svgParts.join("");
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

const submitButton = form.querySelector("button[type=submit]");

async function runPrediction(payload) {
  errorBox.classList.add("hidden");
  submitButton.disabled = true;
  submitButton.classList.add("is-loading");
  try {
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
  } finally {
    submitButton.disabled = false;
    submitButton.classList.remove("is-loading");
  }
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

  if (knockoutToggle.checked) {
    payload.knockout = true;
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
  // pre_p_home_win only exists on a plain live response; the combined
  // live+knockout response instead carries minutes_played (which no
  // pre-match/plain-knockout response has), so that's the discriminator
  // that works for all four response shapes.
  const isLive = data.minutes_played !== undefined;
  const isKnockout = data.p_home_advances !== undefined;

  const titleSuffix = isLive && isKnockout
    ? ` — LIVE ${data.current_home}-${data.current_away} at ${Math.round(data.minutes_played)}' (knockout)`
    : isLive
    ? ` — LIVE ${data.current_home}-${data.current_away} at ${Math.round(data.minutes_played)}'`
    : isKnockout
    ? ` — ${data.date} (knockout)`
    : ` — ${data.date}`;
  document.getElementById("result-title").textContent =
    `${data.home_team} vs ${data.away_team}${titleSuffix}`;

  document.getElementById("elo-home-team").textContent = data.home_team;
  document.getElementById("elo-away-team").textContent = data.away_team;
  document.getElementById("elo-home-value").textContent = Math.round(data.home_elo);
  document.getElementById("elo-away-value").textContent = Math.round(data.away_elo);

  document.getElementById("draw-bar-row").classList.toggle("hidden", isKnockout);

  if (isKnockout) {
    document.getElementById("outcome-heading").textContent = "Advancement probability";
    document.getElementById("p-home-label").textContent = `${data.home_team} advances`;
    document.getElementById("p-away-label").textContent = `${data.away_team} advances`;

    setBar("p-home-bar", data.p_home_advances);
    setBar("p-away-bar", data.p_away_advances);
    document.getElementById("p-home-pct").textContent = pct(data.p_home_advances);
    document.getElementById("p-away-pct").textContent = pct(data.p_away_advances);

    drawDonut(data.p_home_advances, 0, data.p_away_advances,
      [`${data.home_team} advances`, "", `${data.away_team} advances`]);

    if (isLive) {
      setLiveStageBreakdown("p-home-band", data, false);
      setLiveStageBreakdown("p-away-band", data, true);

      document.getElementById("xg-heading").textContent = "Expected final goals";
      document.getElementById("xg").textContent =
        `${data.expected_final_home.toFixed(2)} – ${data.expected_final_away.toFixed(2)}`;
      document.getElementById("form-heading").textContent = "Current score";
      document.getElementById("form").textContent =
        `${data.current_home}-${data.current_away}  (${Math.round(data.minutes_played)}' played)`;
      document.getElementById("scorelines-heading").textContent =
        data.minutes_played <= 90 ? "Most likely scorelines (rest of regulation)"
                                   : "Most likely scorelines (rest of extra time)";

      document.getElementById("live-curve-section").classList.remove("hidden");
      document.getElementById("legend-home").textContent = data.home_team + " advances";
      document.getElementById("legend-away").textContent = data.away_team + " advances";
      drawWinProbCurve(data.win_prob_curve, data.minutes_played, 120);
      const slider = document.getElementById("minute-slider");
      slider.max = "120";
      const nowMin = Math.round(data.minutes_played);
      if (document.activeElement !== slider) slider.value = nowMin;
      document.getElementById("minute-slider-val").textContent = nowMin + "'";
    } else {
      setStageBreakdown("p-home-band", data);
      setStageBreakdown("p-away-band", data, true);

      document.getElementById("xg-heading").textContent = "Expected goals (90 min)";
      document.getElementById("xg").textContent =
        `${data.expected_home_goals.toFixed(2)} – ${data.expected_away_goals.toFixed(2)}`;
      document.getElementById("form-heading").textContent = "90-minute odds";
      document.getElementById("form").textContent =
        `W/D/L: ${pct(data.p_home_win)} / ${pct(data.p_draw)} / ${pct(data.p_away_win)}`;
      document.getElementById("scorelines-heading").textContent = "Most likely scorelines (90 min)";
      document.getElementById("live-curve-section").classList.add("hidden");
    }

    renderScorelines(data);
    resultBox.classList.remove("hidden");
    return;
  }

  document.getElementById("outcome-heading").textContent = "Outcome probabilities";
  setBar("p-home-bar", data.p_home_win);
  setBar("p-draw-bar", data.p_draw);
  setBar("p-away-bar", data.p_away_win);
  document.getElementById("p-home-pct").textContent = pct(data.p_home_win);
  document.getElementById("p-draw-pct").textContent = pct(data.p_draw);
  document.getElementById("p-away-pct").textContent = pct(data.p_away_win);
  document.getElementById("p-home-label").textContent = "Home win";
  document.getElementById("p-away-label").textContent = "Away win";

  drawDonut(data.p_home_win, data.p_draw, data.p_away_win);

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

    // Win-probability curve + slider sync.
    document.getElementById("live-curve-section").classList.remove("hidden");
    document.getElementById("legend-home").textContent = data.home_team + " win";
    document.getElementById("legend-away").textContent = data.away_team + " win";
    drawWinProbCurve(data.win_prob_curve, data.minutes_played, 90);
    const slider = document.getElementById("minute-slider");
    slider.max = "90";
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
    document.getElementById("live-curve-section").classList.add("hidden");
  }

  renderScorelines(data);
  resultBox.classList.remove("hidden");
}

function renderScorelines(data) {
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
}

// Knockout mode: show how a team's advancement probability splits across
// regulation / extra time / penalties in the bar-band slot. Only the home
// side's breakdown comes back from the API directly; the away side's is
// fully determined from it (away's regulation share is p_away_win, and the
// penalty split is always exactly 50/50, so whatever ET/penalty mass isn't
// home's is away's).
function setStageBreakdown(elId, data, isAway) {
  if (isAway) {
    const awayEtPlusPens = data.p_draw - data.p_home_in_extra_time - data.p_home_on_penalties;
    document.getElementById(elId).textContent =
      `reg ${pct(data.p_away_win)} · et+pens ${pct(awayEtPlusPens)}`;
  } else {
    document.getElementById(elId).textContent =
      `reg ${pct(data.p_home_in_regulation)} · et ${pct(data.p_home_in_extra_time)} · pens ${pct(data.p_home_on_penalties)}`;
  }
}

// Live-knockout mode: t<=90 still has a genuine "regulation" concept (same
// field semantics as the pre-match case), so delegate to setStageBreakdown
// unchanged. t>90 has no regulation concept left (p_home_in_regulation is
// always 0, and data.p_draw means "still level at 120'" rather than "level
// after 90'"), so setStageBreakdown's away-side formula (which subtracts
// et+pens mass out of p_draw) no longer applies -- split from
// p_away_advances directly instead.
function setLiveStageBreakdown(elId, data, isAway) {
  if (data.minutes_played <= 90) {
    setStageBreakdown(elId, data, isAway);
    return;
  }
  if (isAway) {
    const awayEt = data.p_away_advances - data.p_home_on_penalties; // penalties are symmetric 50/50
    document.getElementById(elId).textContent =
      `et ${pct(awayEt)} · pens ${pct(data.p_home_on_penalties)}`;
  } else {
    document.getElementById(elId).textContent =
      `et ${pct(data.p_home_in_extra_time)} · pens ${pct(data.p_home_on_penalties)}`;
  }
}

function setKickoffDelta(elId, live, kickoff) {
  const deltaPts = Math.round((live - kickoff) * 100);
  const sign = deltaPts > 0 ? "+" : "";
  document.getElementById(elId).textContent =
    `kickoff: ${pct(kickoff)} (${sign}${deltaPts} pts)`;
}

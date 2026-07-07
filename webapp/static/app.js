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

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorBox.classList.add("hidden");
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
  }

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

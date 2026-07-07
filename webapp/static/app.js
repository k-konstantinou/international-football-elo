const form = document.getElementById("predict-form");
const errorBox = document.getElementById("error");
const resultBox = document.getElementById("result");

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
  document.getElementById("result-title").textContent =
    `${data.home_team} vs ${data.away_team} — ${data.date}`;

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

  const u = data.uncertainty;
  setBand("p-home-band", u && u.p_home_win);
  setBand("p-draw-band", u && u.p_draw);
  setBand("p-away-band", u && u.p_away_win);

  document.getElementById("xg").textContent =
    `${data.expected_home_goals.toFixed(2)} – ${data.expected_away_goals.toFixed(2)}`;

  document.getElementById("form").textContent =
    `${data.home_team}: ${pct(data.home_form_winrate)}  ·  ${data.away_team}: ${pct(data.away_form_winrate)}`;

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

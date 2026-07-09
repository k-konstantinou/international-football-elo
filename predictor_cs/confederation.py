"""
Country -> football confederation lookup, derived from the match's `country`
column (i.e. where it was actually played, not either team's nationality).

Used as a feature so the learned models can pick up on region-specific home
advantage (e.g. CONMEBOL's altitude/travel-driven home advantage is
documented as stronger than UEFA's) empirically, rather than us hand-tuning
a separate Elo home-advantage constant per confederation with no principled
way to validate it independently.

Coverage is deliberately not exhaustive -- the dataset has 269 distinct host
countries, many of them historical states (Zaire, Bohemia, Manchuria...)
with a handful of matches each. Every country responsible for a meaningful
share of matches is mapped explicitly; anything unmapped falls into "OTHER"
rather than raising, since a coarse categorical feature tolerates a long
tail of unknowns fine.
"""

UEFA = "UEFA"
CONMEBOL = "CONMEBOL"
CONCACAF = "CONCACAF"
CAF = "CAF"
AFC = "AFC"
OFC = "OFC"
OTHER = "OTHER"

ALL_CONFEDERATIONS = [UEFA, CONMEBOL, CONCACAF, CAF, AFC, OFC, OTHER]

_COUNTRY_TO_CONFEDERATION = {
    # --- UEFA (Europe) ---
    "England": UEFA, "France": UEFA, "Germany": UEFA, "Spain": UEFA, "Italy": UEFA,
    "Sweden": UEFA, "Austria": UEFA, "Switzerland": UEFA, "Hungary": UEFA,
    "Netherlands": UEFA, "Belgium": UEFA, "Scotland": UEFA, "Poland": UEFA,
    "Portugal": UEFA, "Norway": UEFA, "Denmark": UEFA, "Finland": UEFA,
    "Turkey": UEFA, "Wales": UEFA, "Romania": UEFA, "Greece": UEFA,
    "Republic of Ireland": UEFA, "Bulgaria": UEFA, "Malta": UEFA, "Northern Ireland": UEFA,
    "Luxembourg": UEFA, "Russia": UEFA, "Estonia": UEFA, "Iceland": UEFA,
    "Czechoslovakia": UEFA, "Latvia": UEFA, "Yugoslavia": UEFA, "Albania": UEFA,
    "Lithuania": UEFA, "Georgia": UEFA, "Croatia": UEFA, "Slovakia": UEFA,
    "Guernsey": UEFA, "Czech Republic": UEFA, "Jersey": UEFA, "Ukraine": UEFA,
    "Slovenia": UEFA, "North Macedonia": UEFA, "Azerbaijan": UEFA,
    "German DR": UEFA, "Faroe Islands": UEFA, "Liechtenstein": UEFA, "Armenia": UEFA,
    "Moldova": UEFA, "Kazakhstan": UEFA, "San Marino": UEFA, "Belarus": UEFA,
    "Andorra": UEFA, "Montenegro": UEFA, "Serbia": UEFA, "Gibraltar": UEFA, "Israel": UEFA,
    "Ireland": UEFA, "Kosovo": UEFA, "Northern Cyprus": UEFA, "Isle of Man": UEFA,
    "Bosnia and Herzegovina": UEFA, "Cyprus": UEFA, "FR Yugoslavia": UEFA,
    "Serbia and Montenegro": UEFA, "Irish Free State": UEFA, "Saarland": UEFA,
    "Bohemia": UEFA, "Bohemia and Moravia": UEFA, "Monaco": UEFA, "Éire": UEFA,
    "Soviet Union": UEFA, "Alderney": UEFA,

    # --- CONMEBOL (South America) ---
    "Brazil": CONMEBOL, "Argentina": CONMEBOL, "Chile": CONMEBOL, "Uruguay": CONMEBOL,
    "Peru": CONMEBOL, "Colombia": CONMEBOL, "Ecuador": CONMEBOL, "Paraguay": CONMEBOL,
    "Bolivia": CONMEBOL, "Venezuela": CONMEBOL,

    # --- CONCACAF (North/Central America, Caribbean) ---
    # Guyana and Suriname are geographically in South America but are
    # CONCACAF members, not CONMEBOL.
    "Guyana": CONCACAF, "Suriname": CONCACAF,
    "United States": CONCACAF, "Mexico": CONCACAF, "Trinidad and Tobago": CONCACAF,
    "Jamaica": CONCACAF, "Costa Rica": CONCACAF, "Honduras": CONCACAF,
    "Canada": CONCACAF, "Curaçao": CONCACAF, "Barbados": CONCACAF,
    "El Salvador": CONCACAF, "Panama": CONCACAF, "Guatemala": CONCACAF,
    "Haiti": CONCACAF, "Saint Kitts and Nevis": CONCACAF, "Martinique": CONCACAF,
    "Antigua and Barbuda": CONCACAF, "Grenada": CONCACAF, "Bermuda": CONCACAF,
    "Guadeloupe": CONCACAF, "Cuba": CONCACAF, "Dominican Republic": CONCACAF,
    "Saint Lucia": CONCACAF, "Saint Vincent and the Grenadines": CONCACAF,
    "Puerto Rico": CONCACAF, "Cayman Islands": CONCACAF, "Dominica": CONCACAF,
    "Aruba": CONCACAF, "French Guiana": CONCACAF, "Nicaragua": CONCACAF,
    "Belize": CONCACAF, "Guam": CONCACAF, "British Virgin Islands": CONCACAF,
    "Anguilla": CONCACAF, "United States Virgin Islands": CONCACAF,
    "Bahamas": CONCACAF, "Turks and Caicos Islands": CONCACAF,
    "Saint Martin": CONCACAF, "Montserrat": CONCACAF, "Sint Maarten": CONCACAF,
    "Bonaire": CONCACAF,

    # --- CAF (Africa) ---
    "South Africa": CAF, "Morocco": CAF, "Egypt": CAF, "Saudi Arabia": AFC,  # (kept for clarity, overwritten below if wrong region)
    "Tunisia": CAF, "Kenya": CAF, "Ivory Coast": CAF, "Tanzania": CAF,
    "Uganda": CAF, "Malawi": CAF, "Ethiopia": CAF, "Ghana": CAF, "Zambia": CAF,
    "Senegal": CAF, "Algeria": CAF, "Cameroon": CAF, "Nigeria": CAF,
    "Gabon": CAF, "Mali": CAF, "Libya": CAF, "Congo": CAF, "Zimbabwe": CAF,
    "Sudan": CAF, "Angola": CAF, "Burkina Faso": CAF, "Togo": CAF,
    "Rwanda": CAF, "Botswana": CAF, "Mozambique": CAF, "Liberia": CAF,
    "Guinea": CAF, "Madagascar": CAF, "Mauritius": CAF, "Gambia": CAF,
    "Sierra Leone": CAF, "Benin": CAF, "Equatorial Guinea": CAF, "Namibia": CAF,
    "Swaziland": CAF, "Eswatini": CAF, "Mauritania": CAF, "Lesotho": CAF,
    "Cape Verde": CAF, "Niger": CAF, "DR Congo": CAF, "Guinea-Bissau": CAF,
    "Zaïre": CAF, "Chad": CAF, "Central African Republic": CAF, "Comoros": CAF,
    "Djibouti": CAF, "Upper Volta": CAF,
    "São Tomé and Príncipe": CAF, "Somalia": CAF, "Eritrea": CAF,
    "South Sudan": CAF, "Dahomey": CAF, "Congo-Kinshasa": CAF,
    "Northern Rhodesia": CAF, "Southern Rhodesia": CAF, "Gold Coast": CAF,
    "Nyasaland": CAF, "Belgian Congo": CAF, "Portuguese Guinea": CAF,
    "French Somaliland": CAF, "Tanganyika": CAF, "Zanzibar": CAF, "Burundi": CAF,
    "Mayotte": CAF, "Réunion": CAF,

    # --- AFC (Asia) ---
    "Malaysia": AFC, "Qatar": AFC, "Thailand": AFC, "United Arab Emirates": AFC,
    "South Korea": AFC, "Japan": AFC, "Singapore": AFC, "China": AFC, "India": AFC,
    "Iran": AFC, "Bahrain": AFC, "Oman": AFC, "Jordan": AFC,
    "Hong Kong": AFC, "Iraq": AFC, "Vietnam": AFC, "Lebanon": AFC,
    "Uzbekistan": AFC, "Bangladesh": AFC, "Nepal": AFC, "Syria": AFC,
    "Kuwait": AFC, "Indonesia": AFC, "Taiwan": AFC, "Vietnam Republic": AFC,
    "Tajikistan": AFC, "Laos": AFC, "Yemen": AFC, "Kyrgyzstan": AFC,
    "North Korea": AFC, "Macau": AFC, "Brunei": AFC, "Turkmenistan": AFC,
    "Burma": AFC, "Myanmar": AFC, "Palestine": AFC, "Mongolia": AFC,
    "United Arab Republic": AFC, "Afghanistan": AFC, "Ceylon": AFC,
    "North Vietnam": AFC, "Yemen AR": AFC, "Yemen DPR": AFC, "Malaya": AFC,
    "Cambodia": AFC, "Sri Lanka": AFC, "Pakistan": AFC, "Philippines": AFC,
    "Maldives": AFC, "Manchuria": AFC, "Mandatory Palestine": AFC,
    "Timor-Leste": AFC, "Bhutan": AFC,

    # --- CAF stragglers missed above ---
    "Seychelles": CAF,

    # --- CONCACAF: pre-independence alias for Guyana (see Former Names.csv) ---
    "British Guiana": CONCACAF, "Dutch Guyana": CONCACAF,

    # --- OFC (Oceania) ---
    "New Zealand": OFC, "Fiji": OFC, "New Caledonia": OFC,
    "Solomon Islands": OFC, "Papua New Guinea": OFC, "Vanuatu": OFC,
    "Tahiti": OFC, "Samoa": OFC, "Western Samoa": OFC, "Tonga": OFC,
    "Cook Islands": OFC, "Northern Mariana Islands": OFC, "Palau": OFC,
    "Micronesia": OFC, "Greenland": OFC,

    # --- AFC: moved from OFC in 2006 ---
    "Australia": AFC,
}
# Saudi Arabia is AFC, not CAF -- correct the placeholder inserted above.
_COUNTRY_TO_CONFEDERATION["Saudi Arabia"] = AFC


def get_confederation(country: str) -> str:
    """Confederation of the host country; "OTHER" if not in the lookup."""
    return _COUNTRY_TO_CONFEDERATION.get(country, OTHER)

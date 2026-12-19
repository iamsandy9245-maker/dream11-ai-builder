# Dream11 AI Team Builder — Free MVP

A local Streamlit application that selects one fantasy cricket XI from a user-supplied player pool.

## Requirements
- Windows 10/11
- Python 3.10–3.13 recommended
- Internet only for initial package installation

## Install and run (Windows PowerShell)
1. Extract `dream11_ai_team_builder.zip`.
2. Open the extracted folder.
3. In the folder address bar, type `powershell` and press Enter.
4. Run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Streamlit opens the app in your browser, usually at http://localhost:8501.

## Player CSV columns
Required:
- `player`: unique player name
- `team`: real-world team name
- `role`: exactly WK, BAT, AR or BOWL
- `credits`: credits shown in the contest
- `projected_points`: your estimated fantasy points for this match

Optional:
- `confirmed`: true/false; used by the confirmed-only filter
- `form_score`: a relative form score (0–10 is a practical scale)
- `opportunity_score`: a relative role/opportunity score (0–10 is a practical scale)

The optimizer uses:
`adjusted_points = projected_points + 0.5 × form_score + 0.5 × opportunity_score`

It then maximizes the XI's adjusted score subject to roster, credit and team constraints. Captain and vice-captain are assigned to the top two selected players by adjusted score.

## Important limitations
- This MVP does not automatically fetch live player pools, confirmed XIs, credits, tosses, pitch reports or scorecards.
- It does not log into Dream11 or submit teams.
- Format selection is for organization; it does not automatically change the platform's scoring rules.
- Dream11 contest constraints and player roles can change. Verify the current contest rules and configure the sidebar to match them.
- Test cricket and The Hundred may have different contest availability and rules.
- Projections are estimates, not guaranteed outcomes.

## Next development stage
Add a trusted data provider or official/manual scorecard ingestion, a format-specific scoring calculator, player opportunity modelling, and an audit log. Do not scrape private endpoints or bypass platform protections.

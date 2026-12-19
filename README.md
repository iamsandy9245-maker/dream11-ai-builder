# Dream11 Pre-Match Research Agent v3

## Features
- Downloads public Cricsheet JSON archives for selected competitions.
- Processes ball-by-ball history into per-player match summaries.
- Combines historical research with a manually uploaded Dream11 player pool and credits.
- Supports manual CSV fallback for players/competitions not covered in Cricsheet.
- Ranks players with a consistency-first relative research index and optimizes one XI under role, credit and team constraints.

## Update on GitHub using Android
1. Download and extract this ZIP on Android.
2. Open `https://github.com/iamsandy9245-maker/dream11-ai-builder`.
3. Open `app.py` and tap Edit (pencil).
4. Replace all existing code with the contents of the new `app.py`, then commit.
5. Open `requirements.txt`, replace its contents with the new requirements, then commit.
6. Streamlit Community Cloud should redeploy automatically after the commits.

## Important
This is a research prototype, not yet a fully calibrated Dream11 points model. The research index is a relative ranking, not expected fantasy points. Cricsheet coverage varies and is not universal. Exact player-name matching can miss name variants. Pitch, weather, toss, batting order, phase bowling, head-to-head and verified playing XI need further trusted data and audit inputs.

Cricsheet data is published under the Open Data Commons Attribution License; attribute Cricsheet when redistributing derived data. Check https://cricsheet.org/licensing/ and https://cricsheet.org/matches/.

Never put API keys in GitHub. This version does not require a paid API key.

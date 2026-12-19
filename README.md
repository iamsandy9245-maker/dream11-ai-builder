# Dream11 AI Team Builder v2

## What's new
- Optional automatic current-match discovery using a CricketData API key.
- Manual player CSV upload remains available as fallback.
- The optimizer still selects one XI under configured role, credit and team constraints.

## Deploy/update using Android only
1. Open your GitHub repository: `https://github.com/iamsandy9245-maker/dream11-ai-builder`
2. Open `app.py`.
3. Tap the pencil/Edit icon.
4. Select all existing code, replace it with the contents of the new `app.py` file, then commit the change.
5. Open `requirements.txt`, edit it, and replace its contents with the new requirements file, then commit.
6. Streamlit Community Cloud should detect the GitHub commits and rebuild the app automatically.

If mobile GitHub editing is difficult, use the repository's Add file > Upload files route and upload the new files, choosing to replace existing files when GitHub prompts.

## Automatic data source
CricketData offers a lifetime-free API allowance of 100 hits/day for its free package. The free plan includes basic match/current-match data. Its Fantasy APIs (squad, fantasy scorecard and ball-by-ball) are paid-plan features. Therefore v2 can automatically discover current matches and basic match information, but still requires a manual player CSV for Dream11 credits, fantasy roles, confirmed XI and projected points.

Get an API key: https://cricketdata.org/signup.aspx

## Player CSV
Required columns:
- player
- team
- role (WK, BAT, AR, BOWL)
- credits
- projected_points

Optional:
- confirmed
- form_score
- opportunity_score

Do not put API keys in GitHub. Enter the key in the password field inside the app. This MVP does not log into Dream11 or submit teams. Verify all player information and contest rules manually.

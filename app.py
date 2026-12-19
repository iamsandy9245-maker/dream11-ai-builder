import streamlit as st
import pandas as pd
import numpy as np
import requests
from scipy.optimize import milp, LinearConstraint, Bounds

st.set_page_config(page_title="Dream11 AI Team Builder", page_icon="🏏", layout="wide")

API_ROOT = "https://api.cricapi.com/v1"
REQUIRED = ["player", "team", "role", "credits", "projected_points"]

def api_get(endpoint, api_key, **params):
    url = f"{API_ROOT}/{endpoint}"
    query = {"apikey": api_key, "offset": 0, **params}
    response = requests.get(url, params=query, timeout=18)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        info = payload.get("info", {})
        message = info.get("hitsLimit") and "API usage limit may have been reached."
        raise ValueError(payload.get("message") or message or "Cricket API did not return success.")
    return payload

def fetch_current_matches(api_key):
    payload = api_get("currentMatches", api_key)
    data = payload.get("data", [])
    if not isinstance(data, list):
        raise ValueError("Unexpected current-match response format.")
    return data, payload.get("info", {})

def match_label(match):
    teams = match.get("teams") or []
    teams_text = " vs ".join(str(t) for t in teams) if teams else "Teams not listed"
    name = match.get("name") or teams_text
    date = match.get("date") or ""
    status = match.get("status") or "Status unavailable"
    venue = match.get("venue") or ""
    return f"{name} | {date} | {status}" + (f" | {venue}" if venue else "")

def validate_players(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df = df.copy()
    df["player"] = df["player"].astype(str).str.strip()
    df["team"] = df["team"].astype(str).str.strip()
    df["role"] = df["role"].astype(str).str.upper().str.strip()
    for col in ["credits", "projected_points"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "confirmed" not in df:
        df["confirmed"] = True
    else:
        df["confirmed"] = df["confirmed"].astype(str).str.lower().isin(["true", "1", "yes", "y"])
    for col in ["form_score", "opportunity_score"]:
        if col not in df:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df = df.dropna(subset=["credits", "projected_points"])
    df = df[df["role"].isin(["WK", "BAT", "AR", "BOWL"])]
    df = df[(df["player"] != "") & (df["team"] != "") & (df["credits"] > 0) & (df["projected_points"] >= 0)]
    if df["player"].duplicated().any():
        dupes = df.loc[df["player"].duplicated(), "player"].tolist()
        raise ValueError("Player names must be unique. Duplicates: " + ", ".join(dupes[:5]))
    if len(df) < 11:
        raise ValueError("At least 11 valid players are required.")
    return df.reset_index(drop=True)

def solve_team(df, max_credits, role_limits, max_from_team, require_confirmed,
               form_weight, opportunity_weight):
    pool = df.copy()
    if require_confirmed:
        pool = pool[pool["confirmed"]].copy()
    if len(pool) < 11:
        raise ValueError("Fewer than 11 eligible players remain. Add confirmed players or turn off 'Confirmed players only'.")
    pool["adjusted_points"] = (
        pool["projected_points"]
        + pool["form_score"] * form_weight
        + pool["opportunity_score"] * opportunity_weight
    )
    n = len(pool)
    rows, lows, highs = [], [], []
    rows.append(np.ones(n)); lows.append(11); highs.append(11)
    rows.append(pool["credits"].to_numpy(float)); lows.append(-np.inf); highs.append(max_credits)
    for role, (lo, hi) in role_limits.items():
        rows.append((pool["role"].to_numpy() == role).astype(float))
        lows.append(lo); highs.append(hi)
    for team in pool["team"].unique():
        rows.append((pool["team"].to_numpy() == team).astype(float))
        lows.append(0); highs.append(max_from_team)
    result = milp(
        c=-pool["adjusted_points"].to_numpy(float),
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(np.vstack(rows), np.array(lows), np.array(highs)),
        options={"time_limit": 20}
    )
    if not result.success or result.x is None:
        raise ValueError("No valid XI found. Check credits, role limits, max players per team and player pool.")
    chosen = pool.loc[result.x > 0.5].copy()
    return chosen.sort_values("adjusted_points", ascending=False).reset_index(drop=True)

def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")

st.title("🏏 Dream11 AI Team Builder")
st.caption("Mobile-first hybrid workflow • Automatic match discovery + manual player data • One Small League XI")

with st.sidebar:
    st.header("Team rules")
    fmt = st.selectbox("Match format", ["T10", "T20", "ODI", "Test", "The Hundred"])
    max_credits = st.number_input("Maximum credits", min_value=50.0, max_value=150.0, value=100.0, step=0.5)
    max_from_team = st.number_input("Maximum players from one real-world team", min_value=1, max_value=11, value=7)
    require_confirmed = st.checkbox("Confirmed players only", value=False)
    st.subheader("Role limits — edit to match the contest")
    wk_min, wk_max = st.number_input("WK minimum", 0, 4, 1), st.number_input("WK maximum", 0, 4, 4)
    bat_min, bat_max = st.number_input("BAT minimum", 0, 6, 3), st.number_input("BAT maximum", 0, 6, 6)
    ar_min, ar_max = st.number_input("AR minimum", 0, 4, 1), st.number_input("AR maximum", 0, 4, 4)
    bowl_min, bowl_max = st.number_input("BOWL minimum", 0, 6, 3), st.number_input("BOWL maximum", 0, 6, 6)
    st.caption("Always verify the actual contest roster rules; formats and contest rules can differ.")

st.header("1. Match information")
st.write("Use automatic match discovery with a CricketData API key, or continue with manual upload only.")
api_key = st.text_input("CricketData API key (optional)", type="password", help="Stored only for this app session. Do not paste your key into GitHub or share screenshots showing it.")
matches = []
api_info = {}
if api_key:
    if st.button("🔄 Fetch current matches"):
        with st.spinner("Fetching current match list..."):
            try:
                matches, api_info = fetch_current_matches(api_key.strip())
                st.session_state["current_matches"] = matches
                st.session_state["api_info"] = api_info
                st.session_state["api_error"] = ""
            except Exception as e:
                st.session_state["api_error"] = str(e)
    if st.session_state.get("api_error"):
        st.error("Automatic match lookup failed: " + st.session_state["api_error"])
    saved_matches = st.session_state.get("current_matches", [])
    if saved_matches:
        labels = [match_label(m) for m in saved_matches]
        selected_idx = st.selectbox("Select a current match", range(len(labels)), format_func=lambda i: labels[i])
        selected_match = saved_matches[selected_idx]
        st.session_state["selected_match_name"] = selected_match.get("name") or labels[selected_idx]
        st.session_state["selected_match_id"] = selected_match.get("id", "")
        st.success("Match list loaded. Check the match name, teams and status before continuing.")
        teams = selected_match.get("teams") or []
        if teams:
            st.write("**Teams:** " + " vs ".join(str(t) for t in teams))
        if selected_match.get("venue"):
            st.write("**Venue:** " + str(selected_match.get("venue")))
        if selected_match.get("status"):
            st.write("**Status:** " + str(selected_match.get("status")))
        info = st.session_state.get("api_info", {})
        if info:
            st.caption(f"API usage reported: {info.get('hitsToday', 'n/a')} / {info.get('hitsLimit', 'n/a')} hits today.")
else:
    st.info("No API key entered. Manual workflow remains available below.")

st.header("2. Player pool — manual upload")
st.write("Upload a CSV containing the players in this contest, their Dream11 credits, roles and your projected points. Automatic current-match discovery does not provide Dream11 credits or a confirmed fantasy squad.")
template = pd.DataFrame([
    ["Player A","Team 1","WK",8.5,45,True,2,2],
    ["Player B","Team 1","BAT",9.0,55,True,3,2],
    ["Player C","Team 1","BAT",8.5,48,True,1,2],
    ["Player D","Team 1","AR",9.0,62,True,2,3],
    ["Player E","Team 1","BOWL",8.5,42,True,1,3],
    ["Player F","Team 1","BOWL",8.0,38,True,0,2],
    ["Player G","Team 2","WK",8.0,40,True,1,1],
    ["Player H","Team 2","BAT",9.5,58,True,3,2],
    ["Player I","Team 2","BAT",8.5,46,True,2,1],
    ["Player J","Team 2","AR",9.0,60,True,2,3],
    ["Player K","Team 2","BOWL",8.5,44,True,1,3],
    ["Player L","Team 2","BOWL",8.0,39,True,0,2],
], columns=["player","team","role","credits","projected_points","confirmed","form_score","opportunity_score"])
st.download_button("⬇️ Download CSV template", to_csv_bytes(template), "dream11_player_template.csv", "text/csv")
uploaded = st.file_uploader("Upload your match player CSV", type=["csv"])
if uploaded:
    try:
        raw = pd.read_csv(uploaded)
        edited = st.data_editor(raw, num_rows="dynamic", use_container_width=True)
        st.caption("Required: player, team, role (WK/BAT/AR/BOWL), credits, projected_points. Optional: confirmed, form_score, opportunity_score.")
        if st.button("🏏 Generate one Small League XI", type="primary", use_container_width=True):
            players = validate_players(edited)
            limits = {"WK": (int(wk_min), int(wk_max)), "BAT": (int(bat_min), int(bat_max)),
                      "AR": (int(ar_min), int(ar_max)), "BOWL": (int(bowl_min), int(bowl_max))}
            for role, (lo, hi) in limits.items():
                if lo > hi:
                    raise ValueError(f"{role}: minimum cannot exceed maximum.")
            team = solve_team(players, max_credits, limits, int(max_from_team),
                              require_confirmed, 0.5, 0.5)
            st.session_state["generated_team"] = team
            st.session_state["generated_format"] = fmt
            st.session_state["generated_match"] = st.session_state.get("selected_match_name", "Manually supplied match")
    except Exception as e:
        st.error(str(e))

if "generated_team" in st.session_state:
    team = st.session_state["generated_team"].copy()
    st.divider()
    st.header("3. Your selected Small League XI")
    st.caption(f"Format: {st.session_state.get('generated_format', fmt)} • Match: {st.session_state.get('generated_match', 'Not specified')}")
    team["C/VC"] = ""
    if len(team) >= 2:
        team.loc[0, "C/VC"] = "C"
        team.loc[1, "C/VC"] = "VC"
    st.dataframe(team[["player","team","role","credits","projected_points","adjusted_points","C/VC"]],
                 use_container_width=True, hide_index=True)
    a, b, c = st.columns(3)
    a.metric("Players", len(team))
    b.metric("Credits", f"{team['credits'].sum():.1f}")
    c.metric("Projected points", f"{team['projected_points'].sum():.1f}")
    st.success(f"Captain: {team.iloc[0]['player']} • Vice-captain: {team.iloc[1]['player']}")
    st.download_button("⬇️ Download selected XI", to_csv_bytes(team), "dream11_selected_team.csv", "text/csv")
    st.warning("This is a mathematical selection from your supplied player projections, not a guaranteed result. Confirm the official XI, roles, credits, toss, and contest rules before entry.")

with st.expander("Data coverage and limitations"):
    st.markdown("""
- **Automatic:** fetches a current-match list and basic match details from CricketData when you provide your own API key.
- **Manual:** you still upload the contest player pool, Dream11 roles, credits, confirmation status and projections.
- CricketData advertises a lifetime-free API allowance of 100 hits/day. Its detailed Fantasy APIs (fantasy squad, fantasy scorecard and ball-by-ball) are not included in the Lifetime Free plan.
- This app does not scrape protected websites, log into Dream11, or submit a contest entry.
- The format selector does not automatically change scoring rules. A separate verified scoring module is needed for each format.
""")
st.caption("Keep API keys private. Never commit them to GitHub. Match data can be delayed or incomplete; verify against official scorecards and confirmed team announcements.")

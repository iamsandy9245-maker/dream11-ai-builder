
import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from io import BytesIO

st.set_page_config(page_title="Dream11 AI Team Builder", page_icon="🏏", layout="wide")

REQUIRED = ["player", "team", "role", "credits", "projected_points"]
ROLE_MAP = {"WK": "WK", "BAT": "BAT", "AR": "AR", "BOWL": "BOWL"}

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
        df["confirmed"] = df["confirmed"].astype(str).str.lower().isin(["true","1","yes","y"])
    if "form_score" not in df:
        df["form_score"] = 0.0
    if "opportunity_score" not in df:
        df["opportunity_score"] = 0.0
    for col in ["form_score", "opportunity_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df = df.dropna(subset=["credits", "projected_points"])
    df = df[df["role"].isin(ROLE_MAP)]
    df = df[(df["credits"] > 0) & (df["projected_points"] >= 0)]
    if df["player"].duplicated().any():
        raise ValueError("Player names must be unique in the uploaded player pool.")
    if len(df) < 11:
        raise ValueError("Upload at least 11 valid players.")
    return df.reset_index(drop=True)

def solve_team(df, max_credits, role_limits, max_from_team, require_confirmed,
               form_weight, opportunity_weight):
    pool = df.copy()
    if require_confirmed:
        pool = pool[pool["confirmed"]].copy()
    if len(pool) < 11:
        raise ValueError("Fewer than 11 eligible players remain. Disable 'Confirmed players only' or add confirmed players.")
    pool["adjusted_points"] = (
        pool["projected_points"]
        + pool["form_score"] * form_weight
        + pool["opportunity_score"] * opportunity_weight
    )
    n = len(pool)
    # Variables: one binary decision per player.
    rows, lows, highs = [], [], []
    # Exactly 11 players.
    rows.append(np.ones(n)); lows.append(11); highs.append(11)
    # Credits.
    rows.append(pool["credits"].to_numpy(float)); lows.append(-np.inf); highs.append(max_credits)
    # Role constraints.
    for role, (lo, hi) in role_limits.items():
        rows.append((pool["role"].to_numpy() == role).astype(float))
        lows.append(lo); highs.append(hi)
    # Maximum players from each real-world team.
    for team in pool["team"].unique():
        rows.append((pool["team"].to_numpy() == team).astype(float))
        lows.append(0); highs.append(max_from_team)
    A = np.vstack(rows)
    result = milp(
        c=-pool["adjusted_points"].to_numpy(float),
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(A, np.array(lows), np.array(highs)),
        options={"time_limit": 15}
    )
    if not result.success or result.x is None:
        raise ValueError("No valid XI found. Check credits, role limits, team limit and player pool.")
    chosen = pool.loc[result.x > 0.5].copy()
    chosen = chosen.sort_values("adjusted_points", ascending=False).reset_index(drop=True)
    return chosen

def csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")

st.title("🏏 Dream11 AI Team Builder")
st.caption("Free local MVP • One Small League XI • Upload your player pool and projections")

with st.sidebar:
    st.header("Match setup")
    fmt = st.selectbox("Match format", ["T10", "T20", "ODI", "Test", "The Hundred"])
    st.info("The selected format is recorded for your workflow. Dream11 rules and scoring can change; verify the live contest rules before joining.")
    max_credits = st.number_input("Maximum credits", min_value=50.0, max_value=150.0, value=100.0, step=0.5)
    max_from_team = st.number_input("Maximum players from one team", min_value=1, max_value=11, value=7)
    require_confirmed = st.checkbox("Confirmed players only", value=False)
    st.subheader("Role limits")
    wk_min = st.number_input("WK minimum", 0, 4, 1)
    wk_max = st.number_input("WK maximum", 0, 4, 4)
    bat_min = st.number_input("BAT minimum", 0, 6, 3)
    bat_max = st.number_input("BAT maximum", 0, 6, 6)
    ar_min = st.number_input("AR minimum", 0, 4, 1)
    ar_max = st.number_input("AR maximum", 0, 4, 4)
    bowl_min = st.number_input("BOWL minimum", 0, 6, 3)
    bowl_max = st.number_input("BOWL maximum", 0, 6, 6)
    st.caption("These are editable defaults. Match the exact role/roster rules shown in your Dream11 contest.")

st.markdown("### 1. Add your match player pool")
st.write("Download the sample CSV, replace it with the selected match's players, then upload it below.")
sample = pd.DataFrame([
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
st.download_button("⬇️ Download sample player CSV", csv_bytes(sample), "dream11_player_template.csv", "text/csv")

uploaded = st.file_uploader("Upload player CSV", type=["csv"])
if uploaded:
    try:
        raw = pd.read_csv(uploaded)
        st.markdown("### 2. Review and edit player data")
        edited = st.data_editor(raw, num_rows="dynamic", use_container_width=True, key="player_editor")
        st.caption("Roles must be WK, BAT, AR or BOWL. projected_points is your expected fantasy score, not a guaranteed result.")
        if st.button("🚀 Generate my Small League team", type="primary", use_container_width=True):
            players = validate_players(edited)
            limits = {
                "WK": (int(wk_min), int(wk_max)),
                "BAT": (int(bat_min), int(bat_max)),
                "AR": (int(ar_min), int(ar_max)),
                "BOWL": (int(bowl_min), int(bowl_max))
            }
            for role, (lo, hi) in limits.items():
                if lo > hi:
                    raise ValueError(f"{role}: minimum cannot exceed maximum.")
            team = solve_team(players, max_credits, limits, int(max_from_team),
                              require_confirmed, form_weight=0.5, opportunity_weight=0.5)
            st.session_state["generated_team"] = team
            st.session_state["format"] = fmt
    except Exception as e:
        st.error(str(e))

if "generated_team" in st.session_state:
    team = st.session_state["generated_team"].copy()
    st.markdown("---")
    st.markdown(f"## 3. Your {st.session_state.get('format','')} Small League XI")
    captain = team.iloc[0]["player"]
    vice = team.iloc[1]["player"]
    team["C/VC"] = ""
    team.loc[team.index[0], "C/VC"] = "C"
    team.loc[team.index[1], "C/VC"] = "VC"
    display_cols = ["player","team","role","credits","projected_points","adjusted_points","C/VC"]
    st.dataframe(team[display_cols], use_container_width=True, hide_index=True)
    c1,c2,c3 = st.columns(3)
    c1.metric("Players", len(team))
    c2.metric("Credits used", f"{team['credits'].sum():.1f}")
    c3.metric("Projected points", f"{team['projected_points'].sum():.1f}")
    st.success(f"Captain: {captain}  •  Vice-captain: {vice}")
    st.download_button("⬇️ Download selected XI", csv_bytes(team[display_cols]), "dream11_selected_team.csv", "text/csv")
    st.warning("This is an optimization based on the inputs you supplied, not a prediction or guarantee of winnings. Recheck the official playing XI, credits, role tags and contest rules immediately before entry.")
else:
    st.info("Upload a player CSV to begin. The sample file shows the required columns and format.")
st.markdown("---")
st.caption("Small League approach: optimize the supplied expected-points estimates under roster constraints. Improve projections with verified role, batting position, expected overs, recent form, venue and toss information.")

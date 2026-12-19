import streamlit as st
import pandas as pd
import numpy as np
import requests, zipfile, io, json, re
from datetime import datetime
from scipy.optimize import milp, LinearConstraint, Bounds

st.set_page_config(page_title="Dream11 Pre-Match Research Agent", page_icon="🏏", layout="wide")

CRICSHEET = {
    "Indian Premier League (IPL)": "ipl",
    "T20 Internationals": "t20i",
    "One Day Internationals": "odis",
    "Test matches": "tests",
    "The Hundred": "hundred",
    "Big Bash League": "bbl",
    "Pakistan Super League": "psl",
    "Caribbean Premier League": "cpl",
    "Women's Premier League": "wpl",
    "Women's Big Bash League": "wbbl",
    "T20 Blast": "t20blast",
    "Syed Mushtaq Ali Trophy": "smat",
    "SA20": "sa20",
    "Super Smash": "super_smash",
}

REQ_POOL = ["player", "team", "role", "credits"]
REQ_MANUAL = ["player", "matches", "runs", "batting_average", "strike_rate",
              "wickets", "bowling_average", "economy", "overs_per_match"]

def safe_float(x, default=0.0):
    try:
        if pd.isna(x): return default
        return float(x)
    except Exception:
        return default

def download_cricsheet(code):
    url = f"https://cricsheet.org/downloads/{code}_json.zip"
    r = requests.get(url, timeout=45, headers={"User-Agent": "Dream11PreMatchResearch/3.0"})
    r.raise_for_status()
    if not r.content.startswith(b"PK"):
        raise ValueError("Cricsheet did not return a ZIP archive for this competition.")
    return zipfile.ZipFile(io.BytesIO(r.content))

def parse_match_json(obj):
    info = obj.get("info", {})
    teams = info.get("teams", [])
    venue = info.get("venue", "")
    date_value = (info.get("dates") or [""])[0]
    innings_rows = []
    for innings in obj.get("innings", []):
        batting_team = innings.get("team", "")
        for over in innings.get("overs", []):
            for delivery in over.get("deliveries", []):
                batter = delivery.get("batter", "")
                bowler = delivery.get("bowler", "")
                non_striker = delivery.get("non_striker", "")
                runs = delivery.get("runs", {})
                batter_runs = safe_float(runs.get("batter", 0))
                total_runs = safe_float(runs.get("total", 0))
                extras = delivery.get("extras", {}) or {}
                # Balls faced excludes wides; bowler legal balls exclude wides and no-balls.
                is_wide = "wides" in extras
                is_no_ball = "noballs" in extras
                wickets = delivery.get("wickets", []) or []
                innings_rows.append({
                    "player": batter, "bat_runs": batter_runs,
                    "bat_balls": 0 if is_wide else 1,
                    "four": int(batter_runs == 4), "six": int(batter_runs == 6),
                    "player_bowled": bowler,
                    "bowl_balls": 0 if (is_wide or is_no_ball) else 1,
                    "bowl_runs": total_runs - safe_float(extras.get("byes", 0)) - safe_float(extras.get("legbyes", 0)) - safe_float(extras.get("penalty", 0)),
                    "wickets": sum(1 for w in wickets if w.get("kind") not in ["run out", "retired hurt", "obstructing the field", "retired out"]),
                    "venue": venue, "date": date_value, "teams": teams,
                    "batting_team": batting_team
                })
                # Non-striker is not credited a ball, but is included only if later appears as batter.
    return innings_rows, info

def build_history(zip_obj, max_matches):
    records = []
    match_meta = []
    json_names = [n for n in zip_obj.namelist() if n.lower().endswith(".json")]
    # Read newest archive members first is not guaranteed; sort by filename and retain all then sort by date.
    for name in json_names:
        try:
            obj = json.loads(zip_obj.read(name))
            rows, info = parse_match_json(obj)
            if not rows:
                continue
            match_id = name
            match_meta.append({
                "match_id": match_id,
                "date": (info.get("dates") or [""])[0],
                "venue": info.get("venue", ""),
                "teams": info.get("teams", []),
                "gender": info.get("gender", ""),
                "match_type": info.get("match_type", "")
            })
            for row in rows:
                row["match_id"] = match_id
                records.append(row)
        except Exception:
            continue
    if not records:
        raise ValueError("No readable match records were found in this archive.")
    balls = pd.DataFrame(records)
    meta = pd.DataFrame(match_meta).drop_duplicates("match_id")
    meta["_date"] = pd.to_datetime(meta["date"], errors="coerce")
    meta = meta.sort_values("_date")
    if max_matches and len(meta) > max_matches:
        keep = set(meta.tail(max_matches)["match_id"])
        balls = balls[balls["match_id"].isin(keep)]
        meta = meta[meta["match_id"].isin(keep)]
    return balls, meta

def make_player_history(balls, meta, target_venue=""):
    # Match-level batting and bowling aggregates.
    batting = balls.groupby(["match_id", "player"], as_index=False).agg(
        runs=("bat_runs", "sum"), balls_faced=("bat_balls", "sum"),
        fours=("four", "sum"), sixes=("six", "sum"))
    batting = batting.rename(columns={"player":"name"})
    bowl_source = balls.rename(columns={"player_bowled":"name"})
    bowling = bowl_source.groupby(["match_id", "name"], as_index=False).agg(
        wickets=("wickets", "sum"), bowl_balls=("bowl_balls", "sum"),
        runs_conceded=("bowl_runs", "sum"))
    batting = batting.merge(meta[["match_id","date","venue"]], on="match_id", how="left")
    bowling = bowling.merge(meta[["match_id","date","venue"]], on="match_id", how="left")
    batting["_date"] = pd.to_datetime(batting["date"], errors="coerce")
    bowling["_date"] = pd.to_datetime(bowling["date"], errors="coerce")
    output = []
    names = sorted(set(batting["name"].dropna()) | set(bowling["name"].dropna()))
    for name in names:
        b = batting[batting["name"] == name].sort_values("_date")
        w = bowling[bowling["name"] == name].sort_values("_date")
        recent_b = b.tail(10)
        recent_w = w.tail(10)
        all_b = b
        all_w = w
        venue_b = b[b["venue"].astype(str).str.lower() == target_venue.lower()] if target_venue else b.iloc[0:0]
        venue_w = w[w["venue"].astype(str).str.lower() == target_venue.lower()] if target_venue else w.iloc[0:0]
        bat_matches = len(all_b)
        bowl_matches = len(all_w)
        runs = safe_float(all_b["runs"].sum())
        bat_balls = safe_float(all_b["balls_faced"].sum())
        outs = int((all_b["runs"] >= 0).sum()) # dismissal data is not fully reconstructed in this compact MVP
        wickets = safe_float(all_w["wickets"].sum())
        bowl_balls = safe_float(all_w["bowl_balls"].sum())
        conceded = safe_float(all_w["runs_conceded"].sum())
        recent_runs = safe_float(recent_b["runs"].mean()) if len(recent_b) else 0
        recent_wkts = safe_float(recent_w["wickets"].mean()) if len(recent_w) else 0
        venue_runs = safe_float(venue_b["runs"].mean()) if len(venue_b) else np.nan
        venue_wkts = safe_float(venue_w["wickets"].mean()) if len(venue_w) else np.nan
        output.append({
            "player": name,
            "history_matches_batting": bat_matches,
            "career_runs_per_match": runs / max(1, bat_matches),
            "career_batting_sr": 100 * bat_balls * 0 + (100 * runs / bat_balls if bat_balls else 0),
            "recent10_runs_per_match": recent_runs,
            "history_matches_bowling": bowl_matches,
            "career_wickets_per_match": wickets / max(1, bowl_matches),
            "career_economy": 6 * conceded / bowl_balls if bowl_balls else 0,
            "recent10_wickets_per_match": recent_wkts,
            "venue_runs_per_match": venue_runs,
            "venue_wickets_per_match": venue_wkts,
            "history_note": "Cricsheet ball-by-ball sample; coverage varies by competition."
        })
    return pd.DataFrame(output)

def validate_pool(df):
    missing = [c for c in REQ_POOL if c not in df.columns]
    if missing:
        raise ValueError("Player pool missing columns: " + ", ".join(missing))
    df = df.copy()
    for c in ["player","team","role"]:
        df[c] = df[c].astype(str).str.strip()
    df["role"] = df["role"].str.upper()
    df["credits"] = pd.to_numeric(df["credits"], errors="coerce")
    if "confirmed" not in df:
        df["confirmed"] = False
    else:
        df["confirmed"] = df["confirmed"].astype(str).str.lower().isin(["true","1","yes","y"])
    if df["player"].duplicated().any():
        raise ValueError("Player names must be unique in the player pool.")
    df = df.dropna(subset=["credits"])
    df = df[df["role"].isin(["WK","BAT","AR","BOWL"])]
    if len(df) < 11:
        raise ValueError("At least 11 players with roles and credits are required.")
    return df.reset_index(drop=True)

def score_players(pool, history, manual=None):
    df = pool.copy()
    if history is not None and not history.empty:
        # Exact name match; report unmatched players instead of silently fuzzy-matching.
        df = df.merge(history, left_on="player", right_on="player", how="left")
    else:
        for c in ["history_matches_batting","career_runs_per_match","career_batting_sr","recent10_runs_per_match",
                  "history_matches_bowling","career_wickets_per_match","career_economy","recent10_wickets_per_match",
                  "venue_runs_per_match","venue_wickets_per_match"]:
            df[c] = np.nan
    if manual is not None and not manual.empty:
        df = df.merge(manual, on="player", how="left", suffixes=("","_manual"))
        for c in REQ_MANUAL[1:]:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        # Manual career summaries fill gaps when Cricsheet has no exact-name match.
        matches = pd.to_numeric(df.get("matches", pd.Series(np.nan, index=df.index)), errors="coerce").replace(0, np.nan)
        manual_bat_avg = pd.to_numeric(df.get("runs", pd.Series(np.nan, index=df.index)), errors="coerce") / matches
        manual_wkt_avg = pd.to_numeric(df.get("wickets", pd.Series(np.nan, index=df.index)), errors="coerce") / matches
        manual_sr = pd.to_numeric(df.get("strike_rate", pd.Series(np.nan, index=df.index)), errors="coerce")
        manual_econ = pd.to_numeric(df.get("economy", pd.Series(np.nan, index=df.index)), errors="coerce")
        for col, fallback in [
            ("career_runs_per_match", manual_bat_avg),
            ("recent10_runs_per_match", manual_bat_avg),
            ("career_batting_sr", manual_sr),
            ("career_wickets_per_match", manual_wkt_avg),
            ("recent10_wickets_per_match", manual_wkt_avg),
            ("career_economy", manual_econ),
        ]:
            if col not in df:
                df[col] = fallback
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(fallback)
    # Normalized, explainable proxy scores; not Dream11 fantasy points.
    def norm(series):
        s = pd.to_numeric(series, errors="coerce")
        if s.notna().sum() < 2: return pd.Series(0.5, index=df.index)
        lo, hi = s.quantile(0.10), s.quantile(0.90)
        if pd.isna(lo) or pd.isna(hi) or hi <= lo: return pd.Series(0.5, index=df.index)
        return ((s.clip(lo, hi)-lo)/(hi-lo)).fillna(0.5)
    bat_role = df["role"].isin(["WK","BAT","AR"])
    bowl_role = df["role"].isin(["BOWL","AR"])
    bat_form = norm(df.get("recent10_runs_per_match", pd.Series(np.nan,index=df.index)))
    bat_career = norm(df.get("career_runs_per_match", pd.Series(np.nan,index=df.index)))
    bat_sr = norm(df.get("career_batting_sr", pd.Series(np.nan,index=df.index)))
    bowl_form = norm(df.get("recent10_wickets_per_match", pd.Series(np.nan,index=df.index)))
    bowl_career = norm(df.get("career_wickets_per_match", pd.Series(np.nan,index=df.index)))
    bowl_econ = 1 - norm(df.get("career_economy", pd.Series(np.nan,index=df.index)))
    # Role-weighted consistency-first index; differential component is deliberately limited.
    bat_score = 0.45*bat_form + 0.35*bat_career + 0.20*bat_sr
    bowl_score = 0.50*bowl_form + 0.30*bowl_career + 0.20*bowl_econ
    df["batting_index"] = np.where(bat_role, bat_score, np.nan)
    df["bowling_index"] = np.where(bowl_role, bowl_score, np.nan)
    df["research_index"] = np.where(
        df["role"].eq("AR"), 0.50*bat_score+0.50*bowl_score,
        np.where(df["role"].eq("BOWL"), bowl_score, bat_score))
    df["history_sample_size"] = pd.to_numeric(df.get("history_matches_batting", 0), errors="coerce").fillna(0) + pd.to_numeric(df.get("history_matches_bowling", 0), errors="coerce").fillna(0)
    df["confidence"] = np.where(df["history_sample_size"] >= 10, "Higher sample", np.where(df["history_sample_size"] >= 3, "Limited sample", "Insufficient / unmatched"))
    df["research_index"] = df["research_index"].fillna(0.5)
    # Opportunity inputs are manual in this version; never infer bowling role from AR label.
    for col in ["expected_batting_position","expected_overs","powerplay_role","death_overs_role","role_security","differential_flag"]:
        if col not in df: df[col] = ""
    # Opportunity is only scored from explicitly supplied evidence/estimates.
    pos = pd.to_numeric(df["expected_batting_position"], errors="coerce")
    overs = pd.to_numeric(df["expected_overs"], errors="coerce")
    security = pd.to_numeric(df["role_security"], errors="coerce")
    pos_score = 1 - norm(pos)  # lower batting position number means earlier entry
    overs_score = norm(overs)
    security_score = (security.clip(0,10) / 10).fillna(0.5)
    df["opportunity_score"] = (0.35*pos_score + 0.40*overs_score + 0.25*security_score)
    # Differential flag is a small tie-breaker, never a substitute for reliable role/opportunity.
    diff = df["differential_flag"].astype(str).str.lower().isin(["yes","true","1","y"]).astype(float)
    df["balanced_score"] = df["research_index"]*0.85 + df["opportunity_score"]*0.13 + diff*0.02
    return df.sort_values("balanced_score", ascending=False).reset_index(drop=True)

def optimize(df, credits_cap, max_per_side, role_min, role_max, confirmed_only):
    pool = df.copy()
    if confirmed_only: pool = pool[pool["confirmed"]]
    if len(pool) < 11: raise ValueError("Not enough eligible players after confirmed-XI filter.")
    n = len(pool)
    points = pool["balanced_score"].to_numpy(float)
    rows, lows, highs = [np.ones(n), pool["credits"].to_numpy(float)], [11,-np.inf], [11,credits_cap]
    for role in ["WK","BAT","AR","BOWL"]:
        rows.append((pool["role"].to_numpy()==role).astype(float))
        lows.append(role_min[role]); highs.append(role_max[role])
    for team in pool["team"].unique():
        rows.append((pool["team"].to_numpy()==team).astype(float))
        lows.append(0); highs.append(max_per_side)
    result = milp(c=-points, integrality=np.ones(n), bounds=Bounds(np.zeros(n),np.ones(n)),
                  constraints=LinearConstraint(np.vstack(rows),np.array(lows),np.array(highs)),
                  options={"time_limit":20})
    if not result.success or result.x is None: raise ValueError("No valid XI. Check credits and role/team constraints.")
    out = pool.loc[result.x>0.5].copy().sort_values("balanced_score",ascending=False).reset_index(drop=True)
    out["C/VC"] = ""
    if len(out)>0: out.loc[0,"C/VC"]="C"
    if len(out)>1: out.loc[1,"C/VC"]="VC"
    return out

st.title("🏏 Dream11 Pre-Match Research Agent")
st.caption("Version 3 • Research first, select second • Consistency-first Small League strategy")

with st.sidebar:
    st.header("Match setup")
    fmt = st.selectbox("Format", ["T10","T20","ODI","Test","The Hundred"])
    competition = st.selectbox("Historical data competition", list(CRICSHEET.keys()))
    target_venue = st.text_input("Target venue (exact name if known)")
    max_history = st.slider("Most recent archive matches to analyse", 20, 2000, 500, 20)
    st.divider()
    st.header("Dream11 constraints")
    credits_cap = st.number_input("Credit cap", 50.0, 150.0, 100.0, 0.5)
    max_per_side = st.number_input("Max players per real-world team", 1, 11, 7)
    confirmed_only = st.checkbox("Confirmed players only", False)
    st.caption("Set the role limits to match the actual contest.")
    role_min = {r: st.number_input(f"{r} minimum",0,6,d) for r,d in [("WK",1),("BAT",3),("AR",1),("BOWL",3)]}
    role_max = {r: st.number_input(f"{r} maximum",0,6,d) for r,d in [("WK",4),("BAT",6),("AR",4),("BOWL",6)]}

st.header("1. Build the historical research base")
st.write("Cricsheet publishes downloadable ball-by-ball archives for many competitions and formats. Choose the competition closest to the match you are analysing.")
if st.button("📚 Download and analyse Cricsheet history", type="primary", use_container_width=True):
    try:
        with st.spinner("Downloading archive and processing historical ball-by-ball records..."):
            zf = download_cricsheet(CRICSHEET[competition])
            balls, meta = build_history(zf, max_history)
            hist = make_player_history(balls, meta, target_venue)
            st.session_state["history"] = hist
            st.session_state["history_meta"] = meta
            st.session_state["history_comp"] = competition
        st.success(f"Research archive processed: {len(meta)} matches, {len(hist)} player names.")
    except Exception as e:
        st.error("Historical archive could not be processed: " + str(e))

if "history" in st.session_state:
    meta = st.session_state.get("history_meta", pd.DataFrame())
    hist = st.session_state["history"]
    a,b,c = st.columns(3)
    a.metric("Matches analysed", len(meta))
    b.metric("Player records", len(hist))
    c.metric("Competition", st.session_state.get("history_comp",""))
    st.caption("Coverage depends on Cricsheet's published archive. It does not cover every league, player or historical match; some matches are withheld. Exact player-name matching is used.")
    with st.expander("Preview historical player research"):
        st.dataframe(hist.head(30), use_container_width=True, hide_index=True)

st.header("2. Add the actual contest player pool")
st.write("Upload Dream11 player names, teams, roles and credits. You can also upload manual research data for players or matches not covered by Cricsheet.")
pool_template = pd.DataFrame([
    ["Player A","Team 1","WK",8.5,False],
    ["Player B","Team 1","BAT",9.0,False],
    ["Player C","Team 1","BAT",8.5,False],
    ["Player D","Team 1","AR",9.0,False],
    ["Player E","Team 1","BOWL",8.5,False],
    ["Player F","Team 1","BOWL",8.0,False],
    ["Player G","Team 2","WK",8.0,False],
    ["Player H","Team 2","BAT",9.5,False],
    ["Player I","Team 2","BAT",8.5,False],
    ["Player J","Team 2","AR",9.0,False],
    ["Player K","Team 2","BOWL",8.5,False],
    ["Player L","Team 2","BOWL",8.0,False],
], columns=["player","team","role","credits","confirmed"])
manual_template = pd.DataFrame([
    ["Player A",8,240,30.0,125.0,0,0.0,0.0,0.0,2,0.0,"No", "No",8,"No"],
], columns=["player","matches","runs","batting_average","strike_rate","wickets","bowling_average","economy","overs_per_match","expected_batting_position","expected_overs","powerplay_role","death_overs_role","role_security","differential_flag"])
st.download_button("⬇️ Download player-pool template", pool_template.to_csv(index=False).encode(), "player_pool_template.csv", "text/csv")
st.download_button("⬇️ Download manual history/opportunity template", manual_template.to_csv(index=False).encode(), "manual_research_template.csv", "text/csv")
pool_file = st.file_uploader("Upload contest player pool CSV", type=["csv"], key="pool")
manual_file = st.file_uploader("Optional: upload manual history/opportunity CSV", type=["csv"], key="manual")
if pool_file:
    try:
        pool = validate_pool(pd.read_csv(pool_file))
        manual = pd.read_csv(manual_file) if manual_file else None
        hist = st.session_state.get("history")
        researched = score_players(pool, hist, manual)
        st.subheader("3. Research report")
        st.write("Research index is a relative ranking from the available historical data, not a guaranteed Dream11 points projection.")
        cols = ["player","team","role","credits","research_index","confidence","history_sample_size","recent10_runs_per_match","recent10_wickets_per_match"]
        shown = [c for c in cols if c in researched.columns]
        st.dataframe(researched[shown], use_container_width=True, hide_index=True)
        st.caption("Opportunity scores use manually supplied batting position, expected overs and role security. An AR tag is not treated as evidence that a player bowls.")
        with st.expander("Full player audit and manual corrections"):
            edited = st.data_editor(researched, use_container_width=True, num_rows="fixed")
        if st.button("🏏 Generate balanced Small League XI", type="primary", use_container_width=True):
            for r in ["WK","BAT","AR","BOWL"]:
                if role_min[r] > role_max[r]: raise ValueError(f"{r} minimum exceeds maximum.")
            final = optimize(edited, credits_cap, int(max_per_side), role_min, role_max, confirmed_only)
            st.session_state["final_xi"] = final
            st.session_state["final_format"] = fmt
            st.session_state["final_venue"] = target_venue
    except Exception as e:
        st.error(str(e))

if "final_xi" in st.session_state:
    final = st.session_state["final_xi"]
    st.divider()
    st.header("4. Final Small League team")
    st.caption(f"{st.session_state.get('final_format')} • {st.session_state.get('final_venue') or 'Venue not entered'}")
    st.dataframe(final, use_container_width=True, hide_index=True)
    a,b,c = st.columns(3)
    a.metric("Players",len(final))
    b.metric("Credits",f"{final['credits'].sum():.1f}")
    c.metric("Average research index",f"{final['balanced_score'].mean():.3f}")
    st.download_button("⬇️ Download final XI and audit", final.to_csv(index=False).encode(), "dream11_pre_match_xi.csv", "text/csv")
    st.warning("This is a research-ranking prototype, not a calibrated Dream11 fantasy-points model. Confirm the official XI, credits, venue, conditions and contest rules before entry.")

with st.expander("Research coverage, limitations and data attribution"):
    st.markdown("""
**Historical data:** Cricsheet open ball-by-ball archives, available by competition. Coverage differs by competition and format; it is not a complete global cricket database. Some matches are withheld. Data is released under the Open Data Commons Attribution License; credit Cricsheet when redistributing derived datasets.

**Important limitations in this prototype:**
- Exact player-name matching is used; name variants may cause unmatched records.
- Current app computes a relative performance index, not Dream11 fantasy points.
- This compact version does not yet reconstruct dismissal-based batting averages, bowling strike rates, batting positions, phase-by-phase overs, opponent matchups or weather/pitch reports.
- Manual research CSV is the fallback for missing coverage.
- The role/opportunity audit must be completed with verified information. Do not infer a player's bowling workload from the AR label.
- Never treat historical performance as a guarantee of future performance.
""")
st.caption("Historical source: Cricsheet (https://cricsheet.org/matches/). Check its coverage and licensing before use. No live match scoring is required.")

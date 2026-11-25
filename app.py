import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import preprocessor
import helper

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & DESIGN SYSTEM CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PULSE // WhatsApp Telemetry",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-base: #09090B;
    --bg-card: #111318;
    --bg-card-hover: #161922;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-accent: rgba(16, 185, 129, 0.35);
    --text-primary: #F4F4F5;
    --text-secondary: #A1A1AA;
    --text-muted: #52525B;
    --accent-emerald: #10B981;
    --accent-cyan: #06B6D4;
}

/* Global Typography & Canvas */
html, body, [class*="css"] {
    font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: var(--bg-base);
    color: var(--text-primary);
}

.stApp {
    background: radial-gradient(circle at 15% 0%, rgba(16, 185, 129, 0.07) 0%, transparent 40%),
                radial-gradient(circle at 85% 10%, rgba(6, 182, 212, 0.06) 0%, transparent 40%),
                #09090B;
}

/* Strip default Streamlit header/footer clutter */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(9, 9, 11, 0.7);
    backdrop-filter: blur(12px);
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #0C0D10;
    border-right: 1px solid var(--border-subtle);
}

/* Custom Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #09090B; }
::-webkit-scrollbar-thumb { background: #27272A; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #10B981; }

/* Hero Editorial Header */
.hero-wrap {
    padding: 0.5rem 0 1.75rem 0;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 1.75rem;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #34D399;
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(16, 185, 129, 0.25);
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 0.9rem;
}
.hero-dot {
    width: 6px;
    height: 6px;
    background: #10B981;
    border-radius: 50%;
    box-shadow: 0 0 8px #10B981;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(135deg, #FFFFFF 0%, #A1A1AA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    font-size: 0.98rem;
    color: var(--text-secondary);
    margin-top: 0.45rem;
}

/* Bento KPI Card */
.bento-kpi {
    background: linear-gradient(180deg, rgba(24, 27, 34, 0.85) 0%, rgba(17, 19, 24, 0.95) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.bento-kpi:hover {
    transform: translateY(-2px);
    border-color: var(--border-accent);
    box-shadow: 0 12px 30px -10px rgba(16, 185, 129, 0.15);
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-secondary);
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.15rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    margin: 0.35rem 0 0.25rem 0;
}
.kpi-delta {
    font-size: 0.78rem;
    color: #34D399;
}

/* Section Headers */
.section-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #10B981;
    margin-bottom: 0.15rem;
}
.section-heading {
    font-size: 1.35rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #F4F4F5;
    margin-bottom: 1rem;
}

/* Leaderboard Rows */
.leader-row {
    background: #111318;
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.6rem;
}
.leader-top {
    display: flex;
    justify-content: space-between;
    font-size: 0.88rem;
    margin-bottom: 0.4rem;
}
.leader-name { font-weight: 500; color: #F4F4F5; }
.leader-stat { font-family: 'JetBrains Mono', monospace; color: #34D399; font-size: 0.82rem; }
.leader-bar-bg {
    width: 100%;
    height: 6px;
    background: #1F232D;
    border-radius: 999px;
    overflow: hidden;
}
.leader-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #10B981, #06B6D4);
    border-radius: 999px;
}

/* Tabs Styling */
button[data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.04em;
    padding: 0.65rem 1.1rem !important;
}

/* Empty State Dropzone Card */
.empty-stage {
    border: 1px dashed rgba(255, 255, 255, 0.16);
    background: rgba(17, 19, 24, 0.6);
    border-radius: 20px;
    padding: 4rem 2rem;
    text-align: center;
    margin-top: 2rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. PLOTLY THEME HELPER
# -----------------------------------------------------------------------------
def style_plotly(fig, height=340):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,19,24,0.65)",
        font=dict(family="Space Grotesk, sans-serif", color="#A1A1AA", size=12),
        margin=dict(l=16, r=16, t=28, b=16),
        hoverlabel=dict(
            bgcolor="#18181B",
            bordercolor="#10B981",
            font=dict(family="JetBrains Mono, monospace", size=12, color="#F4F4F5")
        ),
        xaxis=dict(showgrid=False, linecolor="rgba(255,255,255,0.08)", tickfont=dict(size=11)),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", zeroline=False, tickfont=dict(size=11)),
    )
    return fig

# -----------------------------------------------------------------------------
# 3. SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="section-kicker">◈ TELEMETRY ENGINE</div>', unsafe_allow_html=True)
    st.markdown("### Chat Archive")
    uploaded_file = st.file_uploader(
        "Drop exported WhatsApp .txt",
        type=["txt"],
        label_visibility="collapsed"
    )

# -----------------------------------------------------------------------------
# 4. EMPTY LANDING STATE
# -----------------------------------------------------------------------------
if uploaded_file is None:
    st.markdown("""
<div class="hero-wrap">
<div class="hero-badge"><span class="hero-dot"></span> CONVERSATIONAL TELEMETRY v2.0</div>
<h1 class="hero-title">WhatsApp Chat Intelligence</h1>
<p class="hero-sub">Upload an exported WhatsApp text archive in the sidebar to map temporal rhythms, participant velocity, and lexical patterns.</p>
</div>
<div class="empty-stage">
<div class="section-kicker">AWAITING INPUT STREAM</div>
<h2 style="color:#F4F4F5; margin:0.4rem 0;">Upload your .txt export in the left panel</h2>
<p style="color:#71717A; max-width:520px; margin:0 auto;">WhatsApp → Open Chat → Menu → More → Export Chat → Without Media</p>
</div>
""", unsafe_allow_html=True)
    st.stop()

# -----------------------------------------------------------------------------
# 5. DATA INGESTION & FILTERING
# -----------------------------------------------------------------------------
bytes_data = uploaded_file.getvalue()
data = bytes_data.decode("utf-8")
df = preprocessor.preprocess(data)

user_list = df['user'].unique().tolist()
if 'group_notification' in user_list:
    user_list.remove('group_notification')
user_list.sort()
user_list.insert(0, "Overall")

with st.sidebar:
    st.markdown("---")
    st.markdown('<div class="section-kicker">SCOPE FILTER</div>', unsafe_allow_html=True)
    selected_user = st.selectbox("Participant", user_list, label_visibility="collapsed")

    active_df = df if selected_user == "Overall" else df[df['user'] == selected_user]
    date_min = active_df['only_date'].min()
    date_max = active_df['only_date'].max()
    total_days = max((date_max - date_min).days + 1, 1)

    st.markdown("---")
    st.markdown(f"""
<div style="font-family:'JetBrains Mono',monospace; font-size:0.75rem; color:#71717A; line-height:1.8;">
<div>WINDOW // <span style="color:#F4F4F5;">{date_min} → {date_max}</span></div>
<div>SPAN // <span style="color:#F4F4F5;">{total_days} DAYS</span></div>
<div>PARTICIPANTS // <span style="color:#34D399;">{len(user_list) - 1}</span></div>
</div>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 6. HERO HEADER & BENTO KPI GRID
# -----------------------------------------------------------------------------
num_messages, words, num_media_messages, num_links = helper.fetch_stats(selected_user, df)
avg_words = round(words / num_messages, 1) if num_messages else 0
msg_per_day = round(num_messages / total_days, 1)
media_pct = round((num_media_messages / num_messages) * 100, 1) if num_messages else 0

st.markdown(f"""
<div class="hero-wrap">
<div class="hero-badge"><span class="hero-dot"></span> ACTIVE VIEW // {selected_user.upper()}</div>
<h1 class="hero-title">{uploaded_file.name.replace('.txt', '')}</h1>
<p class="hero-sub">Behavioral breakdown across {total_days} active calendar days · {len(user_list)-1} detected participants</p>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
<div class="bento-kpi">
<div class="kpi-label"><span>01 / MESSAGES</span><span>MSG</span></div>
<div class="kpi-value">{num_messages:,}</div>
<div class="kpi-delta">↗ {msg_per_day} msgs / day avg</div>
</div>
""", unsafe_allow_html=True)

with c2:
    st.markdown(f"""
<div class="bento-kpi">
<div class="kpi-label"><span>02 / LEXICON</span><span>WRD</span></div>
<div class="kpi-value">{words:,}</div>
<div class="kpi-delta">≈ {avg_words} words / message</div>
</div>
""", unsafe_allow_html=True)

with c3:
    st.markdown(f"""
<div class="bento-kpi">
<div class="kpi-label"><span>03 / ARTIFACTS</span><span>MED</span></div>
<div class="kpi-value">{num_media_messages:,}</div>
<div class="kpi-delta">{media_pct}% of total traffic</div>
</div>
""", unsafe_allow_html=True)

with c4:
    st.markdown(f"""
<div class="bento-kpi">
<div class="kpi-label"><span>04 / REFERENCES</span><span>URL</span></div>
<div class="kpi-value">{num_links:,}</div>
<div class="kpi-delta">External links shared</div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 7. TABBED EDITORIAL WORKSPACE
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "01 // PULSE & TIMELINE",
    "02 // RHYTHM & MATRIX",
    "03 // LEXICON & EMOJIS",
    "04 // ARCHIVE EXPLORER"
])

# === TAB 1: PULSE & TIMELINE ===
with tab1:
    col_left, col_right = st.columns([2.2, 1])

    with col_left:
        st.markdown('<div class="section-kicker">TEMPORAL VELOCITY</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Daily Message Volume</div>', unsafe_allow_html=True)

        daily_tl = helper.daily_timeline(selected_user, df)
        fig_daily = go.Figure()
        fig_daily.add_trace(go.Scatter(
            x=daily_tl['only_date'],
            y=daily_tl['message'],
            mode='lines+markers',
            line=dict(color='#10B981', width=2.5, shape='spline'),
            marker=dict(size=6, color='#34D399', line=dict(width=1.5, color='#09090B')),
            fill='tozeroy',
            fillcolor='rgba(16, 185, 129, 0.14)',
            hovertemplate='<b>%{x}</b><br>Messages: %{y}<extra></extra>'
        ))
        st.plotly_chart(style_plotly(fig_daily, height=340), use_container_width=True)

    with col_right:
        st.markdown('<div class="section-kicker">MONTHLY AGGREGATE</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Month-over-Month</div>', unsafe_allow_html=True)

        monthly_tl = helper.monthly_timeline(selected_user, df)
        fig_month_tl = px.bar(
            monthly_tl,
            x='time',
            y='message',
            color_discrete_sequence=['#06B6D4']
        )
        fig_month_tl.update_traces(
            marker_line_width=0,
            hovertemplate='<b>%{x}</b><br>Messages: %{y}<extra></extra>'
        )
        st.plotly_chart(style_plotly(fig_month_tl, height=340), use_container_width=True)

    if selected_user == "Overall":
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="section-kicker">CONTRIBUTOR SHARE</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Most Active Participants</div>', unsafe_allow_html=True)

        x, percent_df = helper.most_busy_users(df)
        b_col1, b_col2 = st.columns([1.4, 1])

        with b_col1:
            fig_busy = px.bar(
                x=x.values,
                y=x.index,
                orientation='h',
                color=x.values,
                color_continuous_scale=['#0E7490', '#10B981', '#34D399']
            )
            fig_busy.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
            fig_busy.update_traces(hovertemplate='<b>%{y}</b><br>Messages: %{x}<extra></extra>')
            st.plotly_chart(style_plotly(fig_busy, height=310), use_container_width=True)

        with b_col2:
            for _, row in percent_df.head(6).iterrows():
                st.markdown(f"""
<div class="leader-row">
<div class="leader-top">
<span class="leader-name">{row['name']}</span>
<span class="leader-stat">{row['percent']}%</span>
</div>
<div class="leader-bar-bg">
<div class="leader-bar-fill" style="width: {min(row['percent'] * 2.5, 100)}%;"></div>
</div>
</div>
""", unsafe_allow_html=True)

# === TAB 2: RHYTHM & MATRIX ===
with tab2:
    st.markdown('<div class="section-kicker">24 × 7 TELEMETRY GRID</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Weekly Hourly Activity Heatmap</div>', unsafe_allow_html=True)

    raw_heatmap = helper.activity_heatmap(selected_user, df)
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    period_order = ['00-1'] + [f"{h}-{h+1}" for h in range(1, 23)] + ['23-00']

    ordered_heatmap = raw_heatmap.reindex(index=day_order, columns=period_order).fillna(0)

    fig_heat = go.Figure(data=go.Heatmap(
        z=ordered_heatmap.values,
        x=ordered_heatmap.columns,
        y=ordered_heatmap.index,
        colorscale=[
            [0.0, '#111318'],
            [0.2, '#064E3B'],
            [0.5, '#059669'],
            [0.8, '#10B981'],
            [1.0, '#6EE7B7']
        ],
        xgap=3,
        ygap=3,
        hovertemplate='<b>%{y}</b> · %{x} hrs<br>Messages: %{z}<extra></extra>'
    ))
    fig_heat.update_yaxes(autorange="reversed")
    st.plotly_chart(style_plotly(fig_heat, height=340), use_container_width=True)

    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.markdown('<div class="section-kicker">DAY DISTRIBUTION</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Busiest Days of the Week</div>', unsafe_allow_html=True)
        busy_day = helper.week_activity_map(selected_user, df).reindex(day_order).dropna()
        fig_day = px.bar(x=busy_day.index, y=busy_day.values, color_discrete_sequence=['#10B981'])
        fig_day.update_traces(hovertemplate='<b>%{x}</b><br>Messages: %{y}<extra></extra>')
        st.plotly_chart(style_plotly(fig_day, height=290), use_container_width=True)

    with r_col2:
        st.markdown('<div class="section-kicker">SEASONAL DISTRIBUTION</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Busiest Months</div>', unsafe_allow_html=True)
        busy_month = helper.month_activity_map(selected_user, df)
        fig_m = px.bar(x=busy_month.index, y=busy_month.values, color_discrete_sequence=['#8B5CF6'])
        fig_m.update_traces(hovertemplate='<b>%{x}</b><br>Messages: %{y}<extra></extra>')
        st.plotly_chart(style_plotly(fig_m, height=290), use_container_width=True)

# === TAB 3: LEXICON & EMOJIS ===
with tab3:
    l_col1, l_col2 = st.columns([1.15, 1])

    with l_col1:
        st.markdown('<div class="section-kicker">SEMANTIC CLOUD</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Dominant Vocabulary</div>', unsafe_allow_html=True)
        df_wc = helper.create_wordcloud(selected_user, df)
        if df_wc is not None:
            st.image(df_wc.to_array(), use_container_width=True)
        else:
            st.info("Not enough text messages to generate a WordCloud.")

    with l_col2:
        st.markdown('<div class="section-kicker">FREQUENCY RANKING</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Top 15 Filtered Words</div>', unsafe_allow_html=True)
        common_df = helper.most_common_words(selected_user, df).head(15)
        if not common_df.empty:
            fig_words = px.bar(
                common_df,
                x=1,
                y=0,
                orientation='h',
                color=1,
                color_continuous_scale=['#0E7490', '#34D399']
            )
            fig_words.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
            fig_words.update_traces(hovertemplate='<b>%{y}</b><br>Occurrences: %{x}<extra></extra>')
            st.plotly_chart(style_plotly(fig_words, height=380), use_container_width=True)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">EXPRESSIVE TELEMETRY</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Emoji Signature</div>', unsafe_allow_html=True)

    emoji_df = helper.emoji_helper(selected_user, df)
    if not emoji_df.empty:
        emoji_df.columns = ['Emoji', 'Count']
        e_col1, e_col2 = st.columns([1.2, 1])
        with e_col1:
            fig_emoji = px.pie(
                emoji_df.head(7),
                values='Count',
                names='Emoji',
                hole=0.58,
                color_discrete_sequence=['#10B981', '#06B6D4', '#8B5CF6', '#F59E0B', '#EC4899', '#3B82F6', '#6366F1']
            )
            fig_emoji.update_traces(textposition='inside', textinfo='label+percent', textfont_size=15)
            st.plotly_chart(style_plotly(fig_emoji, height=320), use_container_width=True)
        with e_col2:
            st.dataframe(emoji_df.head(15), use_container_width=True, height=320)
    else:
        st.info("No emojis detected for this selection.")

# === TAB 4: ARCHIVE EXPLORER ===
with tab4:
    st.markdown('<div class="section-kicker">RAW LOG INSPECTOR</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Search & Filter Messages</div>', unsafe_allow_html=True)

    query = st.text_input("Search keyword or phrase", placeholder="e.g., exam, lab, assignment, link...")
    explorer_df = active_df[['date', 'user', 'message']].copy()
    if query:
        explorer_df = explorer_df[explorer_df['message'].str.contains(query, case=False, na=False)]

    st.dataframe(explorer_df, use_container_width=True, height=450)
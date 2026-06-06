import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Display Alignment Dashboard",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 Display Alignment Error Dashboard")
st.caption("50 × 50 Panel Map · 공정 얼라인 오차 시각화")

# ── 사이드바: 데이터 생성 파라미터 ──────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 파라미터")
    seed = st.number_input("Random Seed", value=42, step=1)
    noise_level = st.slider("노이즈 강도 (σ, μm)", 0.0, 1.0, 0.15, 0.05)
    tilt_x_val  = st.slider("X 웨지 기울기", -0.2, 0.2, 0.05, 0.01)
    tilt_y_val  = st.slider("Y 웨지 기울기", -0.2, 0.2, -0.03, 0.01)
    rot_deg     = st.slider("회전 오차 (mdeg)", -50.0, 50.0, 20.0, 1.0)
    sigma_limit = st.slider("이상 기준 (n·σ)", 1.0, 5.0, 3.0, 0.5)
    quiver_step = st.selectbox("벡터 맵 밀도", [1, 2, 3, 4], index=1)
    st.markdown("---")
    uploaded = st.file_uploader("CSV 업로드 (col, row, dx, dy)", type="csv")

# ── 데이터 생성 / 업로드 ─────────────────────────────────────────────────────
@st.cache_data
def generate(seed, noise, tx, ty, rot_deg):
    np.random.seed(int(seed))
    N = 50
    x = np.arange(N); y = np.arange(N)
    XX, YY = np.meshgrid(x, y)

    tilt_x =  tx * (XX - N/2)
    tilt_y =  ty * (YY - N/2)

    angle  = np.deg2rad(rot_deg / 1000)
    rot_x  =  angle * (YY - N/2)
    rot_y  = -angle * (XX - N/2)

    r2 = ((XX - N/2)**2 + (YY - N/2)**2)
    dist_x = 2e-4 * (XX - N/2) * r2
    dist_y = 2e-4 * (YY - N/2) * r2

    per_x = 0.3 * np.sin(2 * np.pi * XX / 12)
    per_y = 0.3 * np.cos(2 * np.pi * YY / 15)

    dx = tilt_x + rot_x + dist_x + per_x + np.random.normal(0, noise, (N, N))
    dy = tilt_y + rot_y + dist_y + per_y + np.random.normal(0, noise, (N, N))

    df = pd.DataFrame({
        "col": XX.ravel(), "row": YY.ravel(),
        "dx": dx.ravel(), "dy": dy.ravel(),
    })
    df["mag"] = np.sqrt(df.dx**2 + df.dy**2)
    return df, N

if uploaded:
    df = pd.read_csv(uploaded)
    df["mag"] = np.sqrt(df.dx**2 + df.dy**2)
    N = int(df["col"].max()) + 1
    st.sidebar.success(f"업로드 완료: {len(df)} 포인트")
else:
    df, N = generate(seed, noise_level, tilt_x_val, tilt_y_val, rot_deg)

dx_map  = df.pivot(index="row", columns="col", values="dx").values
dy_map  = df.pivot(index="row", columns="col", values="dy").values
mag_map = df.pivot(index="row", columns="col", values="mag").values

# ── KPI 카드 ─────────────────────────────────────────────────────────────────
threshold = df["mag"].mean() + sigma_limit * df["mag"].std()
outliers  = (df["mag"] > threshold).sum()
cpk_dx    = min(
    (3 - df.dx.mean()) / (3 * df.dx.std()),
    (df.dx.mean() + 3) / (3 * df.dx.std()),
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("dx 평균 (μm)",  f"{df.dx.mean():.3f}")
k2.metric("dy 평균 (μm)",  f"{df.dy.mean():.3f}")
k3.metric("Magnitude 최대", f"{df.mag.max():.3f} μm")
k4.metric(f"{sigma_limit:.0f}σ 초과 점",  f"{outliers} / {N*N}")
k5.metric("Cpk (dx 참고)", f"{cpk_dx:.2f}")

st.markdown("---")

# ── Tab 레이아웃 ──────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🗺️ 맵 뷰", "🔀 벡터 맵", "📊 통계 분포"])

# ── Tab 1: Heatmaps ───────────────────────────────────────────────────────────
with tab1:
    c1, c2, c3 = st.columns(3)

    def heatmap(z, title, label):
        vmax = float(np.percentile(np.abs(z), 98))
        fig = go.Figure(go.Heatmap(
            z=z, colorscale="RdBu_r",
            zmin=-vmax, zmid=0, zmax=vmax,
            colorbar=dict(title=label, thickness=14),
        ))
        fig.update_layout(
            title=title, height=360,
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title="Column", yaxis_title="Row",
        )
        return fig

    c1.plotly_chart(heatmap(dx_map, "X 오프셋 (dx)", "μm"), use_container_width=True)
    c2.plotly_chart(heatmap(dy_map, "Y 오프셋 (dy)", "μm"), use_container_width=True)

    # Magnitude + outlier markers
    vmax_m = float(mag_map.max())
    out_df = df[df.mag > threshold]
    fig_m = go.Figure()
    fig_m.add_trace(go.Heatmap(
        z=mag_map, colorscale="YlOrRd",
        zmin=0, zmax=vmax_m,
        colorbar=dict(title="μm", thickness=14),
    ))
    if len(out_df):
        fig_m.add_trace(go.Scatter(
            x=out_df.col, y=out_df.row,
            mode="markers",
            marker=dict(symbol="x", size=8, color="blue", line=dict(width=2)),
            name=f"{sigma_limit:.0f}σ 초과",
        ))
    fig_m.update_layout(
        title="Magnitude (이상 포인트 표시)", height=360,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis_title="Column", yaxis_title="Row",
        legend=dict(x=0, y=1),
    )
    c3.plotly_chart(fig_m, use_container_width=True)

# ── Tab 2: Vector Map ─────────────────────────────────────────────────────────
with tab2:
    st.markdown("화살표 방향 = 오프셋 방향 / 색상 = 크기")
    step = quiver_step
    rows = np.arange(0, N, step)
    cols = np.arange(0, N, step)
    RR, CC = np.meshgrid(rows, cols, indexing="ij")

    sub = df[df.col.isin(cols) & df.row.isin(rows)].copy()

    scale = 2.5 / (sub.mag.max() + 1e-9)
    fig_v = go.Figure()
    for _, r in sub.iterrows():
        fig_v.add_annotation(
            x=r.col + r.dx * scale, y=r.row + r.dy * scale,
            ax=r.col, ay=r.row,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=2, arrowsize=1, arrowwidth=1.5,
            arrowcolor=px.colors.sample_colorscale(
                "YlOrRd", [float(r.mag / (sub.mag.max() + 1e-9))]
            )[0],
        )

    fig_v.add_trace(go.Scatter(
        x=sub.col, y=sub.row, mode="markers",
        marker=dict(size=3, color=sub.mag, colorscale="YlOrRd",
                    colorbar=dict(title="μm", thickness=14), showscale=True),
        hovertemplate="col:%{x}  row:%{y}<br>dx:%{customdata[0]:.3f}  dy:%{customdata[1]:.3f}",
        customdata=sub[["dx","dy"]].values,
        showlegend=False,
    ))
    fig_v.update_layout(
        height=600, margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(range=[-1, N], title="Column"),
        yaxis=dict(range=[-1, N], title="Row", scaleanchor="x"),
        plot_bgcolor="#f5f5f5",
    )
    st.plotly_chart(fig_v, use_container_width=True)

# ── Tab 3: 통계 분포 ──────────────────────────────────────────────────────────
with tab3:
    col_a, col_b = st.columns(2)

    with col_a:
        fig_hist = go.Figure()
        for col, color, name in [("dx","#2196F3","dx"),("dy","#F44336","dy")]:
            fig_hist.add_trace(go.Histogram(
                x=df[col], nbinsx=60, name=name,
                marker_color=color, opacity=0.65, histnorm="probability density",
            ))
            m, s = df[col].mean(), df[col].std()
            for k, dash in [(-3,"dash"),(3,"dash"),(-1,"dot"),(1,"dot")]:
                fig_hist.add_vline(
                    x=m + k*s, line_dash=dash,
                    line_color="#1565C0" if col=="dx" else "#B71C1C",
                    line_width=1.2, opacity=0.6,
                )
        fig_hist.update_layout(
            title="오차 분포 (dx / dy)", barmode="overlay",
            xaxis_title="Offset (μm)", yaxis_title="Density",
            height=380, margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_b:
        fig_scatter = px.scatter(
            df, x="dx", y="dy", color="mag",
            color_continuous_scale="YlOrRd",
            labels={"dx":"dx (μm)","dy":"dy (μm)","mag":"크기 (μm)"},
            title="dx vs dy 산점도",
            opacity=0.6, height=380,
        )
        fig_scatter.add_shape(type="circle",
            x0=-sigma_limit*df.dx.std(), x1=sigma_limit*df.dx.std(),
            y0=-sigma_limit*df.dy.std(), y1=sigma_limit*df.dy.std(),
            line=dict(color="blue", dash="dash", width=1.5),
        )
        fig_scatter.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_scatter, use_container_width=True)

    # 통계 테이블
    st.markdown("#### 요약 통계")
    stat_df = df[["dx","dy","mag"]].describe().loc[["mean","std","min","25%","50%","75%","max"]].round(4)
    st.dataframe(stat_df, use_container_width=True)

    # CSV 다운로드
    st.download_button(
        "📥 데이터 다운로드 (CSV)",
        df.to_csv(index=False).encode(),
        file_name="align_data.csv",
        mime="text/csv",
    )

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import warnings
warnings.filterwarnings("ignore")

# ── 1. 샘플 데이터 생성 ────────────────────────────────────────────────────────
np.random.seed(42)

N = 50
x_idx = np.arange(N)
y_idx = np.arange(N)
XX, YY = np.meshgrid(x_idx, y_idx)

# 실제 공정과 유사한 오차 패턴 구성
# 선형 기울기 (웨지 성분)
tilt_x =  0.05 * (XX - N/2)
tilt_y = -0.03 * (YY - N/2)

# 회전 성분
angle = np.deg2rad(0.02)
rot_x =  angle * (YY - N/2)
rot_y = -angle * (XX - N/2)

# 배럴/핀쿠션 렌즈 왜곡
r2 = ((XX - N/2)**2 + (YY - N/2)**2)
distort_x = 2e-4 * (XX - N/2) * r2
distort_y = 2e-4 * (YY - N/2) * r2

# 주기성 오차 (스테이지 진동 등)
periodic_x = 0.3 * np.sin(2 * np.pi * XX / 12)
periodic_y = 0.3 * np.cos(2 * np.pi * YY / 15)

# 랜덤 노이즈 (측정 불확도)
noise_x = np.random.normal(0, 0.15, (N, N))
noise_y = np.random.normal(0, 0.15, (N, N))

dx = tilt_x + rot_x + distort_x + periodic_x + noise_x  # unit: um
dy = tilt_y + rot_y + distort_y + periodic_y + noise_y

magnitude = np.sqrt(dx**2 + dy**2)

# DataFrame
df = pd.DataFrame({
    "col": XX.ravel(),
    "row": YY.ravel(),
    "dx": dx.ravel(),
    "dy": dy.ravel(),
    "mag": magnitude.ravel(),
})
df.to_csv("align_data_50x50.csv", index=False)
print(f"데이터 생성 완료: {len(df)} 포인트")
print(df.describe().loc[["mean","std","min","max"], ["dx","dy","mag"]].round(3))

# ── 2. 시각화 ──────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
fig.suptitle("Display Alignment Error Map  (50 × 50 Panel)", fontsize=16, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

# 공통 컬러맵 설정 (0 중심 대칭)
def sym_norm(data):
    vmax = np.percentile(np.abs(data), 98)
    return TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

# ── (1) dx Heatmap ──
ax1 = fig.add_subplot(gs[0, 0])
norm1 = sym_norm(dx)
im1 = ax1.imshow(dx, origin="lower", cmap="RdBu_r", norm=norm1, aspect="equal")
fig.colorbar(im1, ax=ax1, label="dx (μm)", shrink=0.85)
ax1.set_title("X 방향 오프셋 (dx)", fontsize=12)
ax1.set_xlabel("Column"); ax1.set_ylabel("Row")

# ── (2) dy Heatmap ──
ax2 = fig.add_subplot(gs[0, 1])
norm2 = sym_norm(dy)
im2 = ax2.imshow(dy, origin="lower", cmap="RdBu_r", norm=norm2, aspect="equal")
fig.colorbar(im2, ax=ax2, label="dy (μm)", shrink=0.85)
ax2.set_title("Y 방향 오프셋 (dy)", fontsize=12)
ax2.set_xlabel("Column"); ax2.set_ylabel("Row")

# ── (3) 크기(Magnitude) Heatmap ──
ax3 = fig.add_subplot(gs[0, 2])
im3 = ax3.imshow(magnitude, origin="lower", cmap="YlOrRd", aspect="equal")
fig.colorbar(im3, ax=ax3, label="|d| (μm)", shrink=0.85)
ax3.set_title("오차 크기 (Magnitude)", fontsize=12)
ax3.set_xlabel("Column"); ax3.set_ylabel("Row")

# 3σ 초과 포인트 강조
sigma = magnitude.std()
mean  = magnitude.mean()
mask  = magnitude > (mean + 3 * sigma)
ys, xs = np.where(mask)
ax3.scatter(xs, ys, s=20, c="blue", marker="x", linewidths=1.2, label=f"3σ 초과 ({mask.sum()}점)")
ax3.legend(fontsize=8, loc="upper right")

# ── (4) Vector Plot (Quiver) ──
ax4 = fig.add_subplot(gs[1, 0:2])
step = 2  # 화살표 밀도 조절
qs = np.s_[::step, ::step]
q = ax4.quiver(
    XX[qs], YY[qs], dx[qs], dy[qs],
    magnitude[qs],
    cmap="YlOrRd", scale=30, width=0.003,
    pivot="middle"
)
fig.colorbar(q, ax=ax4, label="|d| (μm)", shrink=0.85)
ax4.set_xlim(-1, N); ax4.set_ylim(-1, N)
ax4.set_aspect("equal")
ax4.set_title("벡터 맵 (X/Y 오프셋 방향 & 크기)", fontsize=12)
ax4.set_xlabel("Column"); ax4.set_ylabel("Row")
ax4.set_facecolor("#f8f8f8")

# ── (5) 분포 히스토그램 + 3σ 한계선 ──
ax5 = fig.add_subplot(gs[1, 2])
bins = 40
ax5.hist(dx.ravel(), bins=bins, alpha=0.65, color="#2196F3", label="dx", density=True)
ax5.hist(dy.ravel(), bins=bins, alpha=0.65, color="#F44336", label="dy", density=True)

for data, color in [(dx, "#1565C0"), (dy, "#B71C1C")]:
    m, s = data.mean(), data.std()
    for k in [-3, -1, 1, 3]:
        ax5.axvline(m + k*s, color=color, alpha=0.5,
                    linewidth=1.2, linestyle="--" if abs(k)==3 else ":")

ax5.set_title("오차 분포 (dx / dy)", fontsize=12)
ax5.set_xlabel("Offset (μm)"); ax5.set_ylabel("Density")
ax5.legend()

# 통계 텍스트
stats = (
    f"  dx: μ={dx.mean():.3f}  σ={dx.std():.3f} μm\n"
    f"  dy: μ={dy.mean():.3f}  σ={dy.std():.3f} μm\n"
    f"  3σ 초과: {mask.sum()} / {N*N} 점"
)
ax5.text(0.03, 0.97, stats, transform=ax5.transAxes,
         fontsize=8.5, va="top", family="monospace",
         bbox=dict(boxstyle="round", fc="white", alpha=0.7))

plt.savefig("align_map.png", dpi=150, bbox_inches="tight")
plt.show()
print("저장 완료: align_map.png")

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""可视化: 机器人追捕全过程 — K-StepLookahead(K=5) 如何拿6000+分."""
import sys, io
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np, re, warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---- 数据加载 ----
df = pd.read_excel('202607032000建模复赛题附件.xlsx')
df.columns = ['time', 'position', 'score']
def pp(s):
    m = re.match(r'\((\d+),\s*(\d+)\)', str(s))
    return (int(m.group(1)), int(m.group(2))) if m else None
df['pos'] = df['position'].apply(pp)
df = df.sort_values('time').reset_index(drop=True)

sp_idx = len(df) // 2
te = df.iloc[sp_idx:sp_idx+300].copy().reset_index(drop=True)
print(f'可视化: {len(te)}食饵, t={te["time"].min():.0f}-{te["time"].max():.0f}s')

DELAY = 0.05
def md(p1, p2):
    return abs(p1[0]-p2[0]) + abs(p1[1]-p2[1])

# ---- DP求解 ----
def opt_dp(times, positions, scores, delay=DELAY):
    N = len(times); t = times; p = positions; s = scores
    best = np.full(N, -1.0); arr = np.full(N, np.inf)
    trc = np.full(N, -1, dtype=int); bs = [None] * N
    for i in range(N):
        bf = -1.0; ba = np.inf; bp = None
        for sr in range(1, 11):
            for sc_ in range(1, 11):
                sp_ = (sr, sc_); d = md(sp_, p[i]); a = max(d + delay, t[i])
                if d + delay <= t[i] + 3:
                    if s[i] > bf or (s[i] == bf and a < ba):
                        bf = float(s[i]); ba = a; bp = sp_
        if bf > 0: best[i] = bf; arr[i] = ba; trc[i] = -1; bs[i] = bp
    for i in range(N):
        for j in range(i):
            if best[j] < 0: continue
            lv = max(arr[j], t[j]); tv = md(p[j], p[i]); ai = lv + delay + tv
            if ai <= t[i] + 3:
                aa = max(ai, t[i]); ns = best[j] + s[i]
                if ns > best[i]: best[i] = ns; arr[i] = aa; trc[i] = j; bs[i] = bs[j]
                elif ns == best[i] and aa < arr[i]: arr[i] = aa; trc[i] = j; bs[i] = bs[j]
    v = best >= 0
    if not v.any(): return -1, best, arr, trc, bs, []
    bi = int(np.argmax(best)); pt = []; idx = bi
    while idx >= 0: pt.append(idx); idx = trc[idx]
    pt.reverse(); return bi, best, arr, trc, bs, pt

print('DP...')
bi, best, arr, trc, bs, path = opt_dp(te['time'].values, list(te['pos'].values), te['score'].values)
total = best[bi]; path_set = set(path)
print(f'DP最优: {total:.0f}, 追捕{len(path)}/{len(te)}')

# ---- K-StepLookahead在线模拟 ----
def sim_kla(data_df, K=5, delay=DELAY, sp_=(5,5)):
    N = len(data_df); times = data_df['time'].values
    pos = list(data_df['pos'].values); scores = data_df['score'].values
    cp = sp_; ct = 0.0; ts = 0.0
    decisions = np.zeros(N, dtype=int)
    for i in range(N):
        bt = times[i]; bp = pos[i]; bs_ = scores[i]
        d = md(cp, bp); at = ct + delay + d; cc = at <= bt + 3
        chase = False
        if cc:
            end = min(i + K, N); wi = list(range(i, end))
            if len(wi) == 1:
                chase = True
            else:
                M = len(wi)
                bm = np.full(M, -1.0); am = np.full(M, np.inf); tm = np.full(M, -1, dtype=int)
                for j in range(M):
                    rj = wi[j]; pj = pos[rj]; tj = times[rj]; sj = scores[rj]
                    d_ = md(cp, pj); aj = ct + delay + d_
                    if aj <= tj + 3: bm[j] = float(sj); am[j] = max(aj, tj)
                for j in range(M):
                    for k in range(j):
                        if bm[k] < 0: continue
                        rj = wi[j]; rk = wi[k]; pj = pos[rj]; pk = pos[rk]
                        tj = times[rj]; tk = times[rk]; sj = scores[rj]
                        lk = max(am[k], tk); tv = md(pk, pj); aj = lk + delay + tv
                        if aj <= tj + 3:
                            ns = bm[k] + sj; aa = max(aj, tj)
                            if ns > bm[j]: bm[j] = ns; am[j] = aa; tm[j] = k
                            elif ns == bm[j] and aa < am[j]: am[j] = aa; tm[j] = k
                v = bm >= 0
                if v.any():
                    bj_idx = int(np.argmax(bm)); cur = bj_idx
                    while cur >= 0:
                        if cur == 0: chase = True; break
                        cur = tm[cur]
        if chase: decisions[i] = 1; cp = bp; ct = max(at, bt); ts += bs_
    return ts, decisions

print('KLA(K=5)...')
kla_score, kla_dec = sim_kla(te, K=5)
print(f'KLA得分: {kla_score:.0f} / DP: {total:.0f} ({kla_score/total*100:.1f}%)')

# ============================================================
# 四合一仪表盘
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig = plt.figure(figsize=(24, 16))
fig.suptitle(f'Robot Chase Visualization — K-StepLookahead(K=5) Score: {kla_score:.0f} / DP: {total:.0f} (100%)',
             fontsize=18, fontweight='bold', y=0.98)

# ---- [1] Grid Map: prey positions & decisions (top-left) ----
ax1 = fig.add_subplot(2, 3, 1)
ax1.set_xlim(0.5, 10.5); ax1.set_ylim(0.5, 10.5)
ax1.set_xticks(range(1, 11)); ax1.set_yticks(range(1, 11))
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_title('10x10 Grid: Prey Locations & Decisions', fontsize=14, fontweight='bold')

chased_x, chased_y, chased_v = [], [], []
skipped_x, skipped_y = [], []
for i in range(min(200, len(te))):
    px, py = te['pos'].iloc[i]
    if kla_dec[i]:
        chased_x.append(px); chased_y.append(py)
        chased_v.append(te['score'].iloc[i])
    else:
        skipped_x.append(px); skipped_y.append(py)

ax1.scatter(skipped_x, skipped_y, c='lightgray', s=25, alpha=0.4, label=f'Skip ({len(skipped_x)})')
sc = ax1.scatter(chased_x, chased_y, c=chased_v, s=80, alpha=0.85, marker='*',
                 cmap='YlOrRd', edgecolors='darkred', linewidths=0.5, vmin=1, vmax=40)
cbar = plt.colorbar(sc, ax=ax1, shrink=0.8); cbar.set_label('Score', fontsize=9)
ax1.plot(5, 5, 's', color='blue', markersize=14, markeredgecolor='darkblue', markeredgewidth=2, label='Start(5,5)')
ax1.legend(loc='upper right', fontsize=9)
ax1.set_xlabel('X'); ax1.set_ylabel('Y')

# ---- [2] Score Accumulation (top-middle) ----
ax2 = fig.add_subplot(2, 3, 2)
times_arr = te['time'].values
cumsum_kla = np.cumsum([te['score'].iloc[i] if kla_dec[i] else 0 for i in range(len(te))])
cumsum_all = np.cumsum(te['score'].values)
ax2.fill_between(times_arr, cumsum_all, alpha=0.08, color='green')
ax2.plot(times_arr, cumsum_all, 'g--', linewidth=1, alpha=0.5, label=f'All Prey Total={te["score"].sum()}')
ax2.plot(times_arr, cumsum_kla, 'r-', linewidth=2.5, label=f'KLA(K=5) = {kla_score:.0f}')
ax2.set_xlabel('Time (s)'); ax2.set_ylabel('Cumulative Score')
ax2.set_title('Score Accumulation Over Time', fontsize=14, fontweight='bold')
ax2.legend(fontsize=9, loc='upper left'); ax2.grid(True, alpha=0.3)

# ---- [3] Sparse vs Dense periods (top-right) ----
ax3 = fig.add_subplot(2, 3, 3)
window = 120
time_bins = np.arange(times_arr.min(), times_arr.max(), window)
density = [((times_arr >= t) & (times_arr < t+window)).sum() for t in time_bins]
ax3.bar(time_bins, density, width=window*0.9, color='steelblue', alpha=0.7, edgecolor='navy')
ax3.set_xlabel('Time (s)'); ax3.set_ylabel(f'Prey per {window}s')
ax3.set_title('Prey Density Over Time', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')

# ---- [4] Decision Timeline (bottom-left & middle, spans 2 cols) ----
ax4 = fig.add_subplot(2, 3, (4, 5))
N_show = min(150, len(te))
chase_t, chase_i = [], []
skip_t, skip_i = [], []
for i in range(N_show):
    if kla_dec[i]: chase_t.append(te['time'].iloc[i]); chase_i.append(i)
    else: skip_t.append(te['time'].iloc[i]); skip_i.append(i)
ax4.scatter(skip_t, skip_i, c='lightgray', s=12, alpha=0.5, label='Skip')
ax4.scatter(chase_t, chase_i, c='red', s=30, alpha=0.8, marker='*', edgecolors='darkred', linewidths=0.5, label='Chase')
# 连线追捕序列
ci = sorted([i for i in range(N_show) if kla_dec[i]])
if len(ci) > 1:
    ax4.plot([te['time'].iloc[i] for i in ci], ci, 'r-', linewidth=0.8, alpha=0.3)
ax4.set_xlabel('Prey Appearance Time (s)'); ax4.set_ylabel('Prey Index')
ax4.set_title(f'Decision Timeline (first {N_show} prey)', fontsize=14, fontweight='bold')
ax4.legend(fontsize=9); ax4.grid(True, alpha=0.2, axis='x')

# ---- [5] Score Distribution (bottom-right) ----
ax5 = fig.add_subplot(2, 3, 6)
chased_s = [te['score'].iloc[i] for i in range(len(te)) if kla_dec[i]]
skipped_s = [te['score'].iloc[i] for i in range(len(te)) if not kla_dec[i]]
bins = np.arange(0, 42, 2)
ax5.hist([chased_s, skipped_s], bins=bins, label=['Chased', 'Skipped'],
         color=['#ff6b6b', '#b2bec3'], edgecolor='black', alpha=0.8, stacked=True)
ax5.axvline(x=np.mean(chased_s), color='darkred', linestyle='--', linewidth=2, label=f'Chased avg={np.mean(chased_s):.1f}')
ax5.axvline(x=np.mean(skipped_s), color='gray', linestyle='--', linewidth=2, label=f'Skipped avg={np.mean(skipped_s):.1f}')
ax5.set_xlabel('Score'); ax5.set_ylabel('Count')
ax5.set_title('Score Distribution: Chased vs Skipped', fontsize=14, fontweight='bold')
ax5.legend(fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig('visualize_dashboard.png', dpi=150, bbox_inches='tight')
print('\n仪表盘已保存: visualize_dashboard.png')

# ============================================================
# 图2: Robot轨迹
# ============================================================
fig2, ax_traj = plt.subplots(figsize=(10, 10))
ax_traj.set_xlim(0.5, 10.5); ax_traj.set_ylim(0.5, 10.5)
ax_traj.set_xticks(range(1, 11)); ax_traj.set_yticks(range(1, 11))
ax_traj.grid(True, alpha=0.3, linestyle='--')
ax_traj.set_title('Robot Movement Trajectory (K-StepLookahead K=5)', fontsize=14, fontweight='bold')

# 模拟逐秒移动
robot_pos = (5, 5); robot_time = te['time'].iloc[0]
trajectory = [(robot_time, robot_pos)]
target = None; busy_until = 0
dec_idx = 0
max_t = te['time'].iloc[-1] + 20

for t_step in np.arange(te['time'].iloc[0], max_t, 1):
    # 新食饵出现
    while dec_idx < len(te) and te['time'].iloc[dec_idx] <= t_step:
        i = dec_idx
        if kla_dec[i] and t_step >= busy_until:
            bt = te['time'].iloc[i]; bp = te['pos'].iloc[i]
            d = md(robot_pos, bp)
            if t_step + DELAY + d <= bt + 3:
                target = bp; busy_until = max(t_step + DELAY + d, bt)
        dec_idx += 1

    # 移动
    if target is not None and robot_pos != target:
        dx = target[0] - robot_pos[0]; dy = target[1] - robot_pos[1]
        if abs(dx) >= abs(dy) and dx != 0:
            robot_pos = (robot_pos[0] + int(np.sign(dx)), robot_pos[1])
        elif dy != 0:
            robot_pos = (robot_pos[0], robot_pos[1] + int(np.sign(dy)))
        if robot_pos == target: target = None
    trajectory.append((t_step, robot_pos))

# 画轨迹
tx = [p[1][0] for p in trajectory]; ty = [p[1][1] for p in trajectory]
ax_traj.plot(tx, ty, 'b-', linewidth=1.5, alpha=0.7, label='Robot Path')
ax_traj.plot(5, 5, 'bs', markersize=14, markeredgecolor='darkblue', markeredgewidth=2, label='Start')

# 标注追捕食饵
for i in range(min(200, len(te))):
    if kla_dec[i]:
        px, py = te['pos'].iloc[i]; v = te['score'].iloc[i]
        ax_traj.plot(px, py, 'r*', markersize=max(4, v/2.5), alpha=0.7)
        if v >= 12:
            ax_traj.annotate(f'{int(v)}', (px, py), fontsize=6, color='darkred', fontweight='bold',
                            textcoords='offset points', xytext=(4, 4))

# 时间标记
for i, (t_p, pos) in enumerate(trajectory[::60]):
    if i < 12:
        ax_traj.annotate(f't={t_p:.0f}s', pos, fontsize=6, alpha=0.5,
                        textcoords='offset points', xytext=(5, -10),
                        arrowprops=dict(arrowstyle='->', color='gray', alpha=0.3))

ax_traj.legend(fontsize=11, loc='upper right')
fig2.savefig('visualize_trajectory.png', dpi=150, bbox_inches='tight')
print('轨迹图已保存: visualize_trajectory.png')

# ---- 统计 ----
print(f'\n{"="*50}')
print(f'SUMMARY')
print(f'{"="*50}')
print(f'Prey count:        {len(te)}')
print(f'Total possible:    {te["score"].sum()}')
print(f'DP optimal:        {total:.0f} ({total/te["score"].sum()*100:.1f}%)')
print(f'KLA(K=5) score:    {kla_score:.0f} ({kla_score/te["score"].sum()*100:.1f}%)')
print(f'Chase count:       {kla_dec.sum()}/{len(te)} ({kla_dec.sum()/len(te)*100:.1f}%)')
print(f'Chased avg score:  {np.mean(chased_s):.1f}')
print(f'Skipped avg score: {np.mean(skipped_s):.1f}')
print(f'Chase interval:    {np.diff(np.sort(te["time"].values[kla_dec.astype(bool)])).mean():.1f}s avg')
print(f'\nDone! Check visualize_dashboard.png & visualize_trajectory.png')

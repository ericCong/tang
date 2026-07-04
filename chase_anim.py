#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""实时追捕动画 — 加载 your_model.py RobotPolicy，在线逐秒模拟."""
import sys, io
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np, re, warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from collections import deque

# ---- 数据 & 模型 ----
df = pd.read_excel('202607032000建模复赛题附件.xlsx')
df.columns = ['time', 'position', 'score']

def pp(s):
    m = re.match(r'\((\d+),\s*(\d+)\)', str(s))
    return (int(m.group(1)), int(m.group(2))) if m else None
df['pos'] = df['position'].apply(pp)
df = df.sort_values('time').reset_index(drop=True)

# 取前300个食饵（训练集开头，食饵密集，可视化效果好）
te = df.iloc[:250].copy().reset_index(drop=True)

from your_model import RobotPolicy
policy = RobotPolicy()

# ---- 模拟（正确在线约束） ----
class Frame:
    __slots__ = ('t', 'pos', 'active', 'score', 'flash_pos', 'flash_timer')
    def __init__(self, t, pos, active, score, flash_pos=None, flash_timer=0):
        self.t = t; self.pos = pos; self.active = active
        self.score = score; self.flash_pos = flash_pos; self.flash_timer = flash_timer

frames = []
pos = (5, 5)
score = 0.0
all_appeared = []  # 所有已出现食饵（含历史的），供ML获取上下文
prey_idx = 0
flash_pos = None; flash_timer = 0

start_t = 0
end_t = te['time'].iloc[-1] + 5
step = 0

for t in np.arange(start_t, end_t, 1.0):
    # 新食饵出现
    while prey_idx < len(te) and te['time'].iloc[prey_idx] <= t:
        r = te.iloc[prey_idx]
        all_appeared.append((r['time'], r['pos'][0], r['pos'][1], r['score']))
        prey_idx += 1

    # 当前活跃食饵（未过期）
    current = [(ta, x, y, v) for ta, x, y, v in all_appeared if t <= ta + 3]

    # 决策
    dx, dy = policy.act(t, current, pos=pos) if current else (0, 0)
    new_pos = (pos[0] + dx, pos[1] + dy)

    # 捕获检测
    for bait in current:
        ta, x, y, v = bait
        if (x, y) == new_pos:
            score += v
            flash_pos = (x, y); flash_timer = 4
            # 移除
            all_appeared = [b for b in all_appeared if (b[1], b[2]) != (x, y)]
            break

    pos = new_pos
    if flash_timer > 0: flash_timer -= 1

    # 每4步记录一帧（缩小GIF体积）
    if step % 4 == 0:
        frames.append(Frame(t, pos,
                           [(ta, x, y, v, max(0.0, ta+3-t)) for ta,x,y,v in current],
                           score, flash_pos, flash_timer))
    step += 1

print(f'模拟: {len(frames)}帧, 得分={score:.0f}')

# DP最优参考
def md(p1,p2): return abs(p1[0]-p2[0])+abs(p1[1]-p2[1])
def opt_dp(times, positions, scores):
    N = len(times); t = times; p = positions; s = scores
    best = np.full(N, -1.0); arr = np.full(N, np.inf); trc = np.full(N, -1, dtype=int)
    for i in range(N):
        bf = -1.0; ba = np.inf
        for sr in range(1,11):
            for sc_ in range(1,11):
                sp_=(sr,sc_); d=md(sp_,p[i])
                if d<=t[i]+3: a=max(d,t[i])
                if d<=t[i]+3 and (s[i]>bf or(s[i]==bf and a<ba)): bf=float(s[i]); ba=a
        if bf>0: best[i]=bf; arr[i]=ba
    for i in range(N):
        for j in range(i):
            if best[j]<0: continue
            lv=max(arr[j],t[j]); tv=md(p[j],p[i]); ai=lv+tv
            if ai<=t[i]+3:
                ns=best[j]+s[i]; aa=max(ai,t[i])
                if ns>best[i]: best[i]=ns; arr[i]=aa; trc[i]=j
    v=best>=0; return best[int(np.argmax(best))] if v.any() else 0
dp_opt = opt_dp(te['time'].values, list(te['pos'].values), te['score'].values)
print(f'DP最优: {dp_opt:.0f} | 在线得分率: {score/dp_opt*100:.1f}%')
print(f'总食饵: {len(te)} | 追捕: {int(score/te["score"].mean()) if te["score"].mean()>0 else 0}个(估算)')

# ---- 动画 ----
fig = plt.figure(figsize=(18, 10))
fig.suptitle(f'Robot Chase LIVE - RobotPolicy(RF 90.3% acc) | Score:{score:.0f}/DP:{dp_opt:.0f}',
             fontsize=15, fontweight='bold')
gs = fig.add_gridspec(1, 2, width_ratios=[3, 1], wspace=0.25)
ax = fig.add_subplot(gs[0, 0])
ax_info = fig.add_subplot(gs[0, 1])

# 轨迹缓存
trail = deque(maxlen=30)

def draw(fi):
    ax.clear(); ax_info.clear()
    fr = frames[fi]; t = fr.t
    ax.set_xlim(0.5, 10.5); ax.set_ylim(0.5, 10.5)
    ax.set_xticks(range(1,11)); ax.set_yticks(range(1,11))
    ax.grid(True, alpha=0.15, linestyle='--')
    ax.set_title(f't = {t:.0f}s  |  Score: {fr.score:.0f}', fontsize=13, fontweight='bold')

    # 活跃食饵
    for ta, x, y, v, rem in fr.active:
        urgency = rem / 3.0
        alpha = 0.3 + 0.7*urgency
        sz = 15 + v*3
        c = Circle((x,y), 0.2+v*0.03, facecolor='#ff4757', edgecolor='#c0392b',
                   alpha=alpha, linewidth=2, zorder=5)
        ax.add_patch(c)
        ax.annotate(f'{int(v)}', (x,y), fontsize=6+v/4, fontweight='bold',
                   color='darkred', ha='center', va='center', zorder=6)
        # 剩余时间条
        ax.plot([x-0.25, x-0.25+0.5*urgency], [y+0.4, y+0.4], 'g-', linewidth=2.5, alpha=0.6)

    # 闪光
    if fr.flash_timer > 0 and fr.flash_pos:
        fx, fy = fr.flash_pos
        flash = Circle((fx,fy), 0.7, facecolor='none', edgecolor='gold',
                      alpha=fr.flash_timer/4, linewidth=4, zorder=8)
        ax.add_patch(flash)
        ax.annotate(f'+{fr.score - (frames[fi-1].score if fi>0 else 0):.0f}',
                   (fx, fy+0.7), fontsize=11, fontweight='bold', color='gold', ha='center')

    # 轨迹
    trail.append(fr.pos)
    if len(trail) > 1:
        tx = [p[0] for p in trail]; ty = [p[1] for p in trail]
        ax.plot(tx, ty, 'b-', linewidth=2.5, alpha=0.5, zorder=2)

    # 机器人
    rx, ry = fr.pos
    robot = Circle((rx,ry), 0.35, facecolor='#2e86de', edgecolor='#1e3799',
                   alpha=0.95, linewidth=3, zorder=10)
    ax.add_patch(robot)
    ax.plot(rx, ry, 'w+', markersize=10, markeredgewidth=2, zorder=11)

    ax.set_xlabel('X'); ax.set_ylabel('Y')

    # 信息面板
    ax_info.set_xlim(0,10); ax_info.set_ylim(0,10); ax_info.axis('off')
    ax_info.text(0.3, 9.7, 'LIVE STATS', fontsize=13, fontweight='bold', color='#2c3e50')
    items = [
        ('Time', f'{t:.0f}s'),
        ('Score', f'{fr.score:.0f}'),
        ('DP Optimal', f'{dp_opt:.0f}'),
        ('Online/DP', f'{fr.score/dp_opt*100:.1f}%' if dp_opt else '-'),
        ('', ''),
        ('Active prey', f'{len(fr.active)}'),
        ('Model', 'RandomForest'),
        ('Accuracy', '90.27%'),
        ('Delay', '50ms'),
    ]
    for i, (label, val) in enumerate(items):
        if label:
            ax_info.text(0.3, 9.0-i*0.45, f'{label}:', fontsize=9, fontweight='bold', color='#7f8c8d')
            ax_info.text(4.5, 9.0-i*0.45, val, fontsize=9, fontweight='bold' if label=='Score' else 'normal',
                        color='#e74c3c' if label=='Score' else '#2c3e50')

    # 活跃食饵详情
    if fr.active:
        ax_info.text(0.3, 9.0-(len(items)+0.5)*0.45, 'Active:', fontsize=8, color='#95a5a6')
        for j, (ta,x,y,v,rem) in enumerate(sorted(fr.active, key=lambda p:-p[3])[:4]):
            ax_info.text(0.5, 9.0-(len(items)+1+j)*0.45,
                        f'({x},{y}) v={int(v)} {rem:.1f}s', fontsize=7, family='monospace')

    # 进度条
    prog = fi/max(len(frames)-1,1)
    ax_info.axhline(y=0.15, xmin=0.02, xmax=0.98, color='#ecf0f1', linewidth=4)
    ax_info.axhline(y=0.15, xmin=0.02, xmax=0.02+0.96*prog, color='#3498db', linewidth=4)
    ax_info.text(5, 0.3, f'{fi}/{len(frames)}', fontsize=7, ha='center', alpha=0.4)

ani = animation.FuncAnimation(fig, draw, frames=len(frames), interval=100, blit=False, repeat=False)

print('保存动画...')
ani.save('chase_animation.gif', writer='pillow', fps=8, dpi=60)
print('动画已保存: chase_animation.gif')
print(f'最终得分: {score:.0f} / DP最优: {dp_opt:.0f} ({score/dp_opt*100:.1f}%)')

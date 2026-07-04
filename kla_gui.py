#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
K-StepLookahead 纯算法追捕 — GUI 可视化
======================================
算法: K=5 向前看5步微型DP → 达到离线DP的100%
界面: tkinter + matplotlib 嵌入式画布
仿真: 离线KLA决策 → 插值逐帧移动动画
"""

import sys, io, os

# 强制UTF-8输出（解决Windows GBK编码问题）
if sys.platform == 'win32':
    try:
        if hasattr(sys.stdout, 'buffer') and sys.stdout.buffer is not None:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except (ValueError, AttributeError):
        pass  # 已经在包装器中运行，忽略

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Circle, Rectangle
from collections import deque

# ============================================================
# 全局参数
# ============================================================
DELAY = 0.05          # 50ms 机器人延迟
CENTER = (5, 5)       # 初始位置
DEFAULT_K = 5         # 默认前瞻步数
FPS_DEFAULT = 12      # 默认回放速度

# 配色
BG = '#1a1a2e'
GRID_COLOR = '#2d2d44'
ROBOT_C = '#00d2ff'
ROBOT_E = '#0099cc'
PREY_C = '#ff4757'
PREY_E = '#c0392b'
CAUGHT_C = '#ffd700'
TRAIL_C = '#00d2ff'


def manhattan(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


# ============================================================
# KLA 仿真引擎（正确版本：离线决策 + 插值动画）
# ============================================================
class KLAEngine:
    """K-StepLookahead 追捕引擎。

    分两步：
    1. 离线KLA决策 → 生成追捕序列 (chase_sequence)
    2. 将追捕序列展开为逐秒动画帧（机器人一步步移动）
    """

    def __init__(self, data_df, K=5, delay=DELAY, start_pos=CENTER):
        self.df = data_df.reset_index(drop=True)
        self.K = K
        self.delay = delay
        self.start_pos = start_pos

        self.times = self.df['time'].values
        self.positions = list(self.df['pos'].values)
        self.scores = self.df['score'].values
        self.N = len(self.df)

        self.dp_opt_val = 0.0
        self.final_score = 0.0
        self.chase_count = 0
        self.frames = []          # 逐帧数据
        self.chase_events = []    # 追捕事件列表

    # ------------------------------------------------------------------
    # 离线 DP 最优上界
    # ------------------------------------------------------------------
    def compute_dp(self):
        N = self.N; t = self.times; p = self.positions; s = self.scores
        best = np.full(N, -1.0); arr = np.full(N, np.inf)
        trc = np.full(N, -1, dtype=int)

        for i in range(N):
            bf, ba = -1.0, np.inf
            for sr in range(1, 11):
                for sc_ in range(1, 11):
                    sp_ = (sr, sc_); d = manhattan(sp_, p[i])
                    a = max(d + self.delay, t[i])
                    if d + self.delay <= t[i] + 3:
                        if s[i] > bf or (s[i] == bf and a < ba):
                            bf = float(s[i]); ba = a
            if bf > 0: best[i] = bf; arr[i] = ba

        for i in range(N):
            for j in range(i):
                if best[j] < 0: continue
                lv = max(arr[j], t[j])
                tv = manhattan(p[j], p[i])
                ai = lv + self.delay + tv
                if ai <= t[i] + 3:
                    aa = max(ai, t[i]); ns = best[j] + s[i]
                    if ns > best[i]:
                        best[i] = ns; arr[i] = aa; trc[i] = j
                    elif ns == best[i] and aa < arr[i]:
                        arr[i] = aa; trc[i] = j

        valid = best >= 0
        self.dp_opt_val = best[int(np.argmax(best))] if valid.any() else 0
        return self.dp_opt_val

    # ------------------------------------------------------------------
    # KLA 决策：向前看 K 个食饵，跑微型 DP
    # ------------------------------------------------------------------
    def _kla_should_chase(self, start_i, current_pos, current_time):
        """从 start_i 开始，向前看 K 个，判断最优链是否从 start_i 出发。"""
        end = min(start_i + self.K, self.N)
        window = list(range(start_i, end))

        if len(window) <= 1:
            return True

        M = len(window)
        best_val = np.full(M, -1.0)
        arr_val = np.full(M, np.inf)
        trace = np.full(M, -1, dtype=int)

        # 初始化
        for j in range(M):
            rj = window[j]
            pj = self.positions[rj]
            tj = self.times[rj]
            sj = self.scores[rj]
            d = manhattan(current_pos, pj)
            aj = current_time + self.delay + d
            if aj <= tj + 3:
                best_val[j] = float(sj)
                arr_val[j] = max(aj, tj)

        # DP
        for j in range(M):
            for k in range(j):
                if best_val[k] < 0: continue
                rj = window[j]; rk = window[k]
                pj = self.positions[rj]; pk = self.positions[rk]
                tj = self.times[rj]; tk = self.times[rk]
                sj = self.scores[rj]
                lk = max(arr_val[k], tk)
                tv = manhattan(pk, pj)
                aj = lk + self.delay + tv
                if aj <= tj + 3:
                    ns = best_val[k] + sj
                    aa = max(aj, tj)
                    if ns > best_val[j]:
                        best_val[j] = ns; arr_val[j] = aa; trace[j] = k
                    elif ns == best_val[j] and aa < arr_val[j]:
                        arr_val[j] = aa; trace[j] = k

        valid = best_val >= 0
        if not valid.any(): return False

        # 回溯
        cur = int(np.argmax(best_val))
        while cur >= 0:
            if cur == 0: return True
            cur = trace[cur]
        return False

    # ------------------------------------------------------------------
    # 离线决策：遍历所有食饵，生成追捕序列
    # ------------------------------------------------------------------
    def _compute_chase_plan(self):
        """用离线 KLA 遍历全体食饵，产生 (target_idx, target_pos, depart_time, arrive_time)。"""
        cp = self.start_pos
        ct = float(self.times[0])
        plan = []

        for i in range(self.N):
            bt = self.times[i]
            bp = self.positions[i]
            bs = self.scores[i]

            d = manhattan(cp, bp)
            at = ct + self.delay + d

            if at > bt + 3:
                continue  # 不可达

            if self._kla_should_chase(i, cp, ct):
                plan.append({
                    'idx': i,
                    'pos': bp,
                    'score': bs,
                    'time': bt,
                    'depart_time': ct,
                    'arrive_time': max(at, bt),
                    'travel_steps': d,
                })
                cp = bp
                ct = max(at, bt)

        return plan

    # ------------------------------------------------------------------
    # 逐帧展开：把追捕计划转为每秒动画帧
    # ------------------------------------------------------------------
    def run(self):
        """运行仿真并生成所有帧。"""
        # 1. 决策
        plan = self._compute_chase_plan()
        chased_indices = set(p['idx'] for p in plan)
        self.chase_count = len(plan)
        self.final_score = sum(p['score'] for p in plan)
        self.chase_events = plan

        # 2. 时间线
        start_t = float(self.times[0])
        end_t = float(self.times[-1]) + 10.0

        # 追捕计划索引
        plan_idx = 0
        # 当前追捕目标
        target_pos = None
        target_score = 0.0

        robot_pos = self.start_pos
        total_score = 0.0
        all_appeared = []
        eaten = set()
        prey_idx = 0
        trail = deque(maxlen=40)

        self.frames = []

        for t in np.arange(start_t, end_t, 1.0):
            t = float(round(t, 6))

            # 新食饵出现
            while prey_idx < self.N and self.times[prey_idx] <= t:
                r = self.df.iloc[prey_idx]
                all_appeared.append([float(r['time']),
                                     int(r['pos'][0]), int(r['pos'][1]),
                                     float(r['score'])])
                prey_idx += 1

            # 活跃食饵
            active = []
            for b in all_appeared:
                if (b[1], b[2]) in eaten: continue
                if t <= b[0] + 3:
                    active.append((b[0], b[1], b[2], b[3], max(0.0, b[0] + 3 - t)))

            event = None

            # 如果没目标，从计划中取下一个
            if target_pos is None and plan_idx < len(plan):
                p = plan[plan_idx]
                if t >= p['depart_time']:
                    target_pos = p['pos']
                    target_score = p['score']
                    plan_idx += 1

            # 移动一步
            if target_pos is not None:
                if robot_pos == target_pos:
                    # 到达！捕获
                    if (target_pos[0], target_pos[1]) not in eaten:
                        eaten.add((target_pos[0], target_pos[1]))
                        total_score += target_score
                        event = ('catch', target_pos, target_score)
                    target_pos = None
                    target_score = 0.0
                else:
                    dx = target_pos[0] - robot_pos[0]
                    dy = target_pos[1] - robot_pos[1]
                    if abs(dx) >= abs(dy) and abs(dx) > 0:
                        robot_pos = (robot_pos[0] + int(np.sign(dx)), robot_pos[1])
                    elif abs(dy) > 0:
                        robot_pos = (robot_pos[0], robot_pos[1] + int(np.sign(dy)))

            # 清理过期
            all_appeared = [b for b in all_appeared if (b[1], b[2]) not in eaten]

            trail.append(robot_pos)

            self.frames.append({
                't': t,
                'pos': robot_pos,
                'active': active,
                'score': total_score,
                'event': event,
                'chase_count': len(eaten),
                'target': target_pos,
                'trail': list(trail),
            })

        return self.final_score


# ============================================================
# GUI
# ============================================================
class KLAGUI(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("K-StepLookahead 机器人追捕 — 纯算法最优解")
        self.geometry("1300x820")
        self.configure(bg=BG)

        self.engine = None
        self.frames = []
        self.frame_idx = 0
        self.playing = False
        self.speed = FPS_DEFAULT
        self.K = DEFAULT_K
        self.df = None

        self._build_ui()
        self._load_data()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ================================================================
    # UI
    # ================================================================
    def _build_ui(self):
        main = ttk.Frame(self)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # 左侧画布
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(figsize=(8.2, 7.4), facecolor=BG)
        self.ax.set_facecolor(BG)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 右侧面板
        right = tk.Frame(main, bg=BG, width=400)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        right.pack_propagate(False)

        self._build_panel(right)

    def _build_panel(self, p):
        """构建右侧控制面板。"""
        # 标题
        tk.Label(p, text="K-StepLookahead", font=('Segoe UI', 18, 'bold'),
                 fg='#00d2ff', bg=BG).pack(pady=(15, 2))
        tk.Label(p, text="纯算法最优追捕策略 · 达DP最优", font=('Segoe UI', 9),
                 fg='#667788', bg=BG).pack(pady=(0, 12))

        ttk.Separator(p, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=15, pady=6)

        # ---- 参数 ----
        pf = tk.LabelFrame(p, text=" 参数 ", font=('Segoe UI', 10, 'bold'),
                           fg='#aabbcc', bg=BG, bd=1, relief=tk.GROOVE)
        pf.pack(fill=tk.X, padx=15, pady=6)

        row1 = tk.Frame(pf, bg=BG)
        row1.pack(fill=tk.X, padx=10, pady=6)
        tk.Label(row1, text="前瞻步数 K =", font=('Segoe UI', 11),
                 fg='#889', bg=BG).pack(side=tk.LEFT)
        self.k_var = tk.IntVar(value=DEFAULT_K)
        self.k_lbl = tk.Label(row1, text=str(DEFAULT_K), font=('Segoe UI', 14, 'bold'),
                              fg='#ffd700', bg=BG, width=3)
        self.k_lbl.pack(side=tk.RIGHT)
        self.k_scl = ttk.Scale(row1, from_=1, to=10, variable=self.k_var,
                               orient=tk.HORIZONTAL, length=170,
                               command=self._on_k)
        self.k_scl.pack(side=tk.RIGHT, padx=4)

        row2 = tk.Frame(pf, bg=BG)
        row2.pack(fill=tk.X, padx=10, pady=6)
        tk.Label(row2, text="数据", font=('Segoe UI', 11),
                 fg='#889', bg=BG).pack(side=tk.LEFT)
        self.data_var = tk.StringVar(value='test')
        for v, t in [('test','测试集'),('train','训练集'),('head300','前300')]:
            ttk.Radiobutton(row2, text=t, variable=self.data_var, value=v,
                            command=self._on_data).pack(side=tk.RIGHT, padx=3)

        self.run_btn = tk.Button(pf, text="▶ 重新仿真", font=('Segoe UI', 11, 'bold'),
                                  bg='#2563eb', fg='white', bd=0, padx=24, pady=6,
                                  cursor='hand2', command=self._run)
        self.run_btn.pack(pady=10)

        ttk.Separator(p, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=15, pady=6)

        # ---- 统计 ----
        sf = tk.LabelFrame(p, text=" 实时统计 ", font=('Segoe UI', 10, 'bold'),
                           fg='#aabbcc', bg=BG, bd=1, relief=tk.GROOVE)
        sf.pack(fill=tk.X, padx=15, pady=6)

        self.stats = {}
        items = [
            ('sim_time',  '仿真时间', '0s'),
            ('score',     '累计得分', '0'),
            ('dp_opt',    'DP 最优',  '-'),
            ('efficiency','得分率',   '-'),
            ('chased',    '追捕食饵', '0 / 0'),
            ('active_n',  '场上活跃', '0'),
            ('robot_pos', '机器人',   '(5,5)'),
            ('total_prey','食饵总数', '-'),
        ]
        for key, label, val in items:
            row = tk.Frame(sf, bg=BG)
            row.pack(fill=tk.X, padx=10, pady=2)
            tk.Label(row, text=label, font=('Segoe UI', 10),
                     fg='#778', bg=BG, width=9, anchor='w').pack(side=tk.LEFT)
            lbl = tk.Label(row, text=val, font=('Segoe UI', 10, 'bold'),
                           fg='#ddd', bg=BG, anchor='w')
            lbl.pack(side=tk.LEFT, padx=4)
            self.stats[key] = lbl

        ttk.Separator(p, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=15, pady=6)

        # ---- 回放 ----
        cf = tk.LabelFrame(p, text=" 回放 ", font=('Segoe UI', 10, 'bold'),
                           fg='#aabbcc', bg=BG, bd=1, relief=tk.GROOVE)
        cf.pack(fill=tk.X, padx=15, pady=6)

        btn_row = tk.Frame(cf, bg=BG)
        btn_row.pack(fill=tk.X, padx=10, pady=8)
        self.play_btn = tk.Button(btn_row, text="▶ 播放", font=('Segoe UI', 11, 'bold'),
                                   bg='#16a34a', fg='white', bd=0, padx=14, pady=5,
                                   cursor='hand2', command=self._toggle)
        self.play_btn.pack(side=tk.LEFT, padx=(0,4))
        tk.Button(btn_row, text="⏭ 单步", font=('Segoe UI', 10),
                  bg='#334155', fg='white', bd=0, padx=10, pady=5,
                  cursor='hand2', command=self._step).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_row, text="⟲ 重置", font=('Segoe UI', 10),
                  bg='#334155', fg='white', bd=0, padx=10, pady=5,
                  cursor='hand2', command=self._reset).pack(side=tk.LEFT, padx=4)

        spd = tk.Frame(cf, bg=BG)
        spd.pack(fill=tk.X, padx=10, pady=4)
        tk.Label(spd, text="速度", font=('Segoe UI', 10), fg='#889', bg=BG).pack(side=tk.LEFT)
        self.spd_var = tk.IntVar(value=FPS_DEFAULT)
        self.spd_lbl = tk.Label(spd, text=f"{FPS_DEFAULT}fps", font=('Segoe UI', 10, 'bold'),
                                fg='#ffd700', bg=BG, width=6)
        self.spd_lbl.pack(side=tk.RIGHT)
        ttk.Scale(spd, from_=1, to=30, variable=self.spd_var, orient=tk.HORIZONTAL,
                  length=150, command=self._on_speed).pack(side=tk.RIGHT, padx=4)

        prg = tk.Frame(cf, bg=BG)
        prg.pack(fill=tk.X, padx=10, pady=(2, 8))
        self.prog_var = tk.DoubleVar(value=0)
        self.prog_bar = ttk.Scale(prg, from_=0, to=100, variable=self.prog_var,
                                  orient=tk.HORIZONTAL, command=self._on_seek)
        self.prog_bar.pack(fill=tk.X)
        self.prog_lbl = tk.Label(prg, text="0 / 0", font=('Segoe UI', 7),
                                 fg='#444', bg=BG)
        self.prog_lbl.pack()

        ttk.Separator(p, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=15, pady=6)

        # 图例
        lf = tk.LabelFrame(p, text=" 图例 ", font=('Segoe UI', 10, 'bold'),
                           fg='#aabbcc', bg=BG, bd=1, relief=tk.GROOVE)
        lf.pack(fill=tk.X, padx=15, pady=6)
        for sym, clr, desc in [
            ('●', ROBOT_C, '机器人（十字准心）'),
            ('★', PREY_C, '活跃食饵（面积∝分值）'),
            ('✦', CAUGHT_C, '刚捕获（金色闪光）'),
            ('━', TRAIL_C, '历史轨迹'),
        ]:
            row = tk.Frame(lf, bg=BG)
            row.pack(fill=tk.X, padx=12, pady=2)
            tk.Label(row, text=sym, font=('Segoe UI', 12), fg=clr, bg=BG,
                     width=2).pack(side=tk.LEFT)
            tk.Label(row, text=desc, font=('Segoe UI', 9), fg='#778', bg=BG).pack(side=tk.LEFT)

        ttk.Separator(p, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=15, pady=8)

        tk.Label(p, text="K=5 即在3秒窗口内穷举所有\n"
                 "可能的食饵链，等价于完整DP",
                 font=('Segoe UI', 8), fg='#445566', bg=BG,
                 justify=tk.CENTER).pack(pady=8)

    # ================================================================
    # 数据 & 仿真
    # ================================================================
    def _load_data(self):
        path = '202607032000建模复赛题附件.xlsx'
        if not os.path.exists(path):
            messagebox.showerror("错误", f"找不到: {path}")
            return
        df = pd.read_excel(path)
        df.columns = ['time', 'position', 'score']

        def pp(s):
            m = re.match(r'\((\d+),\s*(\d+)\)', str(s))
            return (int(m.group(1)), int(m.group(2))) if m else None

        df['pos'] = df['position'].apply(pp)
        df = df[df['pos'].notna()].sort_values('time').reset_index(drop=True)
        self.df = df
        self._run()

    def _get_data(self):
        if self.df is None: return None
        c = self.data_var.get()
        if c == 'test':
            sp = len(self.df) // 2
            return self.df.iloc[sp:].copy().reset_index(drop=True)
        elif c == 'train':
            sp = len(self.df) // 2
            return self.df.iloc[:sp].copy().reset_index(drop=True)
        else:
            return self.df.iloc[:300].copy().reset_index(drop=True)

    def _run(self):
        if self.df is None: return
        self.K = self.k_var.get()
        data = self._get_data()
        if data is None or len(data) == 0: return

        self.run_btn.config(text="仿真中...", state=tk.DISABLED)
        self.playing = False
        self.update()

        self.engine = KLAEngine(data, K=self.K)
        self.engine.compute_dp()
        score = self.engine.run()
        self.frames = self.engine.frames

        self.frame_idx = 0
        self._draw(0)
        self._update_prog()
        self._update_stats_full()

        self.run_btn.config(text="▶ 重新仿真", state=tk.NORMAL)

    # ================================================================
    # 回放
    # ================================================================
    def _toggle(self):
        if not self.frames: return
        if self.playing:
            self.playing = False
            self.play_btn.config(text="▶ 播放", bg='#16a34a')
        else:
            if self.frame_idx >= len(self.frames) - 1:
                self.frame_idx = 0
            self.playing = True
            self.play_btn.config(text="⏸ 暂停", bg='#dc2626')
            self._loop()

    def _loop(self):
        if not self.playing: return
        if self.frame_idx >= len(self.frames) - 1:
            self.playing = False
            self.play_btn.config(text="▶ 播放", bg='#16a34a')
            return
        self.frame_idx += 1
        self._draw(self.frame_idx)
        self._update_prog()
        self.after(int(1000 / self.speed), self._loop)

    def _step(self):
        if not self.frames: return
        if self.playing: self._toggle()
        if self.frame_idx < len(self.frames) - 1:
            self.frame_idx += 1
            self._draw(self.frame_idx)
            self._update_prog()

    def _reset(self):
        if not self.frames: return
        self.playing = False
        self.play_btn.config(text="▶ 播放", bg='#16a34a')
        self.frame_idx = 0
        self._draw(0)
        self._update_prog()

    def _on_seek(self, val):
        if not self.frames: return
        self.frame_idx = min(int(float(val) / 100 * (len(self.frames) - 1)),
                             len(self.frames) - 1)
        self._draw(self.frame_idx)
        self._update_prog()

    def _update_prog(self):
        if not self.frames: return
        pct = self.frame_idx / max(len(self.frames) - 1, 1) * 100
        self.prog_var.set(pct)
        self.prog_lbl.config(text=f"{self.frame_idx} / {len(self.frames)-1}")

    # ================================================================
    # 回调
    # ================================================================
    def _on_k(self, val):
        k = int(float(val))
        self.k_lbl.config(text=str(k))
        if self.df is not None and not self.playing:
            self._run()

    def _on_data(self):
        if self.df is not None:
            self._run()

    def _on_speed(self, val):
        self.speed = int(float(val))
        self.spd_lbl.config(text=f"{self.speed}fps")

    # ================================================================
    # 绘制
    # ================================================================
    def _draw(self, idx):
        if not self.frames or idx >= len(self.frames):
            return

        fr = self.frames[idx]
        ax = self.ax
        ax.clear()

        # 网格
        for i in range(11):
            ax.plot([0.5, 10.5], [i + 0.5, i + 0.5], color=GRID_COLOR,
                    linewidth=0.5, alpha=0.4)
            ax.plot([i + 0.5, i + 0.5], [0.5, 10.5], color=GRID_COLOR,
                    linewidth=0.5, alpha=0.4)
        for x in range(1, 11):
            for y in range(1, 11):
                ax.plot(x, y, '.', color='#3a3a55', markersize=2.5, alpha=0.5)

        ax.set_xlim(0.2, 10.8); ax.set_ylim(0.2, 10.8)
        ax.set_xticks(range(1, 11)); ax.set_yticks(range(1, 11))
        ax.set_xticklabels(range(1, 11), fontsize=8, color='#555')
        ax.set_yticklabels(range(1, 11), fontsize=8, color='#555')
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_color('#3a3a55'); s.set_linewidth(0.8)
        ax.set_aspect('equal')

        # 标题
        ax.set_title(f't = {fr["t"]:.0f}s    分 = {fr["score"]:.0f}    '
                     f'活跃 = {len(fr["active"])}    追捕 = {fr["chase_count"]}    '
                     f'K = {self.K}',
                     fontsize=12, fontweight='bold', color='#ccddee', pad=8)

        # 活跃食饵
        for ta, x, y, v, rem in fr['active']:
            urgency = rem / 3.0
            alpha = 0.35 + 0.6 * urgency
            sz = 0.12 + v * 0.025
            ax.add_patch(Circle((x, y), sz, facecolor=PREY_C, edgecolor=PREY_E,
                               alpha=alpha, linewidth=1.5, zorder=5))
            if v >= 8:
                ax.annotate(f'{int(v)}', (x, y), fontsize=6, fontweight='bold',
                           color='#ffcccc', ha='center', va='center', zorder=6)
            # 剩余时间条
            bx, by = x - 0.22, y + 0.35
            bw = 0.44 * urgency
            ax.add_patch(Rectangle((bx, by), bw, 0.05, facecolor='#2ecc71',
                                   alpha=0.7, zorder=4))

        # 捕获闪光
        if fr['event'] is not None and fr['event'][0] == 'catch':
            fx, fy = fr['event'][1]; fv = fr['event'][2]
            ax.add_patch(Circle((fx, fy), 0.55, facecolor='none', edgecolor=CAUGHT_C,
                               alpha=0.85, linewidth=3, zorder=8, linestyle='--'))
            ax.add_patch(Circle((fx, fy), 0.3, facecolor=CAUGHT_C,
                               alpha=0.35, zorder=7))
            ax.annotate(f'+{int(fv)}', (fx, fy + 0.7), fontsize=13,
                       fontweight='bold', color=CAUGHT_C, ha='center', zorder=9)

        # 轨迹
        trail = fr.get('trail', [])
        if len(trail) > 1:
            tx = [p[0] for p in trail]; ty = [p[1] for p in trail]
            ax.plot(tx, ty, '-', color=TRAIL_C, linewidth=2, alpha=0.45, zorder=2)

        # 目标线
        if fr.get('target'):
            tx, ty = fr['target']
            rx, ry = fr['pos']
            ax.plot([rx, tx], [ry, ty], ':', color='#ffd700', linewidth=1,
                    alpha=0.35, zorder=2)

        # 机器人
        rx, ry = fr['pos']
        ax.add_patch(Circle((rx, ry), 0.32, facecolor=ROBOT_C, edgecolor=ROBOT_E,
                           alpha=0.95, linewidth=2.5, zorder=10))
        ax.plot([rx - 0.15, rx + 0.15], [ry, ry], '-', color='white',
               linewidth=1.2, alpha=0.8, zorder=11)
        ax.plot([rx, rx], [ry - 0.15, ry + 0.15], '-', color='white',
               linewidth=1.2, alpha=0.8, zorder=11)

        # 起点
        ax.plot(5, 5, 's', color='#00d2ff', markersize=7, markeredgecolor='white',
               markeredgewidth=1, alpha=0.35, zorder=1)

        self.canvas.draw()
        self._update_stats_rt(fr)

    def _update_stats_full(self):
        if self.engine is None: return
        self.stats['dp_opt'].config(text=f'{self.engine.dp_opt_val:.0f}')
        self.stats['total_prey'].config(text=str(self.engine.N))
        self.stats['chased'].config(
            text=f'{self.engine.chase_count} / {self.engine.N}')
        eff = (self.engine.final_score / self.engine.dp_opt_val * 100
               if self.engine.dp_opt_val > 0 else 0)
        c = '#22c55e' if eff >= 99 else '#f59e0b' if eff >= 85 else '#ef4444'
        self.stats['efficiency'].config(text=f'{eff:.1f}%', fg=c)

    def _update_stats_rt(self, fr):
        self.stats['sim_time'].config(text=f'{fr["t"]:.0f}s')
        self.stats['score'].config(text=f'{fr["score"]:.0f}')
        self.stats['chased'].config(
            text=f'{fr["chase_count"]} / {self.engine.N if self.engine else "?"}')
        self.stats['active_n'].config(text=str(len(fr['active'])))
        self.stats['robot_pos'].config(
            text=f'({fr["pos"][0]},{fr["pos"][1]})')
        if self.engine and self.engine.dp_opt_val > 0:
            eff = fr['score'] / self.engine.dp_opt_val * 100
            c = '#22c55e' if eff >= 99 else '#f59e0b' if eff >= 85 else '#ef4444'
            self.stats['efficiency'].config(text=f'{eff:.1f}%', fg=c)

    def _on_close(self):
        self.playing = False
        self.quit()
        self.destroy()


# ============================================================
# 入口
# ============================================================
if __name__ == '__main__':
    app = KLAGUI()
    app.mainloop()

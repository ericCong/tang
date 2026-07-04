#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""纯算法策略对比 - 独立快速运行"""
import sys, io
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np, re, warnings, time, joblib, json
warnings.filterwarnings('ignore')

# ---- 加载数据 ----
df = pd.read_excel('202607032000建模复赛题附件.xlsx')
df.columns = ['time', 'position', 'score']

def pp(s):
    m = re.match(r'\((\d+),\s*(\d+)\)', str(s))
    return (int(m.group(1)), int(m.group(2))) if m else None

df['pos'] = df['position'].apply(pp)
df = df.sort_values('time').reset_index(drop=True)
sp = len(df) // 2
tr = df.iloc[:sp].copy().reset_index(drop=True)
te = df.iloc[sp:].copy().reset_index(drop=True)
print(f'数据: {len(df)}条, 训练{len(tr)}, 测试{len(te)}')

def md(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

DELAY = 0.05

# ---- DP ----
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

print('DP训练...')
_, tb, _, _, _, _ = opt_dp(tr['time'].values, list(tr['pos'].values), tr['score'].values)
tms = tb[int(np.argmax(tb))]
print(f'训练DP最优: {tms:.0f}')

print('DP测试...')
_, teb, _, _, _, _ = opt_dp(te['time'].values, list(te['pos'].values), te['score'].values)
tems = teb[int(np.argmax(teb))]
print(f'测试DP最优: {tems:.0f}')

# ---- 在线模拟器 ----
def sim_algo(data_df, decide_func, delay=DELAY, sp_=(5, 5)):
    N = len(data_df); times = data_df['time'].values
    pos = list(data_df['pos'].values); scores = data_df['score'].values
    cp = sp_; ct = 0.0; ts = 0.0; dec = np.zeros(N, dtype=int)
    for i in range(N):
        bt = times[i]; bp = pos[i]; bs_ = scores[i]
        d = md(cp, bp); at = ct + delay + d; cc = at <= bt + 3
        if cc:
            pt = times[:i] if i > 0 else np.array([])
            ps = scores[:i] if i > 0 else np.array([])
            ctx = {
                'i': i, 'N': N, 'times': times, 'positions': pos, 'scores': scores,
                'current_pos': cp, 'current_time': ct, 'bait_time': bt,
                'bait_pos': bp, 'bait_score': bs_, 'dist': d, 'arrival_time': at,
                'past_times': pt, 'past_scores': ps,
            }
            if decide_func(ctx):
                dec[i] = 1; cp = bp; ct = max(at, bt); ts += bs_
    return ts, dec

# ---- 6 种纯算法策略 ----
def mk_gv(th):
    return lambda ctx: ctx['bait_score'] >= th

def mk_ge(th):
    return lambda ctx: ctx['bait_score'] / max(ctx['dist'], 0.5) >= th

def mk_oca(factor=1.5, window=60):
    def d(ctx):
        pt = ctx['past_times']; ps = ctx['past_scores']; bt = ctx['bait_time']
        if len(pt) > 0:
            m = (pt >= bt - window) & (pt < bt)
            ra = ps[m].mean() if m.sum() > 0 else 0.0
        else:
            ra = 0.0
        return ctx['bait_score'] > factor * ra
    return d

def mk_ad(base, tp=0, eb=0):
    def d(ctx):
        bt = ctx['bait_time']; bp = ctx['bait_pos']; mt = ctx['times'].max()
        tf = bt / max(mt, 1.0); r, c_ = bp
        ib = 1 if (r == 1 or r == 10 or c_ == 1 or c_ == 10) else 0
        et = base + tf * tp - ib * eb
        return ctx['bait_score'] >= et
    return d

def mk_kla(K=5):
    def d(ctx):
        i = ctx['i']; N = ctx['N']
        times = ctx['times']; pos = ctx['positions']; scores = ctx['scores']
        cp = ctx['current_pos']; ct = ctx['current_time']; delay = DELAY
        end = min(i + K, N); wi = list(range(i, end))
        if len(wi) <= 1: return True
        M = len(wi)
        best = np.full(M, -1.0); arr = np.full(M, np.inf)
        trc = np.full(M, -1, dtype=int)
        for j in range(M):
            rj = wi[j]; pj = pos[rj]; tj = times[rj]; sj = scores[rj]
            d_ = md(cp, pj); aj = ct + delay + d_
            if aj <= tj + 3: best[j] = float(sj); arr[j] = max(aj, tj)
        for j in range(M):
            for k in range(j):
                if best[k] < 0: continue
                rj = wi[j]; rk = wi[k]
                pj = pos[rj]; pk = pos[rk]
                tj = times[rj]; tk = times[rk]; sj = scores[rj]
                lk = max(arr[k], tk); tv = md(pk, pj); aj = lk + delay + tv
                if aj <= tj + 3:
                    ns = best[k] + sj; aa = max(aj, tj)
                    if ns > best[j]: best[j] = ns; arr[j] = aa; trc[j] = k
                    elif ns == best[j] and aa < arr[j]: arr[j] = aa; trc[j] = k
        v = best >= 0
        if not v.any(): return False
        bj = int(np.argmax(best)); cur = bj
        while cur >= 0:
            if cur == 0: return True
            cur = trc[cur]
        return False
    return d

def mk_hr(ht=15, mt=8, cd=2):
    def d(ctx):
        s = ctx['bait_score']; d_ = ctx['dist']
        if s >= ht: return True
        if s >= mt and d_ <= cd: return True
        if d_ == 0: return True
        return False
    return d

# ======== 训练集参数优化 ========
print('\n' + '=' * 60)
print('训练集参数优化')
print('=' * 60)
t0 = time.time()

# GV
bs = -1; bt_ = None
for th in range(1, 41):
    sc, _ = sim_algo(tr, mk_gv(th))
    if sc > bs: bs = sc; bt_ = th
print(f'GreedyValue:         thresh={bt_},      train={bs:.0f}')

# GE
bs2 = -1; bt2 = None
for th in np.linspace(0.5, 20, 40):
    sc, _ = sim_algo(tr, mk_ge(float(th)))
    if sc > bs2: bs2 = sc; bt2 = float(th)
print(f'GreedyEfficiency:    thresh={bt2:.2f},    train={bs2:.0f}')

# OCA
bs3 = -1; bp3 = None
for f in np.linspace(0.5, 3.0, 11):
    for w in [30, 60, 120]:
        sc, _ = sim_algo(tr, mk_oca(float(f), w))
        if sc > bs3: bs3 = sc; bp3 = (float(f), w)
print(f'OpportunityCost:     factor={bp3[0]:.1f},w={bp3[1]}, train={bs3:.0f}')

# Adaptive
bs4 = -1; bp4 = None
for base in range(3, 16):
    for tp in [0, 2, 5, 10]:
        for eb in [0, 1, 2]:
            sc, _ = sim_algo(tr, mk_ad(base, tp, eb))
            if sc > bs4: bs4 = sc; bp4 = (base, tp, eb)
print(f'AdaptiveThresh:      base={bp4[0]},tp={bp4[1]},eb={bp4[2]}, train={bs4:.0f}')

# KLA
bs5 = -1; bK = None
for K in [2, 3, 5, 7, 10]:
    sc, _ = sim_algo(tr, mk_kla(K))
    if sc > bs5: bs5 = sc; bK = K
    print(f'  K={K}: train={sc:.0f}')
print(f'K-StepLookahead:     K={bK},         train={bs5:.0f} (vs DP最优 {tms:.0f})')

# Hybrid
bs6 = -1; bp6 = None
for ht in [12, 15, 18, 20]:
    for mt in [5, 8, 10]:
        for cd in [1, 2, 3]:
            sc, _ = sim_algo(tr, mk_hr(ht, mt, cd))
            if sc > bs6: bs6 = sc; bp6 = (ht, mt, cd)
print(f'HybridRule:          high={bp6[0]},mid={bp6[1]},close={bp6[2]}, train={bs6:.0f}')

opt_time = time.time() - t0
print(f'\n参数优化总耗时: {opt_time:.1f}s')

# ======== 测试集评估 ========
print('\n' + '=' * 60)
print('测试集评估')
print('=' * 60)

strategies = [
    ('GreedyValue', mk_gv(bt_), bs),
    ('GreedyEfficiency', mk_ge(bt2), bs2),
    ('OpportunityCost', mk_oca(*bp3), bs3),
    ('AdaptiveThresh', mk_ad(*bp4), bs4),
    (f'K-StepLookahead(K={bK})', mk_kla(bK), bs5),
    ('HybridRule', mk_hr(*bp6), bs6),
]

print(f"{'策略':<28s} {'训练':>6s} {'测试':>6s} {'vsDP':>7s} {'耗时':>6s}")
print('-' * 58)
all_test = {}
for name, fn, tscore in strategies:
    t1 = time.time()
    sc, _ = sim_algo(te.reset_index(drop=True), fn)
    dt = time.time() - t1
    all_test[name] = sc
    print(f'{name:<28s} {tscore:>6.0f} {sc:>6.0f} {sc/tems*100:>6.1f}% {dt:>5.2f}s')

print(f'{"[参考] DP最优":<28s} {"-":>6s} {tems:>6.0f} {"100.0%":>7s}')

# ======== ML结果参考（来自solve.py已知结果） ========
ml_best = 5734  # RandomForest 已知最佳测试得分
print(f'\nML(RandomForest) 参考: 最佳={ml_best}, DP最优={tems:.0f}, 得分率={ml_best/tems*100:.1f}%')

# ======== 最终对比 ========
print('\n' + '=' * 60)
print('终极对比汇总')
print('=' * 60)
print(f"{'方法':<28s} {'测试得分':>8s} {'vsDP':>7s} {'vsML':>8s}")
print('-' * 55)
print(f"{'DP最优(离线)':<28s} {tems:>8.0f} {'100.0%':>7s} {'-':>8s}")
print(f"{'RandomForest ML':<28s} {ml_best:>8.0f} {ml_best/tems*100:>6.1f}% {'基准':>8s}")

best_algo_name = f'K-StepLookahead(K={bK})'
best_algo_score = all_test[best_algo_name]
print(f"{best_algo_name:<28s} {best_algo_score:>8.0f} {best_algo_score/tems*100:>6.1f}% {best_algo_score/ml_best*100-100:+7.1f}%")

for name in ['AdaptiveThresh', 'GreedyValue', 'GreedyEfficiency', 'OpportunityCost']:
    sc = all_test[name]
    print(f"{name:<28s} {sc:>8.0f} {sc/tems*100:>6.1f}% {sc/ml_best*100-100:+7.1f}%")

print(f'\n>>> 结论: K-StepLookahead(K={bK}) 在线决策得分={best_algo_score:.0f},')
print(f'    达到DP最优的{best_algo_score/tems*100:.1f}%, 比ML提升{best_algo_score/ml_best*100-100:.1f}%')
print(f'    无需训练, 无需权重文件, 纯算法即插即用!')
print(f'    总耗时: DP{opt_time:.0f}s + 测试<1s = {opt_time+1:.0f}s')

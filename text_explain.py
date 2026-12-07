# 글 판정 근거: 선형 모델이라 점수 = 절편 + Σ(조각 TF-IDF 값 × 조각 가중치)로 정확히 나뉨
#  → 어떤 글자 조각이 AI 쪽/사람 쪽으로 밀었는지, 단어마다 얼마나 밀었는지 보여 줌
import html, re
from collections import Counter
import numpy as np


class Explainer:
    def __init__(self, pipe):
        self.v, self.lr = pipe.steps[0][1], pipe.steps[-1][1]
        self.an = self.v.build_analyzer()
        self.vocab = self.v.vocabulary_
        self.names = self.v.get_feature_names_out()
        self.w = self.lr.coef_[0]
        self.b = float(self.lr.intercept_[0])

    def explain(self, text, top=8):
        x = self.v.transform([text])
        c = x.data * self.w[x.indices]                       # 조각별 기여
        contrib = dict(zip(x.indices.tolist(), c.tolist()))
        order = np.argsort(c)
        def pick(idx):
            out = []
            for i in idx:
                g = self.names[x.indices[i]]
                k = g.strip()
                if len(k) < 2 or any(k in o or o in k for o, _ in out): continue   # 한 글자 조각, 겹치는 조각은 뺌
                out.append((k, float(c[i])))
                if len(out) == top: break
            return out
        ai = pick(order[::-1]); ai = [t for t in ai if t[1] > 0]
        hu = pick(order); hu = [t for t in hu if t[1] < 0]
        # 단어별 기여: 각 조각의 기여를 그 조각이 나온 횟수로 나눠 단어마다 더함 (char_wb는 단어 경계를 넘지 않음)
        cnt = Counter(self.an(text))
        words = []
        for m in re.finditer(r"\S+", text):
            s = 0.0
            for g in self.an(m.group(0)):
                j = self.vocab.get(g)
                if j is not None and j in contrib: s += contrib[j] / cnt[g]
            words.append((m.start(), m.end(), s))
        return dict(score=float(c.sum() + self.b), intercept=self.b, ai=ai, human=hu, words=words)


def highlight_html(text, words, limit=6000):
    """단어마다 AI 쪽(빨강)·사람 쪽(초록) 정도로 배경색. 진할수록 많이 민 단어"""
    if not words: return ""
    m = max(1e-9, np.percentile([abs(s) for _, _, s in words], 95))
    out, pos = [], 0
    for a, b, s in words:
        if a >= limit: break
        out.append(html.escape(text[pos:a]).replace("\n", "<br>"))
        al = min(1.0, abs(s) / m) * 0.55
        col = f"rgba(220,38,38,{al:.2f})" if s > 0 else f"rgba(22,163,74,{al:.2f})"
        out.append(f'<span style="background:{col};border-radius:3px;padding:0 1px" title="{s:+.3f}">{html.escape(text[a:b])}</span>')
        pos = b
    tail = "" if pos >= len(text) or pos >= limit else html.escape(text[pos:limit])
    more = "<br>…(이하 생략)" if len(text) > limit else ""
    return f'<div style="line-height:1.9;font-size:15px">{"".join(out)}{tail}{more}</div>'


def score_bar_html(score, lo, hi, lo_lim=-6.0, hi_lim=6.0, show_score=False):
    """점수 막대: 왼쪽 사람 쪽(초록), 가운데 판단 보류(회색), 오른쪽 AI 쪽(빨강). 검은 막대가 이 글·그림의 위치"""
    f = lambda v: (min(max(v, lo_lim), hi_lim) - lo_lim) / (hi_lim - lo_lim) * 100
    lab = f'<div style="position:absolute;top:-8px;left:calc({f(score):.1f}% - 30px);width:60px;text-align:center;font-size:12px;font-weight:700">{score:.2f}</div>' if show_score else ""
    hold_lab = f'<div style="position:absolute;top:32px;left:{(f(lo)+f(hi))/2:.1f}%;transform:translateX(-50%);font-size:12px;color:#6b7280">판단 보류</div>' if hi - lo > 1e-6 else ""
    return f'''<div style="position:relative;height:50px;margin:10px 0 4px">
<div style="position:absolute;top:10px;left:0;width:{f(lo):.1f}%;height:14px;background:#16a34a40;border-radius:7px 0 0 7px"></div>
<div style="position:absolute;top:10px;left:{f(lo):.1f}%;width:{f(hi)-f(lo):.1f}%;height:14px;background:#9ca3af55"></div>
<div style="position:absolute;top:10px;left:{f(hi):.1f}%;right:0;height:14px;background:#dc262640;border-radius:0 7px 7px 0"></div>
<div style="position:absolute;top:2px;left:calc({f(score):.1f}% - 2px);width:4px;height:30px;background:#111;border-radius:2px"></div>
<div style="position:absolute;top:32px;left:0;font-size:12px;color:#15803d">사람 쪽</div>
{hold_lab}
<div style="position:absolute;top:32px;right:0;font-size:12px;color:#b91c1c">AI 쪽</div>{lab}
</div>'''

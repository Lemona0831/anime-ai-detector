# web/index.template.html + Kaggle 결과(web_info.json) → web/index.html (배포용)
import json, sys, os
D = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(sys.argv[1]))
MODEL_URL = sys.argv[2]; MODEL_BYTES = int(sys.argv[3])
pct = lambda f: f"{f*100:.1f}%"
stats = dict(human=R["test_human"], ai=R["test_ai"])
if "novelai" in R: stats["novelai"] = R["novelai"]
if "novelai" in R:
    lim = f"배울 때 보지 않은 종류의 AI(NovelAI)로 만든 그림 {R['novelai']['n']:,}장 중에서는 {pct(R['novelai']['ai'])}만 ‘AI일 가능성 높음’으로 찾았어요."
else:
    lim = "배울 때 보지 않은 종류의 AI로 만든 그림은 더 자주 놓칠 수 있어요."
lim += f" 시험한 그림 중 사람 그림의 {pct(R['test_human']['hold'])}, AI 그림의 {pct(R['test_ai']['hold'])}는 ‘판단 보류’로 나왔어요."
t = open(os.path.join(D, "index.template.html"), encoding="utf-8").read()
rep = {"MODEL_URL": MODEL_URL, "MODEL_BYTES": str(MODEL_BYTES), "ORT_BASE": "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/",
       "HI_INT8": repr(R["hi"]), "LO_INT8": repr(R["lo"]), "STATS_JSON": json.dumps(stats),
       "{{AUC}}": f"{R['test_auc_int8']:.3f}", "{{FP}}": pct(R["test_human"]["ai"]), "{{FN}}": pct(R["test_ai"]["human"]),
       "{{TP}}": pct(R["test_ai"]["ai"]), "{{NTEST}}": f"{R['test_human']['n']+R['test_ai']['n']:,}", "{{NHUM}}": f"{R['test_human']['n']:,}", "{{NAI}}": f"{R['test_ai']['n']:,}", "{{LIMIT}}": lim}
for k, v in rep.items():
    assert k in t, k
    t = t.replace(k, v)
open(os.path.join(D, "index.html"), "w", encoding="utf-8").write(t)
print("ok", len(t))

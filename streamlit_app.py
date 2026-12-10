# 애니 그림 AI 판별기 (서버판, Streamlit Community Cloud)
# 브라우저판과 같은 int8 ONNX 모델. 그림은 3×3 조각 평균으로 판정 (기준선·수치는 image_tiles_info.json)
import io, json, os, time
import numpy as np, streamlit as st, onnxruntime as ort
from PIL import Image, ImageFilter
from huggingface_hub import hf_hub_download

REPO = os.environ.get("MODEL_REPO", "lemona05/anime-ai-detector")
st.set_page_config(page_title="AI 판별기 (그림·글)", page_icon="🔎", layout="centered")
# 가독성: 본문 글자·줄 간격을 키우고, 설명(caption)을 너무 흐리지 않게
st.markdown("""<style>
.stMarkdown p, .stMarkdown li { font-size: 1.05rem; line-height: 1.75; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #4b5563 !important; opacity: 1 !important; font-size: 0.92rem; line-height: 1.65; }
h3 { margin-top: 1.4rem !important; }
[data-testid="stExpander"] summary p { font-weight: 600; font-size: 1rem; }
.stTabs [data-baseweb="tab"] p { font-size: 1.1rem; font-weight: 600; }
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="모델을 불러오는 중이에요 (처음 한 번, 약 1분)")
def load():
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    sess = ort.InferenceSession(hf_hub_download(REPO, "model_int8.onnx"), so, providers=["CPUExecutionProvider"])
    return sess, json.load(open(hf_hub_download(REPO, "web_info.json")))

TI_IMG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "image_tiles_info.json")))

def jpeg90(im):
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90); buf.seek(0)
    return Image.open(buf).convert("RGB")

def preprocess(raw):
    """조각 방식 전처리: 투명 → 흰 배경, 짧은 변을 672 이하로 줄이고(최소 224) JPEG 90, 가로·세로 3칸씩 224×224 조각 9개"""
    im = Image.open(io.BytesIO(raw))
    if im.width * im.height > 60e6: raise ValueError("그림이 너무 커요")
    im = im.convert("RGBA")
    bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[3]); im = bg
    s = max(min(1.0, 672 / min(im.size)), 224 / min(im.size))
    if abs(s - 1) > 1e-6: im = im.resize((max(224, round(im.width * s)), max(224, round(im.height * s))), Image.BICUBIC)
    im = jpeg90(im); a = np.asarray(im); H, W = a.shape[:2]
    ys = sorted({0, (H - 224) // 2, H - 224}); xs = sorted({0, (W - 224) // 2, W - 224})
    boxes = [(x, y) for y in ys for x in xs]
    return im, [a[y:y + 224, x:x + 224] for x, y in boxes], boxes

def heatmap(img, patches, boxes):
    """조각 9개의 히트맵을 원래 자리에 붙여 그림 전체 히트맵으로 (겹치는 곳은 평균)"""
    a = np.asarray(img, np.float32); H, W = a.shape[:2]
    acc = np.zeros((H, W), np.float32); cnt = np.zeros((H, W), np.float32)
    ps = [np.asarray(p, np.float32).reshape(16, 16) for p in patches]
    lo_, hi_ = min(float(p.min()) for p in ps), max(float(p.max()) for p in ps)
    for p, (x, y) in zip(ps, boxes):
        q = (p - lo_) / max(1e-6, hi_ - lo_)
        t = Image.fromarray((q * 255).astype(np.uint8)).resize((252, 252), Image.BICUBIC).crop((14, 14, 238, 238))
        acc[y:y + 224, x:x + 224] += np.asarray(t, np.float32) / 255; cnt[y:y + 224, x:x + 224] += 1
    h = Image.fromarray((acc / np.maximum(cnt, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6))
    h = np.asarray(h, np.float32)[..., None] / 255
    stops = np.array([[0, 13, 8, 40], [.35, 110, 40, 140], [.65, 230, 90, 80], [1, 252, 230, 120]], np.float32)
    col = np.stack([np.interp(h[..., 0], stops[:, 0], stops[:, k]) for k in (1, 2, 3)], -1)
    gray = (a @ np.array([.299, .587, .114], np.float32))[..., None] * .55
    al = .25 + .6 * h
    return Image.fromarray(np.clip(gray * (1 - al) + col * al, 0, 255).astype(np.uint8))

ZONE = {"ai": ("AI일 가능성 높음", "검증 세트에 있던 사람 그림 95%보다 점수가 높아요. AI로 만들었거나 일부를 AI로 고친 그림일 가능성이 커요."),
        "hold": ("판단 보류", "사람 그림과 AI 그림이 함께 몰려 있는 점수대예요. 이 점수만 보고는 어느 쪽인지 말하기 어려워요."),
        "human": ("사람일 가능성 높음", "점수가 기준선 이하예요. 사람이 그렸을 가능성이 커요. 다만 학습 때 보지 못한 생성기(예: NovelAI)로 만든 그림도 여기에 들어오곤 해요.")}
pct = lambda f: f"{f*100:.1f}%"
def metric_cards(rows):
    """지표 카드: 이름 · 큰 값 · 뜻 · 측정 데이터. 화면이 좁으면 한 줄에 하나씩 쌓여서 잘리지 않음"""
    import html as _h
    card = lambda a, b, c, d: (f'<div style="border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px">'
                               f'<div style="font-size:14px;font-weight:700;color:#374151">{_h.escape(a)}</div>'
                               f'<div style="font-size:28px;font-weight:700;color:#111;margin:2px 0 6px">{_h.escape(b)}</div>'
                               f'<div style="font-size:14px;line-height:1.55;color:#374151">{_h.escape(c)}</div>'
                               f'<div style="font-size:12.5px;line-height:1.5;color:#6b7280;margin-top:6px">측정: {_h.escape(d)}</div></div>')
    return ('<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px;font-family:inherit">'
            + "".join(card(*r) for r in rows) + "</div>")
ZC = {"ai": ("#b91c1c", "#fef2f2"), "hold": ("#4b5563", "#f3f4f6"), "human": ("#15803d", "#f0fdf4")}
def verdict_card(zone, title, sentence, metric="", sub=""):
    """판정 카드: 색 띠 + 큰 판정 + 한 문장 + 지표 한 줄. sentence·metric은 <b>만 쓰는 HTML"""
    c, bg = ZC[zone]
    return (f'<div style="border-left:6px solid {c};background:{bg};border-radius:10px;padding:16px 18px;margin:8px 0 6px">'
            + (f'<div style="font-size:13px;font-weight:600;color:#6b7280;margin-bottom:2px">{sub}</div>' if sub else "")
            + f'<div style="font-size:26px;font-weight:800;color:{c};line-height:1.3">{title}</div>'
            f'<div style="font-size:16px;line-height:1.65;color:#1f2937;margin-top:6px">{sentence}</div>'
            + (f'<div style="font-size:13.5px;line-height:1.55;color:#4b5563;margin-top:8px">{metric}</div>' if metric else "") + "</div>")
def model_card(name, what, zone, label, score_line):
    c, bg = ZC[zone]
    return (f'<div style="border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px;height:100%">'
            f'<div style="font-size:15px;font-weight:700;color:#111">{name}</div>'
            f'<div style="font-size:12.5px;color:#6b7280;margin-bottom:8px">{what}</div>'
            f'<span style="display:inline-block;padding:3px 10px;border-radius:999px;background:{bg};color:{c};font-weight:700;font-size:15px">{label}</span>'
            f'<div style="font-size:13px;line-height:1.55;color:#4b5563;margin-top:8px">{score_line}</div></div>')
per100 = lambda f: f"{f*100:.1f}" if f * 100 < 1 else f"{f*100:.0f}"  # 100개 중 몇 개

st.title("AI 판별기")
st.markdown("사람이 만들었는지 AI가 만들었는지 판단해 주는 **참고용** 도구예요.\n"
            "- **그림** 탭: 애니메이션풍 그림\n"
            "- **글** 탭: 한국어 글 (붙여 넣기, 또는 한글·워드·PDF 파일)")
st.caption("누군가의 그림이나 글을 AI라고 단정하는 근거로 쓰지 마세요.")
tab_img, tab_txt = st.tabs(["그림", "글"])

from text_explain import score_bar_html

with tab_img:
    sess, R = load()
    T = TI_IMG
    f = st.file_uploader("그림을 끌어다 놓거나 눌러서 고르세요 (PNG·JPG·WEBP, 최대 15MB). 올리면 바로 판별해요.", type=["png", "jpg", "jpeg", "webp", "bmp", "gif"])
    img = None
    if f is not None:
        raw = f.getvalue()
        if len(raw) > 15 * 1024 * 1024: st.error("15MB가 넘어요. 15MB 이하 파일로 다시 올려 주세요.")
        else:
            try: img, tiles, boxes = preprocess(raw)
            except Exception: st.error("그림 파일이 아니에요. PNG·JPG·WEBP 파일을 올려 주세요.")
    if img is not None:
        t0 = time.time(); scores, patches = [], []
        with st.spinner(f"그림을 조각 {len(tiles)}개로 나눠 하나씩 보는 중이에요 (10초쯤 걸려요)"):
            for t in tiles:
                logit, patch = sess.run(None, {"image": np.asarray(t, np.float32)[None]})
                scores.append(float(np.ravel(logit)[0])); patches.append(patch)
        lg = float(np.mean(scores)); hi, lo = T["hi"], T["lo"]
        z = "ai" if lg > hi else "human" if lg <= lo else "hold"
        H, A = T["test_human"], T["test_ai"]
        pa, ph = A[z], H[z]; post = pa / (pa + ph) if pa + ph > 0 else .5
        if z == "ai":
            st.html(verdict_card(z, ZONE[z][0], f"사람이 그린 그림인데도 이렇게 나오는 경우는 <b>100장 중 {H['ai']*100:.0f}장 정도</b>예요.",
                                 f"오탐률 {pct(H['ai'])} · 시험 세트 사람 그림 {H['n']:,}장 중 {round(H['ai']*H['n']):,}장 (학습·기준선에 안 쓴 그림)"))
        else:
            st.html(verdict_card(z, ZONE[z][0], f"AI 그림인데도 이렇게 나오는 경우는 <b>100장 중 {A['human']*100:.0f}장 정도</b>예요. "
                                 f"다만 배우지 않은 생성기 그림은 훨씬 자주 놓쳐요 (NovelAI {T['novelai']['n']}장 중 {round(T['novelai']['human']*T['novelai']['n'])}장).",
                                 f"미탐률 {pct(A['human'])} · 시험 세트 AI 그림(SD·SDXL·FLUX) {A['n']:,}장 중 {round(A['human']*A['n']):,}장 (학습·기준선에 안 쓴 그림)"))
        st.html(score_bar_html(lg, lo, hi, -5.0, 5.0))
        c1, c2 = st.columns(2)
        c1.image(img, caption="판별기가 본 그림 (전체)", use_container_width=True)
        c2.image(heatmap(img, patches, boxes), caption="밝을수록 AI 쪽으로 본 곳", use_container_width=True)
        st.caption(f"그림을 3×3 조각 {len(tiles)}개로 나눠 점수를 매기고 평균으로 판정해요. 밝은 곳이 꼭 AI 흔적이라는 뜻은 아니에요.")
        with st.expander("숫자 자세히 보기"):
            st.markdown(f"**시험 결과** 판별기가 배울 때 보지 않은 그림으로 시험했을 때, ‘{ZONE[z][0]}’이 나온 비율이에요.\n"
                        + "".join(f"- {name}: {T[k]['n']:,}장 중 {round(T[k][z]*T[k]['n']):,}장 ({pct(T[k][z])})\n"
                                  for k, name in (("test_human", "사람이 그린 그림"), ("test_ai", "AI 그림 (SD·SDXL·FLUX)"), ("novelai", "학습에 없던 생성기 그림 (NovelAI)")) if k in T))
            if pa + ph > 0:
                st.markdown(f"**AI 그림일 확률(사후 확률)** 시험 세트에서 같은 결과를 받은 사람 그림 비율과 AI 그림 비율로 계산했어요. 사람 그림과 AI 그림이 같은 수만큼 들어온다고 치면, 이 결과를 받은 그림 중 AI 그림 비율은 **{round(post*100)}%** 정도예요. 실제로 AI 그림이 더 드물면 이 숫자는 더 낮아져요.")
            st.markdown(f"**점수와 기준선** 조각마다 ‘AI 그림 같은 정도’를 점수로 매기고 평균을 냈어요 (이 그림은 {lg:.2f}점, 조각 점수 {min(scores):.2f}~{max(scores):.2f}점). "
                        f"{hi:.2f}점 초과면 ‘AI일 가능성 높음’, 이하면 ‘사람일 가능성 높음’이에요. "
                        f"이 선은 검증 세트 사람 그림 100장 중 95장이 그 아래에 오도록 그었어요. 검증 세트에서는 AI 그림 95%가 이미 이 선 위에 있어서, 따로 ‘판단 보류’ 구간을 두지 않았어요.")
            st.caption(f"서버에서 {time.time()-t0:.1f}초")
        st.info("이 결과는 참고용이에요. 누군가의 그림을 AI라고 단정하는 근거로 쓰지 마세요.")

    with st.expander("그림 판별기 성능과 설명 (AUC·탐지율·오탐률·미탐률)"):
        TH, TA, TN = T["test_human"], T["test_ai"], T["novelai"]
        tset = f"시험 세트 (학습·기준선에 안 쓴 그림: 사람 {TH['n']:,}장, SD·SDXL·FLUX AI {TA['n']:,}장)"
        st.markdown("**성능 지표** (조각 평균 방식)")
        st.html(metric_cards([
            ("AUC (구별 능력)", f"{T['test_auc']:.3f}", "사람 그림 1장과 AI 그림 1장을 골랐을 때 AI 그림에 더 높은 점수를 줄 확률. 1이 만점, 0.5는 동전 던지기", tset),
            ("탐지율 (재현율)", pct(TA["ai"]), f"AI 그림을 ‘AI일 가능성 높음’으로 찾은 비율 ({TA['n']:,}장 중 {round(TA['ai']*TA['n']):,}장)", "시험 세트 AI 그림"),
            ("오탐률", pct(TH["ai"]), f"사람 그림을 ‘AI일 가능성 높음’으로 잘못 본 비율 ({TH['n']:,}장 중 {round(TH['ai']*TH['n']):,}장)", "시험 세트 사람 그림"),
            ("미탐률", pct(TA["human"]), f"AI 그림을 ‘사람일 가능성 높음’으로 놓친 비율 ({TA['n']:,}장 중 {round(TA['human']*TA['n']):,}장)", "시험 세트 AI 그림"),
            ("NovelAI 탐지율", pct(TN["ai"]), f"학습에 없던 생성기 NovelAI 그림을 AI로 찾은 비율 ({TN['n']:,}장 중 {round(TN['ai']*TN['n']):,}장)", "NovelAI v5 그림"),
        ]))
        C = T["center_same_sample"]
        st.caption(f"예전 방식(그림 가운데만 보기)은 같은 그림으로 쟀을 때 AUC {C['test_auc']:.3f}, 탐지율 {pct(C['tpr'])}, 오탐률 {pct(C['fpr'])}, NovelAI 탐지율 {pct(C['novelai_ai'])}였어요. 시험 그림 수가 사람·AI 각 {TH['n']}장으로 적어서, 오탐률 차이(몇 장)는 우연일 수도 있어요.")
        st.markdown("**어떻게 판단하나요?**\n"
                    "- 사람 그림과 AI 그림 1만여 장으로 둘의 차이를 배웠어요.\n"
                    "- 올린 그림을 가로·세로 3칸씩 9조각으로 나눠 조각마다 ‘AI 그림 같은 정도’를 점수로 매기고, 평균 점수로 결과를 알려 줘요.\n"
                    "- 그림을 보는 눈은 공개 AI 모델 CLIP을 빌려 썼어요.")
        st.markdown("**기준선은 어떻게 정했나요?**\n"
                    "- 사람 그림 100장 중 95장은 ‘AI일 가능성 높음’에 들지 않도록 선을 그었어요.\n"
                    f"- 기준선은 학습에도 시험에도 쓰지 않은 검증 세트(사람 {T['val']['human_n']}장, AI {T['val']['ai_n']}장)로 정했어요.")
        st.markdown("**어떤 AI 그림을 배웠나요?** Stable Diffusion(SD·SDXL)과 FLUX.1로 만든 애니메이션풍 그림이에요. 처음부터 AI로 만든 그림과, 사람 그림 일부만 AI로 고친 그림이 섞여 있어요.")
        st.markdown("**한계**\n"
                    "- 개인 과제로 만든 것이라 데이터가 많지 않고, 틀릴 수 있어요.\n"
                    "- ComfyUI·NovelAI·GPT Image 등 배우지 않은 생성기로 만든 그림은 더 자주 틀려요. NovelAI 그림은 절반 넘게 놓쳐요.")
        st.caption("올린 그림은 저장하지 않고, 판정 후 바로 버려요.")
        st.caption("인공지능 기말 프로젝트 · UI 요소: Lucian UX/UI Prompt (MIT 라이선스)")

    with st.expander("기술 설명 (보고서·개발자용)"):
        st.markdown("**모델** 미리 학습된 CLIP ViT-L/14에서 12·16·20·24번째 층 특징을 꺼내 이어 붙이고, 그 위에 로지스틱 회귀 하나만 학습했어요. CLIP 가중치는 그대로 두었어요. ONNX로 바꾸고 int8로 줄였으며, 숫자와 기준선은 모두 이 int8 모델로 직접 잰 값이에요.")
        st.markdown("**전처리(조각 방식)** 투명한 부분은 흰 배경으로 채우고, 짧은 변이 672보다 크면 672로 줄인 뒤(224보다 작으면 224로 키움) JPEG 품질 90으로 저장해요. 그다음 가로·세로 각각 처음·가운데·끝 위치에서 224×224 조각을 잘라 9개를 만들고, 조각 점수의 평균을 그림 점수로 써요. 모델은 다시 학습하지 않았어요.")
        st.markdown(f"**기준선** 검증 세트 사람 그림의 조각 평균 점수 상위 5% 지점({T['hi']:.3f})이에요. AI 그림 하위 5% 지점이 이보다 높아서 두 선이 하나로 합쳐졌어요.")
        st.markdown("**히트맵** 조각마다 14×14 픽셀 칸 256개의 CLIP 중간 층 특징을 분류기의 ‘AI 방향’으로 투영하고, 9조각을 원래 자리에 붙였어요 (겹치는 곳은 평균).")

# ---------------- 글 탭: 한국어 AI 글 탐지 (KLUE-RoBERTa int8 + 글자 TF-IDF 로지스틱 회귀, 하나라도 AI면 AI) ----------------
TEXT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "text_model")
def text_stamp():
    fs = [os.path.join(TEXT_DIR, f) for f in ("ko_text_detector.joblib", "text_info.json")]
    return tuple((os.path.getmtime(f), os.path.getsize(f)) for f in fs)

@st.cache_resource(show_spinner="글 판별 모델을 불러오는 중이에요")
def load_text(stamp=None):
    # stamp(파일 수정 시각·크기)가 캐시 키라서, 모델 파일이 바뀌면 서버를 재시작하지 않아도 새로 읽음
    import joblib
    d = TEXT_DIR
    return joblib.load(os.path.join(d, "ko_text_detector.joblib")), json.load(open(os.path.join(d, "text_info.json"), encoding="utf-8"))

@st.cache_resource
def get_explainer(stamp=None):
    from text_explain import Explainer
    return Explainer(load_text(stamp)[0])

RB_DIR = os.path.join(TEXT_DIR, "roberta")
def roberta_stamp():
    fs = [os.path.join(RB_DIR, f) for f in ("parts.json", "roberta_info.json")]
    return tuple((os.path.getmtime(f), os.path.getsize(f)) for f in fs)

@st.cache_resource(show_spinner="RoBERTa 글 판별 모델을 불러오는 중이에요 (처음 한 번)")
def load_roberta(stamp=None):
    import sys, tempfile
    if RB_DIR not in sys.path: sys.path.insert(0, RB_DIR)
    from roberta_detector import RobertaDetector
    try: return RobertaDetector(RB_DIR)
    except OSError: return RobertaDetector(RB_DIR, out_dir=tempfile.gettempdir())  # 앱 폴더에 쓸 수 없을 때

TZONE = {"ai": ("AI일 가능성 높음", "검증에 쓴 사람 글 대부분보다 점수가 높아요. AI가 썼거나 AI 글을 고쳐 쓴 글일 가능성이 커요."),
         "hold": ("판단 보류", "사람 글과 AI 글이 함께 몰려 있는 점수대이거나 글이 짧아요. 이 점수만 보고는 어느 쪽인지 말하기 어려워요."),
         "human": ("사람일 가능성 높음", "검증에 쓴 AI 글 95%보다 점수가 낮아요. 사람이 썼을 가능성이 커요. 다만 학습 때 보지 못한 모델이나 장르의 글도 여기에 들어올 수 있어요.")}

with tab_txt:
    TS = text_stamp()
    tm, TI = load_text(TS)
    from text_extract import extract, chunks, body_text
    from text_explain import highlight_html, score_bar_html
    import html
    st.caption("시험하지 않은 글: 블로그·메신저·소설, 학생 실험보고서·과제, AI 초안을 사람이 고친 글. 이런 글의 결과는 특히 참고만 해 주세요.")
    mode = st.radio("넣는 방법", ["붙여 넣기", "파일 올리기 (보고서 등)"], horizontal=True, label_visibility="collapsed")
    txt, fname = "", ""
    if mode == "붙여 넣기":
        txt = st.text_area("판별할 한국어 글을 붙여 넣으세요 (300자 이상 권장)", height=220, max_chars=50000)
    else:
        up = st.file_uploader("한글(HWP·HWPX)·워드(DOCX)·PDF·TXT 파일 (최대 20MB)", type=["hwp", "hwpx", "docx", "pdf", "txt", "md"])
        if up is not None:
            if up.size > 20 * 1024 * 1024: st.error("20MB가 넘어요. 더 작은 파일로 올려 주세요.")
            else:
                try:
                    txt, fname = extract(up.name, up.getvalue()), up.name
                    if not txt.strip(): st.error("파일에서 글자를 찾지 못했어요. 스캔한 그림 PDF라면 글자로 된 파일로 올려 주세요.")
                    else:
                        with st.expander(f"파일에서 꺼낸 글 보기 ({len(txt):,}자)"): st.text(txt[:20000] + ("\n…(이하 생략)" if len(txt) > 20000 else ""))
                except Exception as e:
                    st.error(f"파일을 읽지 못했어요. {e if isinstance(e, ValueError) else '다른 형식(DOCX·PDF·TXT)으로 저장해서 올려 주세요.'}")
    n = len(txt.strip())
    st.caption(f"{n:,}자")
    go = st.button("판별하기", type="primary")
    if go and n == 0: st.error("글을 먼저 넣어 주세요.")
    if go and n > 0:
        t0 = time.time(); hi, lo = TI["hi"], TI["lo"]
        zone = lambda v: "ai" if v > hi else "human" if v <= lo else "hold"
        EX = get_explainer(TS)
        # 긴 문서는 표지·목차·참고문헌·URL 같은 비본문 줄을 빼고 봄
        body, dropped = body_text(txt) if n > 1200 else (txt, 0)
        if len(body) < TI["min_chars_reliable"]: body, dropped = txt, 0
        sc = float(tm.decision_function([body])[0])  # 문서 전체를 한 번에 넣은 점수
        short = n < TI["min_chars_reliable"]
        parts = chunks(body) if len(body) > 1200 else []
        ps = tm.decision_function(parts) if parts else []
        zs = [zone(v) if len(c) >= TI["min_chars_reliable"] else "hold" for v, c in zip(ps, parts)]
        DOC_HI, DOC_LO = TI.get("doc_hi", 3.0), TI.get("doc_lo", 2.0); zw = None
        nai = zs.count("ai")
        mixed = False
        if not parts:
            main = sc; z = "hold" if short else zone(sc)
        else:
            # 모델은 300~1,000자 글로 배웠으니 부분 점수의 가운데 값을 주로 보고, 문서 전체 점수와 AI 부분 수를 함께 봄
            # 긴 글 전체 점수는 길이가 길수록 사람 글도 높게 나와서, 조각용 기준선 대신 따로 정한 기준(사람 ≤ +2.0, AI ≥ +3.0)을 씀
            # (사람 글을 이어 붙인 1만·2만5천 자 문서 최대 +1.86, AI 문서 최소 +3.63 — 글 모델 검증 결과). 주 판정은 부분별 결과
            main = float(np.median(ps)); zm = zone(main); many = nai >= max(2, 0.2 * len(parts))
            zw = "ai" if sc >= DOC_HI else "human" if sc <= DOC_LO else "hold"
            if zw != "human" and (zm == "ai" or (zw == "ai" and nai >= max(3, 0.5 * len(parts)))): z = "ai"
            elif zm == "human" and not many and zw != "ai": z = "human"
            else: z = "hold"; mixed = many or zw == "ai"
        E, P, A = TI["zones_human_essay"], TI["zones_human_paper"], TI["zones_ai"]
        Rp = TI.get("zones_human_report")
        HG = [("학생 에세이", E), ("논문 본문", P)] + ([("보고서·보도자료·칼럼", Rp)] if Rp else []) \
             + ([("수치가 많은 논문", TI["zones_human_numeric"])] if "zones_human_numeric" in TI else []) \
             + ([("머신러닝 논문", TI["zones_human_ml"])] if "zones_human_ml" in TI else [])
        HN = sum(g["n"] for _, g in HG)  # 시험한 사람 글 수
        hum = lambda k: sum(g[k] * g["n"] for _, g in HG) / sum(g["n"] for _, g in HG)  # 사람 글 전체 비율
        rate = lambda v: "1편 미만" if v < 0.005 else f"{v*100:.0f}편 정도"
        # RoBERTa: 1,200자 이하는 한 번에, 더 길면 800자 부분마다 채점하고 평균을 문서 점수로 씀 (기준선 ±3)
        with st.spinner("RoBERTa 모델로 읽는 중이에요"):
            RD = load_roberta(roberta_stamp()); RI = RD.info
            rr = RD.score_document(body, chunks)
        zr = "hold" if short else rr["doc_zone"]; rsc = rr["doc_score"]
        zt = z  # TF-IDF 판정 (위 규칙 그대로)
        # 최종 판정: 둘 중 하나라도 AI면 AI, 둘 다 사람이면 사람, 나머지는 판단 보류
        zc = "hold" if short else "ai" if "ai" in (zt, zr) else "human" if zt == zr == "human" else "hold"
        CE = RI["combined_either_ai"]
        CG = [(nm, CE[k]) for nm, k in (("학생 에세이", "zones_human_essay"), ("논문 본문", "zones_human_paper"), ("보고서·보도자료·칼럼", "zones_human_report"),
                                        ("수치가 많은 논문", "zones_human_numeric"), ("머신러닝 논문", "zones_human_ml")) if k in CE]
        CN = sum(g["n"] for _, g in CG); chum = lambda k: sum(g[k] * g["n"] for _, g in CG) / CN; CA = CE["zones_ai"]
        title = "AI로 보이는 부분이 섞여 있음" if (zc == "hold" and mixed) else TZONE[zc][0]
        sub = "최종 판정 (두 모델 중 하나라도 AI면 AI)" if not short else "최종 판정"
        if short:
            st.html(verdict_card("hold", title, f"글이 {n:,}자로 너무 짧아요. {TI['min_chars_reliable']}자 이상 넣어 주세요.", "300자보다 짧은 글은 단서가 적어서 점수와 상관없이 ‘판단 보류’로 보여 줘요.", sub))
        elif zc == "ai":
            who = "두 모델 모두" if zt == zr == "ai" else ("RoBERTa 모델이" if zr == "ai" else "글자 조각 모델이")
            worst = max(CG, key=lambda x: x[1]["ai"])
            st.html(verdict_card("ai", title, f"{who} AI 쪽으로 봤어요. 사람이 쓴 글인데도 이렇게 나오는 경우는 <b>100편 중 {rate(chum('ai'))}</b>예요"
                                 + (f" (가장 잘 틀리는 {worst[0]}은 100편 중 {rate(worst[1]['ai'])})." if worst[1]["ai"] > 2 * chum("ai") else "."),
                                 f"오탐률(두 모델 합친 규칙) {chum('ai')*100:.1f}% · 사람 글 {CN:,}편 중 {round(chum('ai')*CN):,}편 · 5겹 교차검증", sub))
        elif zc == "human":
            st.html(verdict_card("human", title, f"두 모델 모두 사람 쪽으로 봤어요. AI 글인데도 이렇게 나오는 경우는 <b>100편 중 {rate(CA['human'])}</b>예요. 배우지 않은 장르나 사람이 고친 AI 글은 더 자주 놓쳐요.",
                                 f"미탐률(두 모델 합친 규칙) {CA['human']*100:.1f}% · AI 글 {CA['n']:,}편 중 {round(CA['human']*CA['n']):,}편 · 5겹 교차검증", sub))
        elif mixed:
            st.html(verdict_card("hold", title, f"글자 조각 모델에서 {len(parts)}부분 중 <b>{nai}부분</b>이 AI 쪽이에요. 일부를 AI로 썼거나 옮겨 왔을 수 있어요.", "", sub))
        else:
            st.html(verdict_card("hold", title, "두 모델의 결과가 엇갈리거나 중간 점수라서, 어느 쪽인지 말하기 어려워요.", "", sub))
        rparts = len(rr["parts"]) if len(body) > 1200 else 0
        rz = rr["zones"]
        cnt3 = lambda zz: f"<br>부분별 🔴 {zz.count('ai')} · ⚪ {zz.count('hold')} · 🟢 {zz.count('human')}"
        m1, m2 = st.columns(2)
        m1.html(model_card("RoBERTa 모델", "문맥을 읽는 신경망", zr, TZONE[zr][0],
                           f"점수 <b>{rsc:+.2f}</b>{' (부분 평균)' if rparts else ''} · 기준 {RI['hi']:+.0f} 초과면 AI, {RI['lo']:+.0f} 이하면 사람" + (cnt3(rz) if rparts else "")))
        zt_lab = "AI 부분 섞임" if (zt == "hold" and mixed) else TZONE[zt][0]
        m2.html(model_card("글자 조각(TF-IDF) 모델", "2~4글자 조각이 나오는 빈도", zt, zt_lab,
                           f"점수 <b>{main:+.2f}</b>{' (부분 가운데 값)' if parts else ''} · 기준 {hi:.2f} 초과면 AI, {lo:.2f} 이하면 사람" + (cnt3(zs) if parts else "")))
        st.caption("두 모델은 틀리는 글이 서로 달라서 함께 봐요. 점수 크기는 확신도가 아니에요.")
        if rparts:
            with st.expander(f"RoBERTa 부분별 점수 ({rparts}부분, 약 800자씩)"):
                mk = {"ai": "🔴", "hold": "⚪", "human": "🟢"}
                st.markdown("".join(f"- {mk[zz]} {i}부분 · {v:+.2f}점 · {len(c):,}자\n" for i, (c, v, zz) in enumerate(zip(rr["parts"], rr["scores"], rz), 1)))
        st.markdown("#### 근거 보기 (글자 조각 모델)")
        st.html(score_bar_html(main, lo, hi))
        if parts: st.caption("검은 막대는 부분별 점수의 가운데 값이에요.")
        if parts:
            st.markdown(f"**문서 전체를 한 번에 본 결과** {TZONE[zw][0]} · **부분별** 🔴 {nai} · ⚪ {zs.count('hold')} · 🟢 {zs.count('human')}")
            st.caption(f"문서 전체 점수 {sc:.2f}점. 긴 글은 사람이 써도 점수가 높게 나오는 편이라, 전체 점수는 따로 정한 기준(+{DOC_LO:.1f}점 이하 사람 쪽, +{DOC_HI:.1f}점 이상 AI 쪽)으로 봐요. 2천~2만5천 자 시험 문서에서 사람 문서는 모두 +2.0점 이하였어요. 2천 자보다 짧은 문서는 부분이 두세 개뿐이라 부분별 결과를 위주로 봐 주세요.")
            if dropped: st.caption(f"표지(과목·학번 칸), 목차, 소제목, 참고문헌, URL처럼 글쓴이의 문장이 아닌 줄 {dropped}개는 빼고 판별했어요.")
        with st.expander("숫자 자세히 보기"):
            st.markdown(f"**시험 결과** 판별기가 배울 때 보지 않은 글로 시험했을 때, ‘{TZONE[z][0]}’이 나온 비율이에요.\n"
                        + "".join(f"- 사람이 쓴 {nm}: {g['n']:,}편 중 {round(g[z]*g['n']):,}편 ({g[z]*100:.1f}%)\n" for nm, g in HG)
                        + f"- AI가 쓴 글: {A['n']:,}편 중 {round(A[z]*A['n']):,}편 ({A[z]*100:.1f}%)")
            st.markdown(f"**점수와 기준선** 글을 2~4글자 조각으로 나눠, 조각마다 ‘AI 글에 더 자주 나왔는지(+), 사람 글에 더 자주 나왔는지(−)’를 더한 값이 점수예요 "
                        f"({'부분별 점수의 가운데 값' if parts else '이 글'}: {main:.2f}점). "
                        f"{lo:.2f}점 이하는 ‘사람일 가능성 높음’, {hi:.2f}점 초과는 ‘AI일 가능성 높음’, 그 사이는 ‘판단 보류’예요. "
                        f"이 두 선은 AI 글 100편 중 95편이 {lo:.2f}점 위에, 사람 글(에세이·논문·보고서 각각) 100편 중 95편 이상이 {hi:.2f}점 아래에 오도록 그었어요. 기준선은 5겹 교차검증에서 학습에 쓰지 않은 겹의 점수로 정했어요.")
        # 3) 근거: 어떤 표현이 점수를 밀었나
        st.markdown("**어떤 표현이 점수를 움직였나요?**")
        target = parts[int(np.argsort(ps)[len(ps)//2])] if parts else txt
        r = EX.explain(target)
        if parts: st.caption("긴 글이라 점수가 중앙값인 부분을 예로 보여 줘요. 다른 부분은 아래 ‘부분별 결과’에서 열어 볼 수 있어요.")
        c1, c2 = st.columns(2)
        chip = lambda g, col: f'<span style="display:inline-block;margin:2px 4px 2px 0;padding:2px 8px;border-radius:12px;background:{col};font-size:14px">{html.escape(g)}</span>'
        c1.markdown("🔴 **AI 쪽으로 민 표현**")
        c1.html("".join(chip(g, "#fee2e2") for g, _ in r["ai"]) or "없음")
        c2.markdown("🟢 **사람 쪽으로 민 표현**")
        c2.html("".join(chip(g, "#dcfce7") for g, _ in r["human"]) or "없음")
        st.caption("학습한 글에서 AI 글에 더 자주 나온 글자 조각이 빨강, 사람 글에 더 자주 나온 조각이 초록이에요. 이 표현 자체가 ‘AI 말투’라는 뜻이 아니라, 많이 쓰이면 점수가 그쪽으로 움직였다는 뜻이에요.")
        with st.expander("글에 색으로 표시해 보기", expanded=False):
            st.html(highlight_html(target, r["words"]))
            st.caption("빨간 단어는 점수를 AI 쪽으로, 초록 단어는 사람 쪽으로 민 단어예요. 진할수록 많이 밀었어요. 단어에 마우스를 올리면 그 단어가 더한 점수가 보여요.")
        # 4) 긴 글: 부분별 결과
        if parts:
            cnt = {k: zs.count(k) for k in ("ai", "hold", "human")}
            st.markdown(f"**부분별 결과** 글을 약 800자씩 {len(parts)}부분으로 나눠 따로 판별했어요. "
                        f"🔴 AI일 가능성 높음 {cnt['ai']}부분 · ⚪ 판단 보류 {cnt['hold']}부분 · 🟢 사람일 가능성 높음 {cnt['human']}부분")
            st.caption("모델은 300자에서 1,000자 정도의 글로 배워서, 긴 글은 나눠서 보는 편이 정확해요. "
                       "사람이 쓴 글도 부분마다 100개 중 1개 미만에서 5개 정도는 🔴가 나올 수 있어서(장르별 오탐률, 교차검증 기준), 부분이 많으면 한두 곳쯤은 우연히 걸릴 수 있어요.")
            mark = {"ai": "🔴", "hold": "⚪", "human": "🟢"}
            for i, (c, v, zz) in enumerate(zip(parts, ps, zs), 1):
                with st.expander(f"{mark[zz]} {i}부분 · {TZONE[zz][0]} · {len(c):,}자"):
                    st.html(highlight_html(c, EX.explain(c)["words"]))
        st.info("이 결과는 참고용이에요. 누군가의 글을 AI라고 단정하는 근거로 쓰지 마세요.")
    with st.expander("글 판별기 성능과 설명 (AUC·탐지율·오탐률·미탐률)"):
        HG2 = [("학생 에세이", "zones_human_essay"), ("논문 본문", "zones_human_paper"), ("보고서·보도자료·칼럼", "zones_human_report"),
               ("수치가 많은 논문", "zones_human_numeric"), ("머신러닝 논문", "zones_human_ml")]
        ZA = TI["zones_ai"]
        cv = "5겹 교차검증 (주제별 다섯 묶음 중 학습에 안 쓴 묶음, 300자 이상)"
        rows = [("AUC (구별 능력)", f"{TI['cv_auc']:.3f}", "사람 글 1편과 AI 글 1편을 골랐을 때 AI 글에 더 높은 점수를 줄 확률. 1이 만점, 0.5는 동전 던지기", cv),
                ("탐지율 (재현율)", f"{ZA['ai']*100:.1f}%", f"AI 글을 ‘AI일 가능성 높음’으로 찾은 비율 ({ZA['n']:,}편 중 {round(ZA['ai']*ZA['n']):,}편)", "AI 글 (KatFish·Claude·GPT·Gemini)")]
        rows += [(f"오탐률 · {nm}", f"{TI[k]['ai']*100:.1f}%", f"사람이 쓴 글({nm})을 ‘AI일 가능성 높음’으로 잘못 본 비율 ({TI[k]['n']:,}편 중 {round(TI[k]['ai']*TI[k]['n']):,}편)", "AI Hub 사람 글") for nm, k in HG2 if k in TI]
        rows += [("미탐률", f"{ZA['human']*100:.1f}%", f"AI 글을 ‘사람일 가능성 높음’으로 놓친 비율 ({ZA['n']:,}편 중 {round(ZA['human']*ZA['n']):,}편)", "AI 글")]
        RI0 = json.load(open(os.path.join(RB_DIR, "roberta_info.json"), encoding="utf-8")); CE0 = RI0["combined_either_ai"]
        cvr = f"5겹 교차검증 (주제·원문 문서 단위 묶음, 학습에 안 쓴 겹의 글 {RI0['cv']['n']:,}편)"
        st.markdown("**최종 판정 규칙** 두 모델 중 하나라도 ‘AI일 가능성 높음’이면 AI, 둘 다 ‘사람일 가능성 높음’이면 사람, 나머지는 판단 보류예요.")
        rows_c = [("탐지율 (두 모델 합친 규칙)", f"{CE0['zones_ai']['ai']*100:.1f}%", f"AI 글을 ‘AI일 가능성 높음’으로 찾은 비율 ({CE0['zones_ai']['n']:,}편 중 {round(CE0['zones_ai']['ai']*CE0['zones_ai']['n']):,}편)", cvr)]
        rows_c += [(f"오탐률 · {nm} (합친 규칙)", f"{CE0[k]['ai']*100:.1f}%", f"사람이 쓴 글({nm})을 AI로 잘못 본 비율 ({CE0[k]['n']:,}편 중 {round(CE0[k]['ai']*CE0[k]['n']):,}편)", "AI Hub 사람 글, " + cvr) for nm, k in HG2 if k in CE0]
        rows_c += [("미탐률 (합친 규칙)", f"{CE0['zones_ai']['human']*100:.1f}%", f"AI 글을 ‘사람일 가능성 높음’으로 놓친 비율 ({CE0['zones_ai']['n']:,}편 중 {round(CE0['zones_ai']['human']*CE0['zones_ai']['n']):,}편)", cvr)]
        st.html(metric_cards(rows_c))
        st.caption("하나라도 AI면 AI로 보는 규칙이라, 한 모델만 쓸 때보다 AI 글을 더 많이 잡는 대신 사람 글을 AI로 잘못 보는 비율도 조금 높아요.")
        RZ = RI0["zones_ai"]
        rows_r = [("AUC (구별 능력)", f"{RI0['cv']['auc']:.4f}", "사람 글 1편과 AI 글 1편을 골랐을 때 AI 글에 더 높은 점수를 줄 확률. 1이 만점", cvr),
                  ("탐지율", f"{RZ['ai']*100:.1f}%", f"AI 글을 ‘AI일 가능성 높음’으로 찾은 비율 ({RZ['n']:,}편 중 {round(RZ['ai']*RZ['n']):,}편)", cvr)]
        rows_r += [(f"오탐률 · {nm}", f"{RI0[k]['ai']*100:.1f}%", f"사람이 쓴 글({nm})을 AI로 잘못 본 비율 ({RI0[k]['n']:,}편 중 {round(RI0[k]['ai']*RI0[k]['n']):,}편)", "AI Hub 사람 글") for nm, k in HG2 if k in RI0]
        rows_r += [("미탐률", f"{RZ['human']*100:.1f}%", f"AI 글을 ‘사람일 가능성 높음’으로 놓친 비율 ({RZ['n']:,}편 중 {round(RZ['human']*RZ['n']):,}편)", cvr)]
        st.markdown("**RoBERTa 모델 성능** (KLUE-RoBERTa 미세조정, int8 ONNX)")
        st.html(metric_cards(rows_r))
        st.caption(f"기준선: {RI0['lo']:+.0f}점 이하 사람 쪽, {RI0['hi']:+.0f}점 초과 AI 쪽. 1,200자보다 긴 글은 약 800자씩 나눠 채점하고 평균을 문서 점수로 써요. 점수가 ±9 근처로 몰리는 편이라 점수 크기를 확신도로 읽으면 안 돼요. "
                   "같은 겹 밖 점수로 기준선을 정하고 쟀기 때문에 수치가 약간 좋게 나왔을 수 있어요. 사용자가 직접 넣은 실제 문서에서는 GPT로 쓴 보고서를 사람 쪽으로 본 경우가 있었어요.")
        st.markdown("**글자 조각(TF-IDF) 모델 성능**")
        st.html(metric_cards(rows))
        st.markdown("**어떻게 판단하나요?** 두 모델로 따로 판별해요. RoBERTa는 한국어로 미리 학습된 신경망(KLUE-RoBERTa)을 사람 글·AI 글로 추가 학습한 모델이라 문맥을 읽어요. 글자 조각 모델은 글을 1글자에서 4글자짜리 조각으로 나눠 어떤 조각이 얼마나 자주 나오는지 세고, 사람 글과 AI 글의 차이를 배운 분류기(로지스틱 회귀)로 점수를 매겨요.")
        st.markdown("**무엇을 배웠나요?** 사람 글은 AI Hub 학생 에세이, 논문 본문(수치가 많은 공학·자연과학 구간, 머신러닝 논문 포함), 보도자료·간행물·칼럼·기사·연설문이에요. AI 글은 GPT-4o·Qwen2-72B·Solar-mini·Llama 3.1-70B(KatFish 데이터), Claude가 여러 말투와 장르(에세이·논문 초록·보도자료·기사·보고서·수치가 많은 실험 결과)로 쓴 글, GPT·Gemini 최신 모델이 쓴 보고서 각 20편이에요.")
        st.markdown("**한계**\n" + "".join(f"- {c}\n" for c in TI["caveats"]) + "- 개인 과제로 만든 것이라 틀릴 수 있어요.")
        st.caption("넣은 글과 파일은 저장하지 않고, 판정 후 바로 버려요.")

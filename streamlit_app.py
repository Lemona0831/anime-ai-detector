# 애니 그림 AI 판별기 (서버판, Streamlit Community Cloud)
# 브라우저판과 같은 int8 ONNX 모델·같은 전처리·같은 기준점을 써서, 사이트의 오판 비율이 그대로 맞음
import io, json, os, time
import numpy as np, streamlit as st, onnxruntime as ort
from PIL import Image, ImageFilter
from huggingface_hub import hf_hub_download

REPO = os.environ.get("MODEL_REPO", "lemona05/anime-ai-detector")
st.set_page_config(page_title="AI 그림 판별기", page_icon="🔎", layout="centered")

@st.cache_resource(show_spinner="모델을 불러오는 중이에요 (처음 한 번, 약 1분)")
def load():
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    sess = ort.InferenceSession(hf_hub_download(REPO, "model_int8.onnx"), so, providers=["CPUExecutionProvider"])
    return sess, json.load(open(hf_hub_download(REPO, "web_info.json")))

def preprocess(raw):
    """학습 데이터와 같은 전처리: 투명 → 흰 배경, 짧은 변 256 BICUBIC, 가운데 224, JPEG 90"""
    im = Image.open(io.BytesIO(raw))
    if im.width * im.height > 60e6: raise ValueError("그림이 너무 커요")
    im = im.convert("RGBA")
    bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[3]); im = bg
    s = 256 / min(im.size); W, H = max(224, round(im.width * s)), max(224, round(im.height * s))
    im = im.resize((W, H), Image.BICUBIC)
    l, t = (W - 224) // 2, (H - 224) // 2
    im = im.crop((l, t, l + 224, t + 224))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=90); buf.seek(0)
    return Image.open(buf).convert("RGB")

def heatmap(img, patch):
    p = np.asarray(patch, np.float32).reshape(16, 16); p = (p - p.min()) / max(1e-6, float(p.max() - p.min()))
    h = Image.fromarray((p * 255).astype(np.uint8)).resize((252, 252), Image.BICUBIC).crop((14, 14, 238, 238)).filter(ImageFilter.GaussianBlur(6))
    h = np.asarray(h, np.float32)[..., None] / 255
    stops = np.array([[0, 13, 8, 40], [.35, 110, 40, 140], [.65, 230, 90, 80], [1, 252, 230, 120]], np.float32)
    col = np.stack([np.interp(h[..., 0], stops[:, 0], stops[:, k]) for k in (1, 2, 3)], -1)
    gray = (np.asarray(img, np.float32) @ np.array([.299, .587, .114], np.float32))[..., None] * .55
    a = .25 + .6 * h
    return Image.fromarray(np.clip(gray * (1 - a) + col * a, 0, 255).astype(np.uint8))

ZONE = {"ai": ("AI 가능성 높음", "검증 세트 사람 그림의 95%보다 높은 점수예요."),
        "hold": ("판단 보류", "사람 그림과 AI 그림이 섞여 있는 점수대예요. 이 점수만으로는 어느 쪽이라고 말하기 어려워요."),
        "human": ("사람 가능성 높음", "검증 세트 AI 그림의 95%보다 낮은 점수예요. 다만 처음 보는 생성기의 그림은 여기로 빠지기도 해요.")}
pct = lambda f: f"{f*100:.1f}%"

st.title("AI 그림 판별기")
st.caption("애니메이션풍 그림을 사람이 직접 그렸는가, AI로 만들어진 생성 이미지인지를 판단해요. 참고용 보조 도구예요. 누군가의 그림을 AI라고 단정하는 근거로 쓰지 마세요.")
sess, R = load()
st.markdown("**a. 그림 업로드**")
f = st.file_uploader("이 구역에 이미지를 끌어다 놓으세요. 즉시 분석을 시작합니다. 찾아보기(PNG·JPG·WEBP / 최대 15MB)", type=["png", "jpg", "jpeg", "webp", "bmp", "gif"])
if f is not None:
    raw = f.getvalue()
    if len(raw) > 15 * 1024 * 1024: st.error("15MB보다 작은 그림을 올려 주세요."); st.stop()
    try: img = preprocess(raw)
    except Exception as e: st.error(f"그림을 열 수 없어요: {e}"); st.stop()
    t0 = time.time()
    logit, patch = sess.run(None, {"image": np.asarray(img, np.float32)[None]})
    lg = float(np.ravel(logit)[0]); hi, lo = R["hi"], R["lo"]
    z = "ai" if lg > hi else "human" if lg <= lo else "hold"
    pa, ph = R["test_ai"][z], R["test_human"][z]; post = pa / (pa + ph) if pa + ph > 0 else .5
    st.subheader(ZONE[z][0]); st.write(ZONE[z][1])
    st.metric("AI 그림일 확률 (AI·사람 반반일 때, 시험 세트 기준)", f"{round(post*100)}%")
    st.markdown("**같은 구간에 들어온 시험 세트 그림**")
    for k, name in (("test_human", "사람 그림"), ("test_ai", "AI 그림"), ("novelai", "처음 보는 생성기")):
        if k in R:
            s = R[k]; st.write(f"{name}: {pct(s[z])} ({s['n']:,}장 중 {round(s[z]*s['n']):,}장)"); st.progress(min(1.0, s[z]))
    st.caption(f"모델 점수(로짓) {lg:.2f} (기준 {lo:.2f} / {hi:.2f}) · 서버에서 {time.time()-t0:.1f}초. AI·사람 비율이 실제로 다르면 확률도 달라져요.")
    c1, c2 = st.columns(2)
    c1.image(img, caption="모델이 본 그림 (가운데 224×224)", use_container_width=True)
    c2.image(heatmap(img, patch), caption="밝을수록 AI 쪽으로 기운 부분", use_container_width=True)
    st.caption("히트맵은 그림의 각 부분(14×14 픽셀 조각 256개)의 특징을 분류기의 ‘AI 방향’으로 투영한 값이에요. 밝다고 그곳이 꼭 AI 흔적이라는 뜻은 아니에요.")

with st.expander("이 판별기에 대해"):
    a, b, c, d = st.columns(4)
    a.metric("시험 세트 AUC", f"{R['test_auc_int8']:.3f}")
    b.metric("사람→AI 오판", pct(R["test_human"]["ai"]))
    c.metric("AI→사람 오판", pct(R["test_ai"]["human"]))
    d.metric("AI 맞힘", pct(R["test_ai"]["ai"]))
    st.write("미리 학습된 CLIP ViT-L/14(가중치 고정)의 12·16·20·24번째 층 특징 위에 로지스틱 회귀 하나를 학습했어요. "
             "학습 데이터는 사람 그림과 SD·SDXL·FLUX.1로 만든 그림(전체 생성·부분 수정)이에요. "
             "검증 세트에서 사람 그림의 5%만 넘는 점수를 ‘AI 가능성 높음’ 기준으로, AI 그림의 5%만 밑도는 점수를 ‘사람 가능성 높음’ 기준으로 정했어요.")
    st.write("그림은 사이트에서 저장하지 않습니다. 판정만 하고 즉시 폐기하도록 설계되었습니다.")

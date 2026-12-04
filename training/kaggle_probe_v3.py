# v3: 디코더 차이(TF vs PIL·브라우저)에 강하게 + 실제 배포 경로(int8, PIL 디코드)로 기준점과 오판 비율을 다시 잼
# (v2 결과: 같은 JPEG를 TF와 PIL로 디코드만 달리해도 로짓 중앙값 0.78 차이, fp16 차이는 0.01로 작음)
# v2: 서비스용 분류기를 float32 특징으로 다시 학습(1차는 float16 특징이라 앱의 float32와 점수가 크게 어긋남: 중앙값 0.78, 최대 5.3)
# + 규제 범위 넓힘(1차는 l2=0.1이 범위 끝에서 골라짐) + 원인 분리(디코더 차이 vs 정밀도 차이) + 브라우저용 ONNX(int8) 내보내기와 점검
import os, glob, pathlib, subprocess, json, time, base64
subprocess.run("pip install -q onnx onnxruntime==1.20.1", shell=True)
import numpy as np, pandas as pd
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import CLIPVisionModel
DEV = "cuda"
OUT = "/kaggle/working"
os.makedirs("/kaggle/tmp", exist_ok=True)
metas = glob.glob("/kaggle/input/**/AniPrO_224/meta.csv", recursive=True)
if metas:
    DST = pathlib.Path(metas[0]).parent
else:
    z = glob.glob("/kaggle/input/**/AniPrO_224.zip", recursive=True)[0]
    if not os.path.exists("/kaggle/tmp/AniPrO_224"):
        subprocess.run(["unzip", "-q", z, "-d", "/kaggle/tmp"], check=True)
    DST = pathlib.Path("/kaggle/tmp/AniPrO_224")
m = pd.read_csv(DST / "meta.csv")
TR = m[m.split == "train"].reset_index(drop=True); VA = m[m.split == "val"].reset_index(drop=True); TE = m[m.split == "test"].reset_index(drop=True)
IMG = 224
def read(p): return tf.io.decode_jpeg(tf.io.read_file(p), channels=3)
def degrade(img, cond):
    return tf.io.decode_jpeg(tf.io.encode_jpeg(img, quality=int(cond[4:])), channels=3) if cond.startswith("jpeg") else img
def augment_u8(img):
    x = tf.cast(img, tf.float32) / 255.0
    x = tf.cond(tf.random.uniform(()) < 0.5, lambda: tf.image.random_jpeg_quality(x, 50, 95), lambda: x)
    def shrink(z):
        s = tf.random.uniform((), 112, 201, dtype=tf.int32)
        z = tf.image.resize(z, tf.stack([s, s]), method="area")
        return tf.image.resize(z, (IMG, IMG), method="bilinear")
    x = tf.cond(tf.random.uniform(()) < 0.3, lambda: shrink(x), lambda: x)
    return tf.cast(tf.round(tf.reshape(tf.clip_by_value(x, 0.0, 1.0), (IMG, IMG, 3)) * 255.0), tf.uint8)
def pil_read(p): return tf.numpy_function(lambda s: np.asarray(Image.open(s.decode()).convert("RGB")), [p], tf.uint8)
def batches(paths, cond="clean", bs=64):
    tf.random.set_seed(42)
    rd = (lambda p: tf.reshape(pil_read(p), (IMG, IMG, 3))) if cond in ("pil", "aug") else read
    ds = tf.data.Dataset.from_tensor_slices(paths).map(rd, num_parallel_calls=tf.data.AUTOTUNE)
    if cond == "aug": ds = ds.map(augment_u8, num_parallel_calls=tf.data.AUTOTUNE)
    elif cond.startswith("jpeg"): ds = ds.map(lambda x: degrade(x, cond), num_parallel_calls=tf.data.AUTOTUNE)
    for b in ds.batch(bs).prefetch(4): yield b.numpy()
MEAN = torch.tensor([0.4815, 0.4578, 0.4082]).view(1, 3, 1, 1); STD = torch.tensor([0.2686, 0.2613, 0.2758]).view(1, 3, 1, 1)
LAYERS = [12, 16, 20, 24]
def to_x(u8, dt): return ((torch.from_numpy(u8).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD).to(DEV, dt)
@torch.no_grad()
def feats(model, u8, dt):
    hs = model(pixel_values=to_x(u8, dt), output_hidden_states=True).hidden_states
    return torch.cat([hs[l][:, 0] for l in LAYERS], 1).float().cpu().numpy()
clip = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float32).to(DEV).eval()
P = lambda D: [str(DST / p) for p in D.path]
F = {}
# 학습: TF 디코드 + PIL 디코드 + PIL 디코드에 증강(JPEG 재압축·축소) → 디코더가 달라도 점수가 덜 흔들리게
for name, (paths, cond) in {"tr_tf": (P(TR), "clean"), "tr_pil": (P(TR), "pil"), "tr_aug": (P(TR), "aug"),
                            "va_pil": (P(VA), "pil"), "va_tf": (P(VA), "clean"), "te_pil": (P(TE), "pil")}.items():
    t0 = time.time()
    F[name] = np.concatenate([feats(clip, u8, torch.float32) for u8 in batches(paths, cond, 32)])
    print(name, F[name].shape, f"{time.time()-t0:.0f}s", flush=True)

def fit_lr(X, y, l2):
    Xt = torch.tensor(X, device=DEV); mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    Z = (Xt - mu) / sd; yt = torch.tensor(y, device=DEV, dtype=torch.float32)
    wt = torch.where(yt == 1, 0.5 / yt.mean(), 0.5 / (1 - yt.mean()))
    w = torch.zeros(Z.shape[1], device=DEV, requires_grad=True); b = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=500, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = (wt * torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yt)).mean() + l2 * (w * w).sum() / 2
        loss.backward(); return loss
    opt.step(closure)
    return (w / sd).detach().cpu().numpy().astype(np.float64), float((b - (mu * w / sd).sum()).detach().cpu())
Xtr = np.concatenate([F["tr_tf"], F["tr_pil"], F["tr_aug"]]); ytr = np.concatenate([TR.label.values] * 3)
yv, yt = VA.label.values, TE.label.values
rows = []
for l2 in [0.03, 0.1, 0.3, 1.0, 3.0]:
    w, b = fit_lr(Xtr, ytr, l2)
    sv = F["va_pil"] @ w + b
    rows.append(dict(l2=l2, val_auc=roc_auc_score(yv, sv), sens_tf=float(np.median(np.abs(F["va_tf"] @ w + b - sv))), w=w, b=b))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k not in ("w", "b")}, flush=True)
best = max(rows, key=lambda r: r["val_auc"])
w, b, l2 = best["w"], best["b"], best["l2"]
s_va = F["va_pil"] @ w + b; s_tf = F["va_tf"] @ w + b; s_te = F["te_pil"] @ w + b
hi32 = float(np.quantile(s_va[yv == 0], 0.95, method="higher")); lo32 = min(float(np.quantile(s_va[yv == 1], 0.05, method="lower")), hi32)
z32 = lambda s: np.digitize(s, [lo32, hi32], right=True)
R = dict(l2=l2, val_auc=best["val_auc"], te_auc_fp32=float(roc_auc_score(yt, s_te)), hi_fp32=hi32, lo_fp32=lo32,
         tf_meddiff=float(np.median(np.abs(s_tf - s_va))), tf_zone_agree=float((z32(s_tf) == z32(s_va)).mean()))
print(json.dumps(R, indent=1), flush=True)
np.savez(f"{OUT}/clip_probe.npz", w=w.astype(np.float32), b=np.float32(b), hi=hi32, lo=lo32, layers=np.array(LAYERS))
blob = base64.b64encode(np.concatenate([w.astype(np.float32), np.float32([b, hi32, lo32])]).tobytes()).decode()
open(f"{OUT}/probe_b64.txt", "w").write(blob)

# 브라우저용 ONNX: 입력 (1,224,224,3) 0~255, 출력 로짓 + 패치 점수(256)
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
class Net(torch.nn.Module):
    def __init__(self, clip):
        super().__init__(); self.clip = clip
        self.register_buffer("w", torch.tensor(w, dtype=torch.float32)); self.register_buffer("b", torch.tensor(float(b)))
        self.register_buffer("mean", MEAN.clone()); self.register_buffer("std", STD.clone())
    def forward(self, x):
        x = (x.permute(0, 3, 1, 2) / 255.0 - self.mean) / self.std
        hs = self.clip(pixel_values=x, output_hidden_states=True).hidden_states
        logit = torch.cat([hs[l][:, 0] for l in LAYERS], 1) @ self.w + self.b
        patch = sum(hs[l][:, 1:] @ self.w[i * 1024:(i + 1) * 1024] for i, l in enumerate(LAYERS))
        return logit, patch
net = Net(clip.cpu()).eval()
os.makedirs(f"{OUT}/web", exist_ok=True)
f32 = "/kaggle/tmp/model_fp32.onnx"; q8 = f"{OUT}/web/model_int8.onnx"
torch.onnx.export(net, torch.zeros(1, 224, 224, 3), f32, input_names=["image"], output_names=["logit", "patch"], opset_version=17, dynamo=False)
quantize_dynamic(f32, q8, weight_type=QuantType.QUInt8)
print("int8 MB", round(os.path.getsize(q8) / 1e6, 1), flush=True)
so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
sess = ort.InferenceSession(q8, so, providers=["CPUExecutionProvider"])
def score8(paths, tag):
    t0 = time.time(); out = []
    for i, p in enumerate(paths):
        out.append(float(sess.run(None, {"image": np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)[None]})[0][0]))
        if i % 500 == 0: print(tag, i, f"{time.time()-t0:.0f}s", flush=True)
    return np.array(out), (time.time() - t0) / max(1, len(paths))
# 실제 배포 경로(int8 + PIL 디코드)로 검증 세트에서 기준점을 다시 정함: 사람 750 + AI 750
vi = np.concatenate([np.where(yv == 0)[0], np.random.RandomState(0).choice(np.where(yv == 1)[0], (yv == 0).sum(), replace=False)])
v8, spi = score8([P(VA)[i] for i in vi], "val8"); yv8 = yv[vi]
hi = float(np.quantile(v8[yv8 == 0], 0.95, method="higher")); lo = min(float(np.quantile(v8[yv8 == 1], 0.05, method="lower")), hi)
def zones(s): return dict(ai=float((s > hi).mean()), hold=float(((s > lo) & (s <= hi)).mean()), human=float((s <= lo).mean()), n=int(len(s)))
t8, _ = score8(P(TE), "test8")
R.update(int8_mb=round(os.path.getsize(q8) / 1e6, 1), int8_sec_per_img=round(spi, 3), hi=hi, lo=lo,
         int8_meddiff=float(np.median(np.abs(v8 - s_va[vi]))), int8_maxdiff=float(np.abs(v8 - s_va[vi]).max()),
         val_auc_int8=float(roc_auc_score(yv8, v8)), test_auc_int8=float(roc_auc_score(yt, t8)),
         test_human=zones(t8[yt == 0]), test_ai=zones(t8[yt == 1]),
         test_by_cls={c: zones(t8[(TE.cls.astype(str) == c).values]) for c in sorted(TE.cls.astype(str).unique())},
         test_by_gen={g: zones(t8[(TE.generator == g).values]) for g in sorted(TE.generator.astype(str).unique())})
nm = glob.glob("/kaggle/input/**/novelai_meta.csv", recursive=True)
if nm:
    root = os.path.dirname(nm[0]); NA = pd.read_csv(nm[0])
    n8, _ = score8([f"{root}/{p}" for p in NA.path], "novelai"); R["novelai"] = zones(n8)
print(json.dumps(R, indent=1), flush=True)
json.dump(R, open(f"{OUT}/web/web_info.json", "w"), indent=1)
pd.DataFrame(dict(path=TE.path, label=yt, cls=TE.cls, generator=TE.generator, s_fp32=s_te, s_int8=t8)).to_csv(f"{OUT}/test_scores.csv", index=False)
print("WEBINFO_B64", base64.b64encode(json.dumps(R).encode()).decode())

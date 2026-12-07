# v4 실험: (1) 지금 사이트 모델(v3)이 GPT·NovelAI 그림을 얼마나 맞히나
#          (2) NovelAI v3 + GPT-4o 그림을 학습에 넣으면 얼마나 나아지나 (시험 그림은 학습과 다른 묶음)
#          (3) 조각(패치) 방식: 원본을 짧은 변 672까지만 줄이고 224 창을 112씩 밀며 조각마다 점수 → 평균/상위25%/최댓값으로 합침
# 2x2 비교: {예전 데이터(AniPro만), 새 데이터(+NovelAI v3 +GPT)} x {전체 한 장(224), 조각}
# 필요: GPU(T4 권장), 인터넷 켜기. 입력(선택): anime-ai-detector-clip 노트북 출력(clip_probe.npz), anipro-novelai(novelai_224.zip),
#       직접 만든 NovelAI V5 원본 zip(NovelAI_test*.zip)을 올린 데이터셋이 있으면 원본 해상도 시험에도 씀
# %% 0) 준비
import os, glob, io, re, json, time, zipfile, hashlib, subprocess, pathlib, base64, math
from concurrent.futures import ThreadPoolExecutor
subprocess.run("which 7z >/dev/null || (apt-get -qq update && apt-get -qq install -y p7zip-full)", shell=True)
import numpy as np, pandas as pd, torch, requests
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
from huggingface_hub import hf_hub_download, hf_hub_url, snapshot_download
from transformers import CLIPVisionModel
Image.MAX_IMAGE_PIXELS = None
DEV = "cuda"
# Colab: 결과는 구글 드라이브에 저장(세션이 끊겨도 남음), 큰 임시 파일은 런타임 디스크에
from google.colab import drive; drive.mount("/content/drive")
DRV = pathlib.Path("/content/drive/MyDrive/ai_detector_v4")
INP = str(DRV / "input")      # 여기에 novelai_224.zip, novelai_v5_672.zip (있으면 clip_probe.npz)을 올려 두기
TMP = pathlib.Path("/content/tmp"); TMP.mkdir(exist_ok=True)
OUT = DRV / "out"; OUT.mkdir(parents=True, exist_ok=True)
CK = DRV / "ckpt"; CK.mkdir(parents=True, exist_ok=True)   # 특징 추출 결과(다시 돌릴 때 건너뜀)
assert torch.cuda.is_available(), "GPU가 없어요: 런타임 > 런타임 유형 변경 > T4 GPU"
T0 = time.time()
def log(*a): print(f"[{(time.time()-T0)/60:5.1f}분]", *a, flush=True)

# %% 1) AniPro 원본 해상도 (13GB, 암호 ZIP) — 사람 그림과 SD·SDXL·FLUX 그림. 분할은 예전과 똑같이(ID 기준, 시드 42)
SRC = TMP / "AniPrO"
if not (SRC / "real").exists():
    RAW = TMP / "anipro_raw"
    snapshot_download("YAN-LIU05/AniPro", repo_type="dataset", allow_patterns=["anime_dataset_zip/*"], local_dir=str(RAW))
    pw = pd.read_csv(RAW / "anime_dataset_zip/PASSWORDS.csv")
    for _, r in pw.iterrows():
        z = RAW / "anime_dataset_zip" / r["archive"]
        res = subprocess.run(["7z", "x", str(z), f"-p{r['password']}", f"-o{SRC}", "-y", "-bso0", "-bsp0"], capture_output=True, text=True)
        log(r["archive"], "ok" if res.returncode == 0 else res.stderr[:200]); z.unlink()
SKIP = {"inpainting", "text2image"}
def parse(p):
    rel = p.relative_to(SRC); cls = rel.parts[0]
    if cls == "real": return cls, int(p.stem), "human"
    tok = p.stem.split("_")
    return cls, int(rel.parts[1]), next((t for t in tok if not t.isdigit() and t not in SKIP), "unknown")
rows = [dict(path=str(p), **dict(zip(["cls", "id", "generator"], parse(p))))
        for c in ["real", "inpainting", "text2image"] for p in (SRC / c).rglob("*") if p.is_file()]
A = pd.DataFrame(rows)
ids = np.array(sorted(A["id"].unique())); np.random.default_rng(42).shuffle(ids); n = len(ids)
A["split"] = A["id"].map({int(i): ("train" if k < 0.70 * n else "val" if k < 0.85 * n else "test") for k, i in enumerate(ids)})
A["label"] = (A.cls != "real").astype(int); A["source"] = "anipro_" + A.cls; A["group"] = A.generator
r0 = np.random.default_rng(0)
def take(df, k): return df.sample(n=min(k, len(df)), random_state=int(r0.integers(1e9)))
A = pd.concat([A[(A.split == "train") & (A.label == 0)],
               take(A[(A.split == "train") & (A.cls == "inpainting")], 1750), take(A[(A.split == "train") & (A.cls == "text2image")], 1750),
               A[(A.split == "val") & (A.label == 0)], take(A[(A.split == "val") & (A.label == 1)], 750),
               A[A.split == "test"]])
log("AniPro", pd.crosstab(A.split, A.cls).to_dict())

# %% 2) NovelAI v3 (shareAI/novelai3, Apache-2.0). painter 묶음 → 학습·검증, year 묶음 → 시험 (프롬프트 주제가 다름)
#  주의: 사람이 거르지 않은 데이터라 그림은 특징 계산에만 쓰고 결과 그림(히트맵)에는 쓰지 않음
def nai3(zname, k, seed):
    z = hf_hub_download("shareAI/novelai3", zname, repo_type="dataset", local_dir=str(TMP / "nai3_raw"))
    zf = zipfile.ZipFile(z)
    names = [x for x in zf.namelist() if re.search(r"/results-\d+x\d+/[^/]+\.png$", x) and "__MACOSX" not in x and "/._" not in x]
    pick = list(np.random.default_rng(seed).choice(names, min(k, len(names)), replace=False))
    d = TMP / "nai3" / zname[:-4]; d.mkdir(parents=True, exist_ok=True)
    for x in pick: zf.extract(x, d)
    os.remove(z); return [str(d / x) for x in pick]
pt = nai3("painter.zip", 2300, 1); yr = nai3("year.zip", 1000, 2)
N3 = pd.DataFrame(dict(path=pt + yr, label=1, source="nai3", generator="novelai3",
                       group=["painter"] * len(pt) + ["year"] * len(yr), split=["train"] * 2000 + ["val"] * (len(pt) - 2000) + ["test"] * len(yr)))
log("NovelAI v3", N3.groupby("split").size().to_dict())

# %% 3) GPT-4o (FreedomIntelligence/ShareGPT-4o-Image, Apache-2.0) — 프롬프트로 그림체 이미지만 골라 tar에서 필요한 것만 받음
REPO_G = "FreedomIntelligence/ShareGPT-4o-Image"
J = json.load(open(hf_hub_download(REPO_G, "text_to_image.json", repo_type="dataset")))
ANIME = re.compile(r"\b(anime|manga|chibi|ghibli|cel[- ]shad\w*|waifu|visual novel)\b", re.I)
DRAWN = re.compile(r"illustration|cartoon|comic", re.I)
G = pd.DataFrame([dict(name=os.path.basename(e["output_image"]), prompt=e["input_prompt"]) for e in J])
G["kind"] = np.where(G.prompt.str.contains(ANIME), "anime", np.where(G.prompt.str.contains(DRAWN), "drawn", ""))
G = G[G.kind != ""].reset_index(drop=True); WANT = set(G.name)
GD = TMP / "gpt"; GD.mkdir(exist_ok=True)
def tar_fetch(fname):
    """tar 머리(512바이트)만 Range 요청으로 훑어 필요한 그림만 받음. Range가 안 되면 통째로 흘려 받으며 고름"""
    url0 = hf_hub_url(REPO_G, fname, repo_type="dataset"); s = requests.Session()
    url = s.head(url0, allow_redirects=True, timeout=60).url
    def rng(a, b):
        nonlocal url
        for t in range(5):
            r = s.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=120, stream=True)
            if r.status_code == 206: return r.content
            r.close()
            if r.status_code in (403, 410, 401): url = s.head(url0, allow_redirects=True, timeout=60).url
            elif r.status_code == 200: raise RuntimeError("no-range")
            time.sleep(2 * (t + 1))
        raise RuntimeError(f"range fail {r.status_code}")
    off, got, long = 0, 0, None
    while True:
        h = rng(off, off + 4095)
        if len(h) < 512 or h[:512] == b"\0" * 512: break
        name = h[:100].split(b"\0")[0].decode("utf-8", "ignore"); pre = h[345:500].split(b"\0")[0].decode("utf-8", "ignore")
        if pre: name = pre + "/" + name
        sz = h[124:136]; size = int.from_bytes(sz[1:], "big") if sz[0] & 0x80 else int(sz.split(b"\0")[0].strip() or b"0", 8)
        typ = h[156:157]; data = off + 512; nxt = data + (size + 511) // 512 * 512
        if typ in (b"L", b"x", b"g"):
            ext = h[512:512 + size] if size <= len(h) - 512 else rng(data, data + size - 1)
            if typ == b"L": long = ext.split(b"\0")[0].decode()
            elif typ == b"x":
                m_ = re.search(rb"\d+ path=([^\n]*)\n", ext); long = m_.group(1).decode() if m_ else long
            off = nxt; continue
        if long: name, long = long, None
        b = os.path.basename(name)
        if typ in (b"0", b"\0") and b in WANT and not (GD / b).exists():
            (GD / b).write_bytes(rng(data, data + size - 1)); got += 1
        off = nxt
    return fname, got
TARS = [f"text_to_image_part_{i}.tar" for i in range(10)]
def fetch_one(f):
    try: return tar_fetch(f)
    except RuntimeError as e:
        log(f, "Range 안 됨, 흘려 받기로 바꿈", e)
        import tarfile; got = 0
        with requests.get(hf_hub_url(REPO_G, f, repo_type="dataset"), stream=True, timeout=300) as r:
            tf_ = tarfile.open(fileobj=r.raw, mode="r|")
            for ti in tf_:
                b = os.path.basename(ti.name)
                if ti.isfile() and b in WANT: (GD / b).write_bytes(tf_.extractfile(ti).read()); got += 1
        return f, got
with ThreadPoolExecutor(10) as ex:
    for f, g in ex.map(fetch_one, TARS): log(f, "받은 그림", g)
G = G[[(GD / x).exists() for x in G.name]].reset_index(drop=True)
G["path"] = [str(GD / x) for x in G.name]
rg = np.random.default_rng(3); u = rg.random(len(G))
# 애니 프롬프트 그림 절반은 시험용으로 떼어 둠. 나머지(애니 절반 + 일반 그림체)는 학습 90% / 검증 10%
G["split"] = np.where((G.kind == "anime") & (u < 0.5), "test", np.where(rg.random(len(G)) < 0.1, "val", "train"))
G = G.assign(label=1, source=np.where(G.split == "test", "gpt_anime", "gpt"), generator="gpt4o", group=G.kind)
G[["name", "kind", "split", "prompt"]].to_csv(OUT / "gpt_used.csv", index=False)
wc = snapshot_download("neonforestmist/GPT_Watercolor_Anime_Style_Images", repo_type="dataset", allow_patterns=["images/*"], local_dir=str(TMP / "gptwc"))
WC = pd.DataFrame(dict(path=sorted(glob.glob(f"{wc}/images/*.png")))).assign(label=1, source="gpt_watercolor", generator="gpt", group="watercolor", split="test")
log("GPT", G.groupby(["kind", "split"]).size().to_dict(), "수채화", len(WC))

# %% 4) 직접 만든 NovelAI V5 그림 — 학습에는 절대 안 씀(시험 전용)
V = []
nm = glob.glob(f"{INP}/**/novelai_meta.csv", recursive=True); nz = glob.glob(f"{INP}/**/novelai_224.zip", recursive=True)
if not nm and nz:
    zipfile.ZipFile(nz[0]).extractall(TMP / "nai224"); nm = glob.glob(str(TMP / "nai224/**/novelai_meta.csv"), recursive=True)
if nm:
    NA = pd.read_csv(nm[0]); root = os.path.dirname(nm[0])
    V.append(pd.DataFrame(dict(path=[f"{root}/{p}" for p in NA.path], label=1, source="v5_224", generator="novelai_v5", group=NA.group, split="test", pre224=True)))
full = sorted(glob.glob(f"{INP}/**/NovelAI_test*.zip", recursive=True))
if full:
    seen, fp = set(), []
    for z in full:
        d = TMP / "v5full" / pathlib.Path(z).stem; zf = zipfile.ZipFile(z)
        for x in zf.namelist():
            if not re.search(r"\.(png|webp|jpe?g)$", x, re.I) or "__MACOSX" in x: continue
            b = zf.read(x); h = hashlib.md5(b).hexdigest()
            if h in seen: continue
            seen.add(h); p = d / f"{h}{pathlib.Path(x).suffix}"; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b)
            fp.append((str(p), pathlib.Path(z).stem))
    V.append(pd.DataFrame(dict(path=[a for a, _ in fp], label=1, source="v5_full", generator="novelai_v5", group=[g for _, g in fp], split="test")))
# 원본을 짧은 변 672로 줄여 올린 판(novelai_v5_672.zip, JPEG 93): 조각 방식 입력 크기와 같음
v672 = sorted(glob.glob(f"{INP}/**/novelai_v5_672/**/*.jpg", recursive=True))
zz = glob.glob(f"{INP}/**/novelai_v5_672.zip", recursive=True)
if not v672 and zz:
    zipfile.ZipFile(zz[0]).extractall(TMP); v672 = sorted(glob.glob(str(TMP / "novelai_v5_672/**/*.jpg"), recursive=True))
if v672 and not full:
    V.append(pd.DataFrame(dict(path=v672, label=1, source="v5_full", generator="novelai_v5", group=[pathlib.Path(p).parent.name for p in v672], split="test")))
log("V5", {v.source.iloc[0]: len(v) for v in V} if V else "없음 (anipro-novelai 데이터셋을 붙이면 시험에 들어감)")

ALL = pd.concat([A, N3, G.drop(columns=["name", "kind", "prompt"]), WC] + V, ignore_index=True)
ALL["pre224"] = ALL["pre224"].fillna(False).astype(bool) if "pre224" in ALL else False
ALL["old"] = ALL.source.str.startswith("anipro")          # 예전 데이터(AniPro만)인지
log(pd.crosstab(ALL.source, ALL.split).to_string())

# %% 5) 그림 → (전체 224 한 장, 증강 한 장, 조각들). 형식 차이를 없애려고 모든 그림을 RGB(투명→흰 배경) → 크기 조정 → JPEG 90 한 번
SHORT_P, WIN, STRIDE, TRAIN_K = 672, 224, 112, 8
def to_rgb(im):
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA"); bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.split()[-1]); return bg
    return im.convert("RGB")
def jpeg(im, q=90):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b).convert("RGB")
def global_view(im):
    s = 256 / min(im.size); W, H = max(224, round(im.width * s)), max(224, round(im.height * s))
    g = im.resize((W, H), Image.BICUBIC); l, t = (W - 224) // 2, (H - 224) // 2
    return jpeg(g.crop((l, t, l + 224, t + 224)))
def augment(g, rs):
    if rs.random() < 0.5: g = jpeg(g, int(rs.integers(50, 96)))
    if rs.random() < 0.3:
        k = int(rs.integers(112, 201)); g = g.resize((k, k), Image.BOX).resize((224, 224), Image.BILINEAR)
    return g
def grid(n): return sorted(set(list(range(0, n - WIN + 1, STRIDE)) + [n - WIN]))
def patch_view(im):
    s = min(1.0, SHORT_P / min(im.size)); s = max(s, WIN / min(im.size))
    if abs(s - 1) > 1e-6: im = im.resize((max(WIN, round(im.width * s)), max(WIN, round(im.height * s))), Image.BICUBIC)
    im = jpeg(im); a = np.asarray(im)
    pos = [(y, x) for y in grid(im.height) for x in grid(im.width)]
    return np.stack([a[y:y + WIN, x:x + WIN] for y, x in pos]), pos, im.size
class DS(torch.utils.data.Dataset):
    def __init__(s, df): s.df = df.reset_index(drop=True)
    def __len__(s): return len(s.df)
    def __getitem__(s, i):
        r = s.df.iloc[i]; rs = np.random.default_rng(i)
        try:
            im = to_rgb(Image.open(r.path))
            if r.pre224:     # 이미 224로 줄여 둔 그림: 조각 = 그 한 장
                g = np.asarray(im); return i, g, g, g[None], [(0, 0)], (224, 224), ""
            g = global_view(im); P, pos, size = patch_view(im)
            if r.split == "train" and len(P) > TRAIN_K:
                k = rs.choice(len(P), TRAIN_K, replace=False); P = P[k]; pos = [pos[j] for j in k]
            return i, np.asarray(g), np.asarray(augment(g, rs)), P, pos, size, ""
        except Exception as e:
            z = np.zeros((224, 224, 3), np.uint8); return i, z, z, z[None], [(0, 0)], (224, 224), str(e)[:100]
MEAN = torch.tensor([0.4815, 0.4578, 0.4082], device=DEV).view(1, 3, 1, 1); STD = torch.tensor([0.2686, 0.2613, 0.2758], device=DEV).view(1, 3, 1, 1)
LAYERS = [12, 16, 20, 24]
clip = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14", torch_dtype=torch.float16).to(DEV).eval()
@torch.no_grad()
def feats(u8):
    out = []
    for k in range(0, len(u8), 128):
        x = torch.from_numpy(u8[k:k + 128]).to(DEV).permute(0, 3, 1, 2).float() / 255
        hs = clip(pixel_values=((x - MEAN) / STD).half(), output_hidden_states=True).hidden_states
        out.append(torch.cat([hs[l][:, 0] for l in LAYERS], 1).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)
import pickle
if (CK / "done.pkl").exists():
    FG, FA, PF, PI = [np.load(CK / f"{k}.npy") for k in ("FG", "FA", "PF", "PI")]
    ALL, POS, SIZE, ERR = pickle.load(open(CK / "done.pkl", "rb")); N = len(ALL); ok = (ALL.err == "").values
    log("저장해 둔 특징을 불러왔어요 (특징 추출 건너뜀)", FG.shape, PF.shape)
else:
    N = len(ALL)
    FG = np.zeros((N, 4096), np.float16); FA = np.zeros((N, 4096), np.float16)
    PF, PI, POS, SIZE, ERR = [], [], {}, {}, {}
    dl = torch.utils.data.DataLoader(DS(ALL), batch_size=8, num_workers=os.cpu_count(), collate_fn=lambda b: b, prefetch_factor=4)
    t1 = time.time()
    for bi, b in enumerate(dl):
        idx = [x[0] for x in b]
        FG[idx] = feats(np.stack([x[1] for x in b]))
        tr = [j for j, x in enumerate(b) if ALL.split.iat[x[0]] == "train"]
        if tr: FA[[idx[j] for j in tr]] = feats(np.stack([b[j][2] for j in tr]))
        P = np.concatenate([x[3] for x in b]); PF.append(feats(P))
        for x in b:
            PI.append(np.full(len(x[3]), x[0], np.int32)); POS[x[0]] = x[4]; SIZE[x[0]] = x[5]
            if x[6]: ERR[x[0]] = x[6]
        if bi % 200 == 0: log(f"특징 {min(N, (bi + 1) * 8)}/{N}  조각 {sum(len(p) for p in PI)}  {(time.time() - t1) / 60:.1f}분")
    PF = np.concatenate(PF); PI = np.concatenate(PI)
    log("특징 끝", FG.shape, PF.shape, "읽기 실패", len(ERR))
    ALL["n_patch"] = np.bincount(PI, minlength=N); ALL["err"] = [ERR.get(i, "") for i in range(N)]
    ok = (ALL.err == "").values
    np.save(TMP / "FG.npy", FG); np.save(TMP / "PF.npy", PF); np.save(TMP / "PI.npy", PI)
    np.save(OUT / "feat_global_fp16.npy", FG); ALL.to_csv(OUT / "items.csv", index=False)
    for k, v in (("FG", FG), ("FA", FA), ("PF", PF), ("PI", PI)): np.save(CK / f"{k}.npy", v)
    pickle.dump((ALL, POS, SIZE, ERR), open(CK / "done.pkl", "wb"))

# %% 6) 분류기 학습과 평가
def fit_lr(X, y, l2):
    Xt = torch.tensor(X, device=DEV, dtype=torch.float32); mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    Z = (Xt - mu) / sd; del Xt; yt = torch.tensor(y, device=DEV, dtype=torch.float32)
    wt = torch.where(yt == 1, 0.5 / yt.mean(), 0.5 / (1 - yt.mean()))
    w = torch.zeros(Z.shape[1], device=DEV, requires_grad=True); b = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=500, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = (wt * torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yt)).mean() + l2 * (w * w).sum() / 2
        loss.backward(); return loss
    opt.step(closure)
    W = (w / sd).detach().cpu().numpy().astype(np.float32); B = float((b - (mu * w / sd).sum()).detach().cpu())
    del Z; torch.cuda.empty_cache(); return W, B
sp, lab, old = ALL.split.values, ALL.label.values, ALL.old.values
TRm, VAm, TEm = (sp == "train") & ok, (sp == "val") & ok, (sp == "test") & ok
def agg(pl, how):
    """조각 점수(pl, 조각 단위) → 그림 점수. mean / top25(상위 25% 평균) / max"""
    s = pd.Series(pl).groupby(PI)
    if how == "mean": r = s.mean()
    elif how == "max": r = s.max()
    else: r = s.apply(lambda v: np.sort(v.values)[-max(1, math.ceil(len(v) * 0.25)):].mean())
    return r.reindex(range(N)).values
def thresholds(s):
    hi = float(np.quantile(s[VAm & (lab == 0)], 0.95, method="higher"))
    lo = min(float(np.quantile(s[VAm & (lab == 1)], 0.05, method="lower")), hi); return hi, lo
S, TH, INFO = {}, {}, {}
# (A) 지금 사이트 모델 v3 (같은 CLIP 특징 + 배포된 분류기 가중치, 기준점도 배포 때 것)
pz = glob.glob(f"{INP}/**/clip_probe.npz", recursive=True)
if pz:
    z = np.load(pz[0]); S["v3_site"] = FG.astype(np.float32) @ z["w"] + float(z["b"]); TH["v3_site"] = (float(z["hi"]), float(z["lo"]))
    INFO["v3_site"] = "현재 사이트(v3) 분류기, fp32 기준점 hi/lo 그대로"
else: log("clip_probe.npz 입력 없음 → v3 측정은 global_old(같은 방식 재학습)로 대신")
L2S = [0.03, 0.1, 0.3, 1.0, 3.0]
def global_probe(name, use):
    trm = TRm & use; X = np.concatenate([FG[trm], FA[trm]]).astype(np.float32); y = np.r_[lab[trm], lab[trm]]
    best = None
    for l2 in L2S:
        w, b = fit_lr(X, y, l2); s = FG.astype(np.float32) @ w + b; auc = roc_auc_score(lab[VAm], s[VAm])
        if best is None or auc > best[0]: best = (auc, l2, w, b, s)
    S[name] = best[4]; TH[name] = thresholds(best[4]); INFO[name] = f"전체 224 한 장, l2={best[1]}, 검증 AUC {best[0]:.3f}"
    np.savez(OUT / f"probe_{name}.npz", w=best[2], b=np.float32(best[3]), hi=TH[name][0], lo=TH[name][1], layers=np.array(LAYERS))
    log(name, INFO[name])
def patch_probe(name, use):
    trp = (TRm & use)[PI]; X = PF[trp].astype(np.float32); y = lab[PI][trp]; best = None
    for l2 in L2S:
        w, b = fit_lr(X, y, l2); pl = np.concatenate([PF[k:k + 200000].astype(np.float32) @ w for k in range(0, len(PF), 200000)]) + b
        sm = agg(pl, "mean"); auc = roc_auc_score(lab[VAm], sm[VAm])
        if best is None or auc > best[0]: best = (auc, l2, w, b, pl)
    for how in ["mean", "top25", "max"]:
        s = agg(best[4], how); S[f"{name}_{how}"] = s; TH[f"{name}_{how}"] = thresholds(s)
        INFO[f"{name}_{how}"] = f"조각 {SHORT_P}/{WIN}/{STRIDE}, 합치기={how}, l2={best[1]}"
    np.savez(OUT / f"probe_{name}.npz", w=best[2], b=np.float32(best[3]), layers=np.array(LAYERS),
             **{f"hi_{h}": TH[f"{name}_{h}"][0] for h in ["mean", "top25", "max"]}, **{f"lo_{h}": TH[f"{name}_{h}"][1] for h in ["mean", "top25", "max"]})
    np.save(TMP / f"pl_{name}.npy", best[4]); log(name, f"l2={best[1]}, 검증 AUC(mean) {best[0]:.3f}")
global_probe("global_old", old); global_probe("global_new", np.ones(N, bool))
patch_probe("patch_old", old); patch_probe("patch_new", np.ones(N, bool))
# 둘 섞기: 전체 한 장(새 데이터)과 조각 평균(새 데이터) 점수를 검증 사람 그림 기준으로 표준화해 평균
def zs(s): h = s[VAm & (lab == 0)]; return (s - h.mean()) / h.std()
S["mix_new"] = (zs(S["global_new"]) + zs(S["patch_new_mean"])) / 2; TH["mix_new"] = thresholds(S["mix_new"]); INFO["mix_new"] = "global_new + patch_new_mean 평균"

# 시험: 사람 = AniPro 시험 사람 750장. AI 묶음마다 탐지율과 AUC
src = ALL.source.values; human_te = TEm & (lab == 0)
SETS = {"anipro_ai(SD·SDXL·FLUX)": TEm & old & (lab == 1), "anipro_inpainting": TEm & (src == "anipro_inpainting"),
        "anipro_text2image": TEm & (src == "anipro_text2image"), "nai3_year(처음 보는 주제)": TEm & (src == "nai3"),
        "gpt_anime(떼어 둔 절반)": TEm & (src == "gpt_anime"), "gpt_watercolor(다른 출처)": TEm & (src == "gpt_watercolor"),
        "v5_224(직접 만든 NovelAI, 224판)": TEm & (src == "v5_224"), "v5_full(직접 만든 NovelAI, 원본)": TEm & (src == "v5_full")}
SETS = {k: v for k, v in SETS.items() if v.sum() > 0}
rows = []
for meth, s in S.items():
    hi, lo = TH[meth]
    rows.append(dict(method=meth, set="사람(AniPro 시험)", n=int(human_te.sum()), auc=np.nan,
                     ai=(s[human_te] > hi).mean(), hold=((s[human_te] > lo) & (s[human_te] <= hi)).mean(), human=(s[human_te] <= lo).mean()))
    for k, mk in SETS.items():
        v = s[mk]; rows.append(dict(method=meth, set=k, n=int(mk.sum()), auc=roc_auc_score(np.r_[np.zeros(human_te.sum()), np.ones(len(v))], np.r_[s[human_te], v]),
                                    ai=(v > hi).mean(), hold=((v > lo) & (v <= hi)).mean(), human=(v <= lo).mean()))
R = pd.DataFrame(rows); R.to_csv(OUT / "results.csv", index=False)
pd.set_option("display.width", 250)
print(R.pivot(index="set", columns="method", values="ai").round(3).to_string())
print(R.pivot(index="set", columns="method", values="auc").round(3).to_string())
pd.DataFrame({k: v for k, v in S.items()}).assign(path=ALL.path, source=ALL.source, split=ALL.split, label=ALL.label).to_csv(OUT / "scores.csv", index=False)
json.dump(dict(info=INFO, th=TH, n={f"{a}/{b}": int(v) for (a, b), v in ALL.groupby(["source", "split"]).size().items()},
               params=dict(SHORT_P=SHORT_P, WIN=WIN, STRIDE=STRIDE, TRAIN_K=TRAIN_K), errors=len(ERR)), open(OUT / "info.json", "w"), indent=1, ensure_ascii=False)

# %% 7) 사이트에 실제로 올라간 int8 모델로도 새 시험 묶음 일부를 잼 (CPU, 그림당 약 0.7초)
try:
    subprocess.run("pip install -q onnxruntime==1.20.1", shell=True)
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
    sess = ort.InferenceSession(hf_hub_download("lemona05/anime-ai-detector", "model_int8.onnx"), so, providers=["CPUExecutionProvider"])
    wi = json.load(open(hf_hub_download("lemona05/anime-ai-detector", "web_info.json")))
    ds = DS(ALL); r8 = []
    for k, mk in SETS.items():
        ii = np.where(mk)[0]; ii = np.random.default_rng(0).choice(ii, min(200, len(ii)), replace=False)
        s8 = np.array([float(sess.run(None, {"image": ds[i][1].astype(np.float32)[None]})[0].ravel()[0]) for i in ii])
        r8.append(dict(set=k, n=len(ii), ai=(s8 > wi["hi"]).mean(), hold=((s8 > wi["lo"]) & (s8 <= wi["hi"])).mean(), human=(s8 <= wi["lo"]).mean()))
        log("int8", r8[-1])
    pd.DataFrame(r8).to_csv(OUT / "site_int8.csv", index=False)
except Exception as e: log("int8 측정 건너뜀:", e)

# %% 8) 조각 히트맵 예시 (NovelAI v3 묶음은 거르지 않은 데이터라 제외)
pl = np.load(TMP / "pl_patch_new.npy"); hi_m = TH["patch_new_max"][0]
def heat(i):
    r = ALL.iloc[i]; im = to_rgb(Image.open(r.path)); s = min(1.0, SHORT_P / min(im.size)); s = max(s, WIN / min(im.size))
    if abs(s - 1) > 1e-6: im = im.resize((max(WIN, round(im.width * s)), max(WIN, round(im.height * s))), Image.BICUBIC)
    acc = np.zeros((im.height, im.width)); cnt = np.zeros_like(acc)
    for (y, x), v in zip(POS[i], pl[PI == i]): acc[y:y + WIN, x:x + WIN] += v; cnt[y:y + WIN, x:x + WIN] += 1
    h = acc / np.maximum(cnt, 1); hn = np.clip((h - (hi_m - 4)) / 8, 0, 1)
    col = np.stack([255 * hn, 60 * (1 - hn), 255 * (1 - hn)], -1)
    a = np.asarray(im, np.float32) * 0.55 + col * 0.45
    return Image.fromarray(np.clip(np.concatenate([np.asarray(im, np.float32), a], 1), 0, 255).astype(np.uint8))
HD = OUT / "heatmaps"; HD.mkdir(exist_ok=True)
for k in ["anipro_inpainting", "anipro_text2image", "gpt_anime", "gpt_watercolor", "v5_full", "anipro_real"]:
    ii = np.where(TEm & (src == k) & (ALL.n_patch.values > 1))[0][:3]
    for i in ii:
        try: heat(i).save(HD / f"{k}_{i}_max{S['patch_new_max'][i]:.1f}.jpg", quality=85)
        except Exception as e: log("히트맵 실패", i, e)
log("끝. 결과:", OUT)
print("RESULT_B64", base64.b64encode(R.round(4).to_csv(index=False).encode()).decode())

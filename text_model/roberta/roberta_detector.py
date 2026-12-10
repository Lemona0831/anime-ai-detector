# 사이트용 KLUE-RoBERTa 글 판별기 (int8 ONNX, CPU). 필요: onnxruntime, tokenizers, numpy
# 사용: det = RobertaDetector(폴더); det.score(["글1", "글2"]) -> logit 차이 배열 (양수 = AI 쪽)
#       det.score_document(글, chunks_fn) -> 조각별 점수와 문서 점수(조각 평균)
import hashlib, json, os, numpy as np

class RobertaDetector:
    def __init__(self, d, threads=2, out_dir=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.info = json.load(open(os.path.join(d, "roberta_info.json"), encoding="utf-8"))
        P = json.load(open(os.path.join(d, "parts.json")))
        f = os.path.join(out_dir or d, P["file"])  # out_dir: 이어 붙인 파일을 둘 곳(앱 폴더가 쓰기 금지일 때)
        if not (os.path.exists(f) and os.path.getsize(f) == P["bytes"]):  # GitHub 100MB 제한 때문에 나눠 둔 조각을 한 번 이어 붙임
            h = hashlib.sha256(); tmp = f + ".tmp"
            with open(tmp, "wb") as w:
                for p in P["parts"]:
                    b = open(os.path.join(d, p["name"]), "rb").read(); h.update(b); w.write(b)
            if h.hexdigest() != P["sha256"]: os.remove(tmp); raise ValueError("model parts sha256 mismatch")
            os.replace(tmp, f)
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        self.tok.enable_truncation(self.info["max_tokens"])
        self.hi, self.lo = self.info["hi"], self.info["lo"]

    def score(self, texts):
        # 한 편씩 채점함. ONNX로 내보낸 모델은 여러 편을 패딩해서 한 번에 넣으면 점수가 틀어져서(시험에서 최대 13점 차이) 묶음 처리를 쓰지 않음
        out = []
        for t in texts:
            e = self.tok.encode(t)
            lg = self.sess.run(None, {"input_ids": np.array([e.ids], np.int64), "attention_mask": np.array([e.attention_mask], np.int64)})[0][0]
            out.append(float(lg[1] - lg[0]))
        return np.array(out, dtype=float)

    def zone(self, v): return "ai" if v > self.hi else "human" if v <= self.lo else "hold"

    def score_document(self, text, chunks_fn=None, long_chars=1200):
        # 1,200자 이하는 한 번에(512토큰 넘는 뒷부분은 잘림), 더 길면 800자 조각마다 채점하고 평균을 문서 점수로 씀
        parts = chunks_fn(text) if (chunks_fn and len(text) > long_chars) else [text]
        s = self.score(parts)
        return dict(parts=parts, scores=s, doc_score=float(s.mean()), zones=[self.zone(v) for v in s], doc_zone=self.zone(float(s.mean())))

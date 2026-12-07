# 올린 문서 파일에서 글자만 꺼내기: txt / docx / pdf / hwpx / hwp(한글 5.0)
import io, re, zipfile, zlib, struct
import xml.etree.ElementTree as ET


def _txt(b):
    for enc in ("utf-8-sig", "cp949", "utf-16"):
        try: return b.decode(enc)
        except UnicodeDecodeError: pass
    return b.decode("utf-8", "ignore")


def _docx(b):
    import docx
    d = docx.Document(io.BytesIO(b))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts.append(" ".join(c.text for c in row.cells))
    return "\n".join(parts)


def _pdf(b):
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(b)).pages)


def _hwpx(b):
    z = zipfile.ZipFile(io.BytesIO(b))
    secs = sorted((n for n in z.namelist() if re.match(r"Contents/section\d+\.xml$", n)),
                  key=lambda n: int(re.findall(r"\d+", n)[-1]))
    out = []
    for n in secs:
        root = ET.fromstring(z.read(n))
        for p in root.iter():
            if p.tag.endswith("}p"):
                t = "".join(x.text or "" for x in p.iter() if x.tag.endswith("}t"))
                if t: out.append(t)
    return "\n".join(out)


def _hwp(b):
    import olefile
    f = olefile.OleFileIO(io.BytesIO(b))
    hdr = f.openstream("FileHeader").read()
    flags = struct.unpack("<I", hdr[36:40])[0]
    if flags & 2: raise ValueError("암호가 걸린 한글 파일은 읽을 수 없어요")
    if flags & 4: raise ValueError("배포용 한글 파일은 읽을 수 없어요")
    compressed = bool(flags & 1)
    secs = sorted((e for e in f.listdir() if len(e) == 2 and e[0] == "BodyText"), key=lambda e: int(e[1][7:]))
    out = []
    for e in secs:
        data = f.openstream(e).read()
        if compressed: data = zlib.decompress(data, -15)
        i = 0
        while i + 4 <= len(data):
            h = struct.unpack("<I", data[i:i + 4])[0]; i += 4
            tag, size = h & 0x3FF, (h >> 20) & 0xFFF
            if size == 0xFFF: size = struct.unpack("<I", data[i:i + 4])[0]; i += 4
            rec = data[i:i + size]; i += size
            if tag != 67: continue          # HWPTAG_PARA_TEXT
            s, j = [], 0
            while j + 2 <= len(rec):
                c = struct.unpack("<H", rec[j:j + 2])[0]
                if c < 32:
                    if c in (1, 2, 3, 11, 12, 14, 15, 16, 17, 18, 21, 22, 23): j += 16; continue   # 확장 컨트롤(8글자)
                    if c in (4, 5, 6, 7, 8, 19, 20): j += 16; continue                            # 인라인 컨트롤(8글자)
                    if c == 9: s.append("\t")
                    elif c in (10, 13): s.append("\n")
                    j += 2; continue
                s.append(chr(c)); j += 2
            out.append("".join(s))
    return "\n".join(out)


READERS = {"txt": _txt, "md": _txt, "docx": _docx, "pdf": _pdf, "hwpx": _hwpx, "hwp": _hwp}


def extract(name, b):
    ext = name.rsplit(".", 1)[-1].lower()
    if ext not in READERS: raise ValueError("지원하지 않는 형식이에요")
    t = READERS[ext](b)
    t = re.sub(r"[ \t ]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n\n", t).strip()


def chunks(text, size=800):
    """문단 경계를 지키며 약 size자씩 묶음. 너무 긴 문단은 문장 단위로 나눔"""
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    units = []
    for p in paras:
        if len(p) <= size: units.append(p)
        else: units += [s for s in re.split(r"(?<=[.!?。])\s+|(?<=다\.)\s*", p) if s.strip()]
    out, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) + 1 > size: out.append(cur); cur = u
        else: cur = (cur + "\n" + u) if cur else u
    if cur:
        if out and len(cur) < size // 3: out[-1] += "\n" + cur
        else: out.append(cur)
    return out


# ---------------- 비본문 걸러내기 ----------------
# 표지(과목명·학번 빈칸), 목차, 참고문헌, URL 줄은 글쓴이의 문장이 아니라서 판정에서 뺌
import re as _re
_URL = _re.compile(r"(https?://|www\.|doi\.org|\.(com|kr|org|net|go\.kr)\b)", _re.I)
_REF = _re.compile(r"^\s*(\[\d+\]|\(\d+\)|\d+\)|[①-⑳])?\s*.*(검색일|접속일|Retrieved|available at|\bdoi\b|ISBN|pp\.|Vol\.|\(\d{4}\)\.?|\d{4}[.,]\s*\d{1,2}[.,]\s*\d{1,2}\.?\s*$)", _re.I)
_TOC = _re.compile(r"(\.{3,}|·{3,}|…{2,})\s*\d+\s*$|^\s*(\d+(\.\d+)*\.?|[IVX]+\.|[가-하]\.|제\s*\d+\s*[장절])\s*\S.{0,28}\s+\d{1,3}\s*$")
_BLANK = _re.compile(r"_{3,}|＿{2,}|:\s*$|^\s*(과목|과목명|학번|이름|성명|담당\s*교수|교수|제출일|학과|전공|팀원|조)\s*[:：]?")
_REFHEAD = _re.compile(r"^\s*(참고\s*문헌|참고\s*자료|References|Bibliography|출처)\s*$", _re.I)
_TOCHEAD = _re.compile(r"^\s*(목\s*차|차\s*례|Contents)\s*$", _re.I)


def hangul_ratio(s):
    t = [c for c in s if not c.isspace()]
    return sum("가" <= c <= "힣" for c in t) / max(1, len(t))


def body_text(text):
    """판정용 본문만 남김. 돌려주는 값: (본문, 뺀 줄 수)"""
    keep, dropped, in_refs = [], 0, False
    for ln in text.split("\n"):
        s = ln.strip()
        if not s:
            keep.append(""); continue
        if _REFHEAD.match(s):
            in_refs = True; dropped += 1; continue
        if _TOCHEAD.match(s):
            dropped += 1; continue
        hk = sum("가" <= c <= "힣" for c in s)
        heading = len(s) <= 40 and not _re.search(r"([다요음함됨임]\s*[.!?]?|[.!?…])\s*[\"'”’)\]]*\s*$", s)
        bad = (in_refs or heading or _URL.search(s) or _REF.match(s) or _TOC.search(s) or _BLANK.search(s)
               or hk < 10 or hangul_ratio(s) < 0.4)
        if in_refs and hk >= 40 and hangul_ratio(s) >= 0.6 and not _URL.search(s):
            in_refs = False; bad = False  # 참고문헌 다음에 본문이 다시 시작된 경우
        if bad:
            dropped += 1; continue
        keep.append(ln)
    out = _re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip()
    return out, dropped

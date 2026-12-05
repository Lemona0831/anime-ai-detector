# 애니 그림 AI 판별기

애니메이션 풍 그림 한 장을 넣으면 AI로 만든 그림일 가능성을 **AI 가능성 높음 / 판단 보류 / 사람 가능성 높음** 세 구간으로 알려 주는 참고용 보조 도구예요. 인공지능 기말 프로젝트의 서비스 버전이에요.

- 브라우저판: https://lemona05-anime-ai-detector.static.hf.space
- 모델: https://huggingface.co/lemona05/anime-ai-detector

> 결과는 참고용이에요. 누군가의 그림을 AI라고 단정하는 근거로 쓰지 마세요.

## 모델
- 미리 학습된 CLIP ViT-L/14(가중치 고정)의 12·16·20·24번째 층 CLS 특징(4096차원) 위에 로지스틱 회귀 하나를 학습
- 학습 데이터: 사람 그림 + SD·SDXL·FLUX.1 생성 그림(전체 생성·부분 수정), 224×224 JPEG(품질 90)
- JPEG 디코더 차이(TF·Pillow·브라우저)에 점수가 흔들리지 않게 여러 디코더로 연 그림을 함께 학습
- 배포용으로 ONNX + int8 동적 양자화(약 300MB). 기준점과 사이트에 보이는 오판 비율은 **이 int8 모델로 직접 잰 값**
- 기준점: 검증 세트 사람 그림 상위 5% 점수(AI 가능성 높음), AI 그림 하위 5% 점수(사람 가능성 높음)

## 두 가지 버전
| | 브라우저판 (`web/`) | 서버판 (`streamlit_app.py`) |
|---|---|---|
| 실행 위치 | 방문자 브라우저 (ONNX Runtime Web) | Streamlit Community Cloud |
| 그림 전송 | 기기 밖으로 안 나감 | 서버로 전송(저장 안 함) |
| 첫 사용 | 모델 약 300MB 한 번 내려받음 | 오래 안 쓰면 잠들어서 첫 접속이 느림 |

둘 다 같은 모델 파일(Hugging Face 모델 저장소)과 같은 전처리(투명 → 흰 배경, 짧은 변 256 BICUBIC, 가운데 224, JPEG 90)를 써요.

## 폴더
- `streamlit_app.py`, `requirements.txt`: 서버판
- `web/`: 브라우저판 페이지 틀과 서비스 워커, 결과 수치를 채우는 `fill_web.py`
- `training/`: Kaggle에서 돌린 학습·변환(`kaggle_probe_v3.py`)과 업로드 스크립트

UI 요소 일부는 [Lucian UX/UI Prompt](https://lucianlabs.dev/uxui-prompt/)(MIT)를 참고했어요.

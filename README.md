# 모두몰 고객 응대 HITL 에이전트

LLM(gpt-4o-mini)이 고객 문의에 자동 응답을 생성하되, 환불/보상 약속이나 고객 불만 등 위험 요소가 감지되면 사람의 검토를 거쳐야만 고객에게 전송되는 Human-in-the-Loop 시스템입니다.

## 구조

```
고객 문의 → [LLM 답변 생성] → [게이트 판정] →── 자동 통과 ──→ [전송]
                                    │
                                    └── 검토 필요 ──→ [사람 검토] →── 승인 ──→ [전송]
                                                         ├── 반려 ──→ [반려 처리]
                                                         ├── 수정 후 승인 ──→ [전송]
                                                         └── 다시 판정 (최대 2회) ──→ [LLM 재생성]
```

## 기술 스택

- **LangGraph** — StateGraph + interrupt/Command(resume=) 기반 HITL
- **OpenAI gpt-4o-mini** — Structured Output으로 답변 생성
- **SqliteSaver** — 파일 기반 체크포인터 (상태 영속)
- **Streamlit** — 데모 UI

## 설치 및 실행

```bash
pip install -r requirements.txt
```

`.env` 파일에 OpenAI API 키를 설정합니다:

```
OPENAI_API_KEY=sk-...
```

### Streamlit 데모

```bash
streamlit run app.py
```

### CLI 테스트

```bash
python agent.py
```

### 게이트 기준 평가

```bash
python evaluate.py          # 캐시된 LLM 판정 사용
python evaluate.py --refresh  # LLM 판정 재실행
```

## 게이트 기준

| 기준 | 설명 |
|------|------|
| 환불/보상 약속 | LLM 답변에 환불, 보상, 할인 등 금전적 약속 포함 |
| 불만 키워드 | 고객 문의에 보상/손해/항의/불만/할인/분실 등 키워드 포함 |
| 확신도(low) | LLM 자체 판단 confidence가 "low" |
| 인용 검증 | 인용한 매뉴얼 조항이 실제 존재하지 않음 |

**최적 조합: 환불약속 + 불만키워드** — 개입률 40%, 미탐 3건, 오탐 0건 (25건 테스트 기준)

## 파일 구조

```
├── agent.py             # HITL 에이전트 (LangGraph)
├── evaluate.py          # 게이트 기준 평가
├── app.py               # Streamlit 데모 UI
├── requirements.txt     # 패키지 목록
├── REPORT.md            # 상세 보고서
├── .env                 # OpenAI API 키 (커밋 제외)
└── data/
    ├── policy_modumall.md      # 고객 서비스 매뉴얼
    ├── evalset.csv             # 평가 데이터셋 (25건)
    └── eval_judgments.json     # LLM 판정 캐시
```

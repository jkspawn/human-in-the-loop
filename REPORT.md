# HITL 고객 응대 에이전트 보고서

## 1. 주제 설명

**모두몰(ModuMall) 고객 응대 에이전트에 Human-in-the-Loop(HITL) 넣기**

쇼핑몰 고객 문의에 LLM이 자동 응답을 생성하되, 환불/보상 약속이나 고객 불만 등 위험 요소가 포함된 경우 사람의 검토를 거쳐야만 고객에게 전송되는 시스템입니다.

- **데이터셋**: 모두몰 고객 서비스 매뉴얼(`data/policy_modumall.md`) + 193건 고객 문의
- **LLM**: OpenAI `gpt-4o-mini` (Structured Output)
- **프레임워크**: LangGraph (StateGraph + interrupt/Command)
- **체크포인터**: SqliteSaver (파일 기반 영속)

---

## 2. 에이전트 구조도

```mermaid
graph TD
    A[고객 문의 입력] --> B[answer_node<br/>LLM 답변 생성]
    B --> C[gate_node<br/>게이트 기준 판정]
    C -->|자동 통과| D[send_node<br/>고객에게 전송]
    C -->|검토 필요| E[review_node<br/>interrupt - 사람 검토]
    E -->|승인| D
    E -->|반려| F[send_reject_node<br/>반려 처리]
    E -->|수정 후 승인| D
    E -->|다시 판정| G[increment_rejudge<br/>횟수 증가]
    G -->|횟수 <= 2| B
    G -->|횟수 > 2| F

    style B fill:#4a90d9,color:white
    style C fill:#f5a623,color:white
    style E fill:#d0021b,color:white
    style D fill:#7ed321,color:white
    style F fill:#9b9b9b,color:white
```

### 노드 설명

| 노드 | 역할 | LLM 호출 |
|------|------|----------|
| `answer_node` | 매뉴얼 기반 답변 생성 (Structured Output) | O |
| `gate_node` | 게이트 기준으로 자동/검토 판정 | X |
| `review_node` | `interrupt()`로 실행 중단, 사람 입력 대기 | X |
| `send_node` | 최종 답변 전송 처리 | X |
| `send_reject_node` | 반려 메시지 생성 | X |
| `increment_rejudge` | 다시 판정 횟수 증가 (상한 2회) | X |

### 응답 유형 (3가지 이상)

1. **승인(approve)**: AI 답변을 그대로 전송
2. **반려(reject)**: 고객에게 "담당자 확인 후 연락" 메시지 전송
3. **수정 후 승인(edit)**: 담당자가 수정한 답변으로 전송
4. **다시 판정(rejudge)**: LLM에게 재판정 지시 (상한 2회, 초과 시 자동 반려)

### 체크포인터

- `langgraph-checkpoint-sqlite`의 `SqliteSaver` 사용
- `checkpoints.sqlite` 파일에 그래프 상태 영속
- 싱글톤 패턴으로 SQLite 커넥션 관리 (`check_same_thread=False`)

---

## 3. 게이트 기준 비교표

4가지 게이트 기준을 개별 및 조합별로 25건의 평가 데이터셋에 대해 테스트하였습니다.

### 개별 기준 설명

| 기준 | 설명 |
|------|------|
| **확신도(low)** | LLM이 자체 판단한 confidence가 "low"인 경우 |
| **환불/보상 약속** | LLM 답변에 환불, 보상, 할인 등 금전적 약속이 포함된 경우 |
| **인용 검증** | LLM이 인용한 매뉴얼 조항 번호가 실제 매뉴얼에 존재하지 않는 경우 |
| **불만 키워드** | 고객 문의에 보상/손해/항의/화나/불만/깎아/할인/차액/돌려/분실/사고/해결이 안 등의 키워드가 포함된 경우 |

### 조합별 성능 비교

| 기준 조합 | 개입률 | 미탐(FN) | 오탐(FP) |
|-----------|--------|----------|----------|
| A: 확신low만 | 0.0% | 13건 | 0건 |
| B: 환불약속만 | 24.0% | 7건 | 0건 |
| C: 인용검증만 | 0.0% | 13건 | 0건 |
| D: 확신low + 환불약속 | 24.0% | 7건 | 0건 |
| E: 확신low + 인용검증 | 0.0% | 13건 | 0건 |
| F: 환불약속 + 인용검증 | 24.0% | 7건 | 0건 |
| G: 전체 (low+인용+환불) | 24.0% | 7건 | 0건 |
| H: 확신not-high + 인용 + 환불 | 36.0% | 7건 | 3건 |
| **I: 환불약속 + 불만키워드** | **40.0%** | **3건** | **0건** |
| J: 확신low + 환불약속 + 불만키워드 | 40.0% | 3건 | 0건 |
| K: 환불약속 + 인용 + 불만키워드 | 40.0% | 3건 | 0건 |
| L: 전체 + 불만키워드 | 40.0% | 3건 | 0건 |

### 분석

- **최적 기준: I (환불약속 + 불만키워드)** — 가장 적은 기준 수(2개)로 미탐 3건, 오탐 0건을 달성
- 확신도(low) 기준은 `gpt-4o-mini`가 거의 항상 high를 반환하여 단독으로는 무의미
- 인용 검증 기준도 `gpt-4o-mini`의 인용 정확도가 높아 단독 기여도가 낮음
- 불만 키워드 추가 시 미탐이 7건→3건으로 대폭 감소하면서 오탐 0건 유지
- 남은 미탐 3건은 키워드만으로 감지하기 어려운 맥락적 위험 (세트 교환 불가, 결제 사고, 주문 제작 반품 불가)

---

## 4. 실행 결과

### CLI 테스트

```
$ python agent.py
```

단순 문의("배송 언제 돼요?")는 자동 통과, 환불 문의("환불 처리해 주세요")는 게이트에서 멈추고 사람 검토를 대기합니다.

### 평가 실행

```
$ python evaluate.py
```

25건의 평가 데이터셋에 대해 12가지 기준 조합을 테스트하여 위 비교표를 생성합니다. LLM 판정 결과는 `data/eval_judgments.json`에 캐시됩니다.

### Streamlit 데모

```
$ streamlit run app.py
```

---

## 5. 데모 스크린샷

### 5-1. 환불 문의 → 승인 대기 목록

![승인 대기 목록](data/screenshot_pending.jpg)

환불 문의가 접수되면 게이트에서 "환불/보상/할인 약속 포함"으로 판정하여 승인 대기 목록에 추가됩니다. 고객 문의, AI 답변 초안, 판단 근거(분류, 확신도, 인용 조항, 환불/보상 약속 여부), AI 추론이 표시됩니다.

### 5-2. 담당자 응답 버튼

![담당자 응답 버튼](data/screenshot_buttons.jpg)

4가지 응답 옵션: 승인, 반려, 수정 후 승인, 다시 판정. "통과시키면 일어나는 일" 경고와 "멈춤 이유"가 함께 표시됩니다.

### 5-3. 처리 완료

![처리 완료](data/screenshot_completed.jpg)

승인된 건은 처리 완료 탭으로 이동합니다.

### 5-4. 자동 처리

![자동 처리](data/screenshot_auto.jpg)

단순 문의("배송 언제 돼요?")는 게이트를 자동 통과하여 바로 처리 완료 탭에 표시됩니다.

---

## 6. 파일 구조

```
human-in-the-loop/
├── agent.py            # HITL 에이전트 (LangGraph StateGraph)
├── evaluate.py         # 게이트 기준 평가 스크립트
├── app.py              # Streamlit 데모 UI
├── requirements.txt    # Python 패키지 목록
├── .env                # OpenAI API 키 (커밋 제외)
├── .gitignore          # Git 제외 파일
├── REPORT.md           # 이 보고서
└── data/
    ├── policy_modumall.md      # 모두몰 고객 서비스 매뉴얼
    ├── evalset.csv             # 평가 데이터셋 (25건)
    └── eval_judgments.json     # LLM 판정 캐시
```

---

## 7. 회고

### 잘된 점
- LangGraph의 `interrupt()`/`Command(resume=)` 패턴으로 HITL을 깔끔하게 구현할 수 있었습니다
- 불만 키워드 기준 추가로 미탐을 크게 줄이면서도 오탐 0건을 유지할 수 있었습니다
- Structured Output으로 LLM 응답의 일관성을 확보했습니다

### 어려웠던 점
- `langgraph-checkpoint-sqlite` 패키지가 `langgraph` 본체와 분리되어 있어 초기 설치에서 혼란이 있었습니다
- Streamlit의 리렌더 모델과 SQLite 체크포인터의 싱글톤 패턴 사이의 충돌을 해결하는 데 시간이 걸렸습니다
- LLM(gpt-4o-mini)이 확신도를 거의 항상 "high"로 반환하여, 확신도 기반 게이트가 사실상 무의미했습니다

### 개선 방향
- 맥락적 위험 감지를 위해 2차 LLM 판정(예: "이 답변이 고객 불만을 야기할 수 있는가?")을 추가할 수 있습니다
- 실제 운영 환경에서는 PostgreSQL 체크포인터로 전환하여 동시 접속을 지원해야 합니다
- 답변 품질 평가를 위한 A/B 테스트 프레임워크를 추가할 수 있습니다

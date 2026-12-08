# PARTNR 식탁 준비와 뒤정리

같은 사람과 여러 날 식탁을 차리는 실험이다. Qwen은 사람이 이미 나르기 시작한 접시를 함께 맡을지, 깨끗한 컵을 나를지 결정한다. 이동·집기·놓기·세척은 PARTNR의 기존 스킬이 실행한다. 파트너별 관찰 이력은 실행 중 메모리에 유지하고 매일 JSONL에 남긴다. 모델 가중치를 업데이트하는 과정은 없다.

## 연구실에서 실행하기

아래 명령은 `wshf253/partnr-planner`의 저장소 루트에서 실행한다. Habitat 환경과 HSSD, 식기, 로봇·사람 에셋은 저장소의 설치 절차를 따른다. [PARTNR 설치 문서](../INSTALLATION.md)

**터미널 1**에서 체크포인트를 지원하는 vLLM 환경으로 서버를 실행한다. 스크립트는 `/lab/ckpt/jsj412/Qwen3.8-27B`를 읽어 `qwen3.8-27B`라는 이름으로 서비스한다. 기본 주소는 `http://127.0.0.1:8010/v1`이다. GPU 두 장에 분산하려면 명령 뒤에 `--tensor-parallel-size 2`를 추가한다.

```bash
bash table_partner/serve_qwen.sh
```

**터미널 2**에서 PARTNR 환경으로 실행한다. 데이터셋은 한 번 생성해 세 파트너와 두 메모리 조건에 재사용한다.

```bash
conda activate habitat-llm
python -m table_partner generate --days 7 --seed 17
python -m table_partner run --days 7 --output outputs/table_partner/qwen-memory.jsonl
python -m table_partner run --days 7 --memory off --output outputs/table_partner/qwen-no-memory.jsonl
```

기존 실행 환경의 `PARTNR_LLM_BASE_URL`도 지원한다. 별도 서버를 우선 지정할 때는 `QWEN_BASE_URL`에 서버의 OpenAI 호환 `/v1` 주소를 지정한다. 서비스 이름이 다르면 `QWEN_MODEL`을, 인증이 필요하면 `QWEN_API_KEY`를 설정한다. 실험 로그 파일은 새 이름을 사용한다. 특정 파트너만 실행하려면 `--partner C`를 추가한다. 각 실행은 빈 이력으로 출발한다.

## 에피소드 구성

| 일차 | 실험 조건 |
|---|---|
| 1일 | 접시 두 개를 차리고 치운다. 사람이 먼저 접시를 놓으며 세 유형의 행동이 같다. |
| 2·3일 | 적은 일과 많은 일이 남은 상황에서 로봇이 한 번씩 접시 나르기에 합류한다. 사람이 맡을 수 있는 접시와 다른 일을 모두 남겨 둔다. |
| 4일 이후 | 날짜별로 식기의 수·출발 위치·컵의 청결 상태·이미 차려진 접시·준비 마감을 생성한다. 남은 일이 적은 날과 많은 날을 번갈아 배정한다. Qwen이 매일 한 번 개입 여부를 결정한다. |

A는 접시를 유지한다. B는 개입을 보면 컵으로 전환한다. C는 개입 직전 아직 식탁에 놓아야 할 식기가 5개 이상일 때 전환한다. 이 기준과 파트너 유형은 로봇 입력에서 숨긴다. 첫 버전은 반응을 결정적으로 설정했다. 이후의 분담은 관찰한 행동을 따라 정하고, 더러운 컵은 사람만 씻는다. 두 에이전트는 서로 다른 식기를 맡아 동시에 움직인다.

기본 장면은 `103997919_171031233`이다. 거실의 `table_1`을 식탁, 주방의 `table_0`을 뒤정리 장소로 쓴다. 시작 식기는 주방과 거실의 `table_2` 및 식탁에 배치한다. PARTNR 생성기가 배치한 물체의 실제 핸들을 평가식과 스킬에 연결한다. 식사 시점은 모든 목표 식기가 식탁에 모이고 컵이 깨끗한 순간으로 처리한다. 이후 같은 식기를 주방 탁자로 옮긴다.

## 결과 읽기

JSONL 한 줄은 한 파트너의 하루다. `observation`에는 로봇이 본 정보, `decision`에는 `join` 또는 `separate`, `evidence`에는 개입 전 남은 수와 관찰된 `stay` 또는 `switch`가 남는다. `probe=true`인 두 날의 선택은 실험자가 고정했다. 모델의 선택을 비교할 때는 4일차부터 같은 파트너와 날짜의 두 실행을 짝지으면 된다. `memory=off`에서는 Qwen에 전달하는 이력이 매번 비어 있다.

`ready_at`은 식탁 준비까지 걸린 스텝 수, `deadline`은 그날의 손님 도착 시점, `final_step`은 뒤정리까지 걸린 스텝 수다. `on_time`은 준비 마감 준수, `task_state_success`는 순서와 마지막 배치에 대한 성공, `success`는 두 조건을 모두 충족했음을 뜻한다. Habitat에서는 실제 시뮬레이터 스텝을 쓰며 기본 마감은 300·400·500스텝 중 하나다. 이 값은 초기 실험 설정으로, 같은 마감을 쓰려면 예를 들어 `--deadline 400`을 지정한다. 늦어도 뒤정리를 진행한다. 스킬 실패는 `error`에 기록된다.

## GPU 없이 로직 확인하기

```bash
python -m unittest -v table_partner.test_scenario
python -m table_partner run --backend symbolic --robot reference --output outputs/table_partner/reference.jsonl
```

기호 환경의 시간은 공동 운반에 한 단위, 세척이 포함되면 추가 한 단위다. 규칙 기반 로봇은 가장 비슷한 작업량에서 관찰한 전환 빈도로 선택한다. 모델 서버만 준비된 경우 `--backend symbolic --robot qwen`으로 물리 환경 없이 같은 의사결정을 시험할 수 있다.

## 커피상과 식후 정리 실험

`table_partner.routines`는 두 실험을 독립적으로 실행한다. 커피상은 물을 채워 전원을 켠 주전자를 주방에 놓은 뒤, 사람이 캔 또는 가까운 컵을 향할 때 로봇의 첫 이동을 바꿔 본다. 두 사람이 같은 물건을 향하면 접근 후 사람이 먼저 집고 로봇은 다른 물건을 맡는다. 두 파트너 × 두 강제 선택으로 총 4회를 실행한다. 물 끓는 시간은 모델링하지 않는다.

식후 정리에서는 사람만 더러운 컵을 씻을 수 있다. 첫 접시를 옮긴 뒤 남은 양, 세척할 컵의 유무, 또는 둘 모두에 반응하는 세 사람을 비교한다. 일이 많고 컵이 더러운 첫날에는 세 사람 모두 컵으로 전환한다. 이후 적은 일·더러운 컵, 많은 일·깨끗한 컵 조건에서 각각 관찰을 추가한다. 평가용 4개 배치를 같은 파트너의 과거 경험 0·1·3개로 각각 재실행한다. 평가 행동은 기억에 추가하지 않는다. 사람 정책은 결정적이며 Qwen은 식후 정리의 평가 시점에만 판단한다.

저장소 루트에서 기호 검증을 실행한다.

```bash
python -m table_partner.routines coffee --output outputs/coffee-symbolic.jsonl
python -m table_partner.routines cleanup --policy reference --output outputs/cleanup-symbolic.jsonl
```

Habitat 생성기는 설치된 HSSD 장면에서 수도꼭지 마커와 물건을 올릴 수 있는 표면을 함께 확인한다. 선택한 수전 핸들은 에피소드에 저장한다. 기존 로그에 `on,None`이 보이면 코드 업데이트 후 아래 `--generate`로 데이터셋을 다시 만든다. 커피상 분담은 스크립트로 정해지며, 식후 정리의 Qwen 평가에는 모델 서버가 필요하다.

```bash
python -m table_partner.routines coffee --generate
python -m table_partner.routines cleanup --generate
python -m table_partner.routines coffee --backend habitat --output outputs/coffee-habitat.jsonl
python -m table_partner.routines cleanup --backend habitat --policy qwen --output outputs/cleanup-habitat.jsonl
```

`--seed`를 바꾸면 데이터셋을 같은 시드로 다시 생성한다. 결과 한 줄에 시작 배치, 두 에이전트의 스킬 기록, 성공 여부, 완료 스텝을 남긴다. 커피상에서는 같은 파트너에서 캔과 컵을 먼저 선택한 두 결과를, 식후 정리에서는 같은 평가일·파트너의 세 결과를 비교한다. 실패도 기록하며 경험 수집에 실패한 파트너는 평가에서 제외되므로 비교 전에 행 수와 오류를 확인한다. 기호 스텝은 단순화한 거리·조작 비용이며 Habitat 스텝과 단위가 다르다.

### 연구실 식후 정리 일괄 실행

```bash
lab-run --new --spare --gpus 4 --cpus 24 --mem 110G -- bash scripts/run_cleanup_qwen.sh
```

첫 GPU는 Qwen 서버, 나머지 세 GPU는 각각 한 파트너의 Habitat 실행을 맡는다. 생성한 데이터셋은 공유하며 각 파트너의 경험일은 순서대로 실행한다. GPU 2~3장으로도 같은 명령에서 수량을 줄여 실행할 수 있다. GPU 1장이면 모델과 Habitat가 공유한다. vLLM 메모리 예약 비율은 전용 GPU에서 0.90, 공유 시 0.75이며 `-- env GPU_MEM=0.85 bash scripts/run_cleanup_qwen.sh`처럼 재정의한다. 로그와 개별 결과는 실행마다 새로 만든 `outputs/cleanup-*`에 저장한다. 세 파트너의 45개 결과와 초기 위치를 확인한 뒤 `results.jsonl`을 생성한다.

### 식후 정리 강제 분담 비교

```bash
lab-run --new --spare --gpus 3 --cpus 24 --mem 110G -- bash scripts/run_cleanup_forced.sh
```

기본 입력은 가장 최근 완료된 이력 비교 실행의 데이터셋이다. 특정 실행과 비교하려면 스크립트 뒤에 해당 실행의 `episodes.json.gz` 경로를 지정한다. 세 파트너를 병렬 실행하고 4~7일차에 사람이 첫 접시를 치운 다음 로봇이 `join`과 `separate`를 각각 선택한다. Qwen 호출과 경험 수집은 생략한다. `summary.json`에는 12쌍의 완료 스텝, `separate - join` 차이, 5일차 washing/both의 승자 역전 여부가 기록된다. 동률은 승자 역전에 포함하지 않고, 실패한 쌍은 시간 비교에서 제외한다.

### 두 방의 식기를 미리 나눠서 회수하기 (routes)

매 회차에 서로 다른 방에 놓인 접시와 컵을 하나씩 주방으로 가져온다. 두 에이전트는 상대의 이번 선택을 보기 전에 동시에 출발한다. 같은 물체를 골랐다면 도착한 뒤 사람이 그 물체를 맡고 로봇이 다른 방으로 이동한다. 더러운 컵은 주방에 모은 뒤 사람이 씻는다. 한 날에 2~3회 선택하며, 로봇은 그날 이미 관찰한 반응과 조건별로 허용된 이전 날짜의 관찰만 받는다. 파트너의 컵 우선 규칙은 각각 큰 식사(3회 회수), 현재 컵이 더러움, 두 조건 모두다. 배치와 파트너는 고정 시드로 비교한다.

먼저 Qwen 없이 3 GPU로 24회 분담 비교를 실행한다. 이 비교는 하루 내내 접시 또는 컵으로 먼저 출발하는 두 전략의 결과다. 단일 회차의 이동 비용은 decisions의 steps에 기록된다.

```bash
lab-run --new --spare --gpus 3 --cpus 24 --mem 110G -- env ROUTINE=routes bash scripts/run_cleanup_forced.sh
```

다음으로 위 실행에서 생성한 episodes.json.gz 경로를 지정해 동일한 배치에서 Qwen을 비교한다.

```bash
lab-run --new --spare --gpus 4 --cpus 24 --mem 110G -- env ROUTINE=routes CLEANUP_DATASET=outputs/실제-routes-forced-폴더/episodes.json.gz bash scripts/run_cleanup_qwen.sh
```

평가 로그의 decisions에서 predicted와 human을 비교하면 상대 예측 정확도, choice와 human이 같으면 방향 전환, steps는 해당 회차 소요 시간이다. 하루의 첫 회차는 당일 관찰이 없으므로 이전 날짜의 기억 효과를 별도로 확인할 수 있다. 성공 여부와 일별 총 스텝도 함께 비교한다. 기호 환경은 주방 양쪽에 방이 하나씩 있는 단순 거리 모형이며 실제 3D 동선은 장면마다 달라진다.

### 로봇이 먼저 식기를 옮기는 실험

식기가 있는 방과 주방에 각각 로봇과 사람을 배치한 뒤 측정을 시작합니다.
로봇은 더러운 컵을 수도로 가져다주거나 접시를 주방으로 옮깁니다. 이 실험은 첫 행동을 강제로 지정하며,
영상 또는 방 단위 가시성을 평가하지 않습니다. 컵 전달 후 사람은 바로 씻거나 다른 접시를 먼저 수거합니다.
첫 행동이 접시 수거이면 두 파트너 모두 컵을 가져와 씻습니다. 세 식기의 최종 위치와 컵의 청결을 평가합니다.

```bash
lab-run --new --spare --gpus 2 --cpus 16 --mem 80G -- bash scripts/run_robot_first.sh
```

각 파트너의 JSONL에 배치 종료 시점의 위치, 첫 행동과 소요 스텝, 사람의 반응, 전체 행동 기록을 저장합니다.
summary.json의 steps_saved_by_staging은 같은 날 접시 수거로 시작한 경우에서 컵 전달로 시작한 경우의 완료 스텝을 뺀 값입니다.
양수이면 컵 전달이 빠릅니다. crossover는 파트너에 따라 더 빠른 첫 행동이 뒤집혔는지 표시합니다.

### Qwen으로 첫 행동 선택하기

```bash
lab-run --new --spare --gpus 2 --cpus 8 --mem 80G -- bash scripts/run_robot_first_qwen.sh
```

스크립트는 기본적으로 가장 최근 robot-first 강제 비교 폴더를 사용합니다. 특정 실행을 고르려면 폴더 경로를 첫 인자로 전달합니다.
Qwen3.8-27B를 GPU 두 장에 분할해 실행하고, 각 평가 배치에서 모델이 선택한 행동의 비용을 기존 Habitat 기록에서 읽습니다.
네 배치를 차례로 하나씩 평가용으로 빼고 나머지 세 배치를 경험일로 사용합니다.
경험일에는 원본 배치 번호가 홀수면 컵을 전달한 기록, 짝수면 접시를 수거한 기록에서 사람의 반응을 읽습니다.
같은 평가 배치와 파트너에 대해 0·1·3일 이력을 각각 독립 요청으로 보냅니다.
decisions.jsonl에는 입력과 선택을, summary.json에는 이력 길이별 성공 수와 시간 차이를 기록합니다.
평균 시간 및 최단 행동 대비 추가 스텝은 두 행동이 모두 성공한 배치·파트너 쌍만 사용합니다.

같은 장면에서 현재 파트너와 다른 파트너의 이력을 바꿔 비교하려면
`bash scripts/compare_partner_history.sh`를 실행합니다. 첫 인자로 기존 Qwen 결과 폴더를 지정할 수 있습니다.
두 파트너에게 이미 보낸 동일 장면의 Qwen 요청을 재사용하고, 선택된 행동의 비용은 현재 파트너의 Habitat 기록에서 읽습니다.
`partner_history_comparison.json`의 `mean_steps_saved_with_own.swapped`는 다른 사람 이력 대비,
`none`은 무이력 대비 현재 사람의 이력이 절약한 평균 스텝입니다. 양수이면 현재 사람의 이력이 빠릅니다.

### 대화와 새 활동으로의 전이

```bash
lab-run --new --spare --gpus 2 --cpus 16 --mem 100G -- bash scripts/run_partner_dialog.sh
```

첫 GPU는 Qwen3.8-27B 서버 전용(기본 메모리 사용률 90%), 둘째 GPU는 Habitat 전용이다.
한 시드에서 경험 6회와 평가 40회를 실제로 각각 시작한다. 방 정리와 작업 공간 준비의 세 경험일 이후 손님상 준비 두 배치에서 평가한다.
실행 폴더의 episodes.jsonl에 시작 위치, 모델에 준 관찰, 첫 분담, 발화자(0 로봇, 1 사람), 전송·수신 스텝과 물리 행동을 저장한다.
partner_records.json은 파트너별 경험 기록이다. summary.json은 조건별 성공 수, 전체 조건이 성공한 공통 배치·파트너 수, 그 쌍의 평균 물리 스텝과 평균 발화 수를 제공한다.
대화는 무료이며 발화 하나를 한 턴으로 센다. 사람이 먼저 제안하는 평가일도 있다. 로봇은 직접 역할을 고르거나 질문·분담 제안 중 하나를 보낸다.
사람은 고정 정책으로 수락하거나 자기 역할을 다시 제안한다. 역할 충돌 시 다음 물리 작업 경계에서 전달되는 인계 요청도 기록한다.
LLawCo의 Talk[message] 및 speech 이벤트 표현을 이 실험의 두 계획자에게 연결했다. 현재 대화는 정해진 발화 선택지 안에서 진행한다.

경험일 대화 접근을 비교하려면 같은 시드로 위 명령 끝에
`--dataset outputs/<기존-실행>/episodes.json.gz --silent-experience`를 추가한다.
평가 조건은 무이력, 같은/다른 파트너 1·3일 이력, 사람의 현재 기본 역할을 알려주는 oracle, 고정 첫 선택 세 가지, 같은 파트너 3일 이력에서 평가 대화를 끈 조건이다.
물리 지표와 함께 대화 턴을 비교한다. 첫날은 두 파트너가 동일하게 행동할 수 있는 독립 과제다.

GPU 없는 프로토콜 확인은 다음 명령으로 실행한다.

```bash
python -m unittest discover -s table_partner/tests -p test_partner_dialog.py
python -m table_partner.run_dialog --backend symbolic --policy reference --output outputs/dialog-check
```

먼저 Habitat에서 메시지 전달만 확인하려면 다음 두 에피소드를 실행한다. 두 방향의 수신 횟수와 실제로 성공한 양쪽의 스킬 큐가 요청에 따라 달라졌는지를 검사한다.

```bash
lab-run --new --spare --gpus 1 --cpus 8 --mem 64G -- .venv/bin/python -m table_partner.run_dialog --check-delivery --output outputs/dialog-delivery-17
```

### 한 번 물어보고 기다릴지, 먼저 시작할지

```bash
lab-run --new --spare --gpus 2 --cpus 16 --mem 100G -- bash scripts/run_ask_or_act.sh
```

새 데이터셋에는 사람 전용 준비 접시가 한 개 더 있다. 짧은 조건은 사람이 주방에서 접시를 들고 내려놓기만 하면 되고, 긴 조건은 같은 접시를 옆방에서 가져오는 일부터 남아 있다. 같은 배치를 두 조건 모두에서 평가한다. 준비 과정에서 이미 진행한 동작은 측정 전에 실행한다.
직접 역할을 선택하면 로봇은 즉시 작업을 시작한다. 사람이 같은 역할을 택하면 원래 물건이 있던 곳에 간 뒤 다른 역할을 맡는 고정 정책을 사용한다. 질문하면 사람이 준비 접시를 실제로 놓을 때까지 로봇이 기다린다. 답은 한 번 전달되며 두 에이전트는 합의한 역할을 수행한다.

6개 경험 에피소드에서는 양쪽 파트너에게 같은 질문을 한다. 첫날은 두 파트너의 답이 같고 이후에는 역할이 갈린다. 평가에는 2개 손님상 배치 × 2개 준비 상태 × 2명 × 8조건이 있다. 세 강제 행동과 Qwen의 무이력 및 같은/다른 파트너 1·3일 이력을 각각 새로 실행한다. `steps`는 결정 이후 팀 완료 스텝, `wait_steps`는 답을 기다린 물리 스텝이다. 질문 없이 진행한 실행의 대기는 0이다. `summary.json`은 전체 성공 수와 모든 조건이 성공한 공통 사례의 질문율, 평균 대기·완료 시간, 세 강제 행동 중 가장 빠른 선택 대비 추가 스텝을 담는다. `forced_costs`에서 배치·준비 상태·파트너별로 세 행동을 비교할 수 있다.

강제 행동 24회만 먼저 확인하려면 위 명령에서 GPU를 한 장으로 줄이고 스크립트 끝에 `--forced-only`를 붙인다. 본 실험에 같은 배치를 쓰려면 `--dataset outputs/<강제실행폴더>/episodes.json.gz`를 전달한다. 다른 시드는 `env SEED=18 bash scripts/run_ask_or_act.sh`처럼 지정한다.

### Two-room partner transfer

Launch the two scenarios independently. A calibration worker per GPU tests three first decisions at the same physical decision point with a common reference continuation. Each seed evaluates both partners on two held-out layouts (12 episodes). The top-level summary lists tied fastest openings as well as strict partner-dependent reversals. A layout family passes the pilot screen only when the two partners have disjoint fastest choices, the direction repeats across all calibration seeds, and at least two distinct starting arrangements were measured.

```bash
lab-run --new --spare --gpus 3 --cpus 24 --mem 110G -- bash scripts/run_two_rooms.sh delivery --forced-only
lab-run --new --spare --gpus 3 --cpus 24 --mem 110G -- bash scripts/run_two_rooms.sh search --forced-only
```

To run Qwen on the retained delivery families, use the delivery calibration directory printed by the first command. For search, use the search scenario and its own calibration report.

```bash
lab-run --new --spare --gpus 3 --cpus 24 --mem 110G -- env SEEDS="20 21 22" \
  bash scripts/run_two_rooms.sh delivery --calibration outputs/<delivery-calibration-run>/summary.json
```

GPU 0 serves Qwen3.8-27B at the existing lab checkpoint with 90% memory utilization. Remaining GPUs run independent Habitat seeds. With an external QWEN_BASE_URL all GPUs can run Habitat. Omit --calibration for an unscreened diagnostic run. With the flag, a failed screen stops transfer and the calibration seeds are excluded. SEEDS defaults to 17 18 19. Per-seed episodes.jsonl retains unsuccessful runs, scene/surface names and distances, starting poses, observations given to the planner, current-episode decisions, communications, physical action queues and time. The aggregate summary includes success counts, timed-out/error counts, missed goals, paired time deltas with coverage, human turns, word counts, duplicate trips, and idle simulator steps (no active skill in that agent's queue).

Delivery experience starts with a close kitchen-to-dining route, then a distant single item and a distant batch. People stage cups at a kitchen counter (a placeable kitchen table is the fallback). Books go to the living room. Transfer puts books and board games away in a bedroom and a work/play room. The asset is a board game, not individually simulated pieces. Routes are ranked by surface-center Euclidean distance; costs use actual skills. In the first allocation of a transfer episode a private seeded draw can change a person's intention. A truthful answer resolves it; a proposed reassignment is accepted. In a batch a sourcing partner can stage the next item during the current delivery. When both approach the same job, the robot keeps it and the person changes jobs. Search randomizes target placement between two surfaces; the person looks at one and helps return other items. Reports of incidental sightings occur with probability 0.8 or 0.2 depending on the partner; both report blockers. Room observations use an explicit surface-inspection model, not image recognition. Agent inputs omit remote object positions.

Experience is saved per partner after three days. Each primary transfer cell starts fresh and receives no other evaluation episode. The two partners take the held-out layouts in opposite orders. Raw memory uses at most six observations; rule conditions use context-specific outcomes and counts with the same 2048-character serialized memory ceiling. Fixed rules use early encounters; frozen rules use the complete experience record, and updated rules also incorporate evidence as the current episode unfolds. Generic rules pool both people and use coordination principles adapted from [LLawCo](https://github.com/wshf253/llawco/blob/0f08a418295840829b9e5aa012ab562912298363/LLawCo_partnr/llm_align/prompt/principles.json); the model weights are fixed. Fresh, swapped and oracle conditions share the same actions. The first-question baseline asks once at the opening and uses the same planner for the rest of the task. A new individual of the same policy type uses an independent private draw; compare old-partner memory against a fresh agent on that same new individual. Generic and oracle trials do not expose the individual random draw. A full unscreened run uses six experience and 56 evaluation episodes per seed.

Fast protocol checks:

```bash
python -m unittest discover -s table_partner/tests
python -m table_partner.run_two_rooms --backend symbolic --scenario delivery --policy reference --output outputs/test-two-rooms
```

### Missing cup and partner reports

Run from the repository root with the PARTNR assets installed. One GPU serves
Qwen and the other GPUs run independent Habitat seeds.

```bash
lab-run --new --spare --gpus 3 --cpus 24 --mem 110G -- env SEEDS="20 21 22" bash scripts/run_cup_search.sh
```

Each seed has six experience days and twelve held-out days. Two thirds of
each phase have the cup on the living-room table, the remainder in the study.
The human picks up a plate in the living room. Table inspection is modeled
on arrival, with no camera input to Qwen. A person who sees the cup volunteers
its location with probability 0.8 or 0.2, depending on their persistent profile.
Asking blocks the robot until the person physically delivers the plate.
Searching starts immediately and automatically continues to the other table
after an empty visit. Both objects must finish on the kitchen surface.

Experience uses a fixed first search. Evaluation replays the same day with
empty, own, and swapped raw encounter histories. Qwen sees only the current
message list and the assigned history. The combined summary includes all
episodes and naturally silent episodes by partner. Positive paired steps
saved means the own-history condition finished sooner on jointly successful
episodes. Check successes and pair counts alongside the means. Individual
observations, actions, messages, wait steps, skill queues and errors are in
each seed's episodes.jsonl.

### Robot-first cleanup allocation

Run forced actions before the Qwen comparison. Use the same seeds for both
commands. Replace FORCED_DIR with the directory printed by the first launcher.

```bash
lab-run --new --spare --gpus 3 --cpus 24 --mem 110G -- bash scripts/run_cleanup_allocation.sh forced
lab-run --new --spare --gpus 3 --cpus 24 --mem 110G -- bash scripts/run_cleanup_allocation.sh qwen FORCED_DIR
```

Seeds default to 31, 32 and 33. Each dataset contains four experience days and
four held-out evaluation days. The person cleans a first cup while the robot
commits to staging a second cup or collecting a plate. Only staging can trigger
the person's switch to plates. All policies share the same downstream cleanup.
The recorded time starts after setup and includes the opening and both agents'
remaining work. Physical success requires clean cups and all dishes put away.

The forced run measures all four partner/action combinations per evaluation
layout. In summary.json, mean_partner_value_steps compares the best common
opening *for each layout* with choosing separately for each partner. Layouts
with zero gain count. Missing costs are shown explicitly and excluded from
the mean. The Qwen run reuses that dataset, collects two examples of each
opening per partner, then replays none/own/swapped histories on matched
starts. A first-person sighting means the person held the task cup or plate
within three metres in the same semantic room. This is a room-and-distance
observation model. The symbolic backend does not simulate grasps or sightings.

Inspect successes, fastest / decisive, ties and paired mean_steps_saved in
summary.json. A positive own_vs_swapped value favors the matching history.
Per-seed episodes.jsonl includes the decision context, exact history, action,
sightings, trace and errors. Evaluation days are never added to history.

Pass `--parallel` to both cleanup allocation commands to test a sustained
allocation. Use the parallel forced run directory for Qwen. The robot either
supplies two dirty cups or clears two plates. The person starts with a third
cup at the sink. A washing partner can start each supplied cup as soon as it
is delivered. A switching partner takes the plate batch after the first cup
arrives and then washes the supplied cups. If the robot clears plates, the
person fetches and washes cups independently. Both policies use the same goals.
In each layout's summary, concurrent_steps counts post-decision simulation
steps with both agents executing a skill. Waiting for a handoff consumes
elapsed time only while the supplier is working.

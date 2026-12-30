<aside>
🚨

세션은 반드시 `q`로 끕니다. 시작하기 전에 첫 페이지의 **주의사항**을 먼저 읽습니다.

</aside>

## 1. 설치 (최초 1회)

```bash
cd ~/project/<이름>
git clone --recurse-submodules https://github.com/kchyun/robots_realtime_cvlab.git
cd robots_realtime_cvlab
uv sync
```

이것으로 끝입니다. CAN 이름, 카메라, gripper 설정은 아래 파일에 이미 들어 있습니다.

| 파일 | 용도 |
| --- | --- |
| `configs/yam/yam_cameras_cvlab.yaml` | 카메라 확인 (팔은 움직이지 않음) |
| `configs/yam/yam_bimanual_yam_leader_cvlab.yaml` | Teleop |
| `configs/yam/tasks/template.yaml` | 데이터 수집 (LeRobot 데이터셋). Task마다 복사해서 씀 |
| `configs/yam/yam_bimanual_openpi_policy_cvlab.yaml` | Inference (OpenPI) |
| `configs/yam/yam_bimanual_molmoact2_policy_cvlab.yaml` | Inference (MolmoAct2) |
| `scripts/serve_molmoact2.py` | MolmoAct2 policy 서버 |
| `robot_configs/yam/cvlab/*.yaml` | 팔 4대 설정 (CAN 이름, gripper 한계 등) |
| `docs/cvlab.md` | 레포 안 요약 문서 (upstream과 다른 점 포함) |

<aside>
⚠️

이 레포는 하드웨어 없이(가짜 드라이버)만 검증했고, 실제 팔과 카메라로는 아직 실행해 보지 않았습니다 (2026-12-16 기준). 처음 실행할 때는 팔 주변을 비우고, 바로 `q`를 누를 수 있게 준비합니다. LeRobot 녹화, MolmoAct2, `h` 키도 가짜 모터와 실제 카메라로만 확인했습니다 (2026-12-29 기준).

</aside>

MolmoAct2를 쓰려면 LeRobot을 따로 설치합니다. 이 레포의 `.venv`에 있는 LeRobot은 녹화용(0.4.4)이라 MolmoAct2를 실행하지 못합니다.

```bash
mkdir -p ~/project/<이름>/execution && cd ~/project/<이름>/execution
git clone https://github.com/huggingface/lerobot.git
cd lerobot
uv sync --locked --extra molmoact2 --extra training
uv pip install msgpack        # policy 서버(serve_molmoact2.py)에 필요
```

## 2. 시작 전 확인

<aside>
⚠️

- 첫 페이지의 "로봇 사용 현황" 표에 본인 시간이 등록되어 있는지 확인합니다. 없으면 먼저 등록합니다.
- 다른 사람이 로봇을 쓰고 있지 않은지 확인합니다. 세션은 한 번에 하나만 실행할 수 있습니다.
- 로봇 주변에 사람과 물건이 없는지 확인합니다.
- Leader arm을 home 자세에 둡니다. 시작하면 follower가 home 자세로 간 뒤, 5초에 걸쳐 leader 자세를 따라갑니다.
</aside>

누가 쓰고 있는지는 아래로 확인합니다.

```bash
pgrep -af 'rr-session|lerobot'
```

세션은 tmux 안에서 실행합니다. SSH가 끊겨도 세션이 죽지 않습니다. 끝낼 때는 tmux를 닫지 말고 TUI에서 `q`를 누릅니다.

```bash
cd ~/project/<이름>/robots_realtime_cvlab
tmux new -s <이름>_robot        # 다시 붙기: tmux attach -t <이름>_robot
```

## 3. 카메라 확인 (선택)

팔은 움직이지 않습니다. `http://localhost:8080`에서 세 카메라 화면을 봅니다. 확인 후 `q`로 끕니다.

```bash
uv run rr-session configs/yam/yam_cameras_cvlab.yaml
```

## 4. Teleop 세션

```bash
uv run rr-session configs/yam/yam_bimanual_yam_leader_cvlab.yaml \
    --save-root /mnt/hdd1/<이름>/rr_recordings
```

1. 터미널에 TUI가 뜨고 모든 node가 `● live`가 되면 준비된 것입니다.
2. Leader arm의 handle을 잡고 움직이면 follower가 따라옵니다. Trigger를 당기면 gripper가 닫힙니다.
3. 아래 키로 녹화하고 종료합니다.

| 키 | 동작 |
| --- | --- |
| `r` | 녹화 시작 / 정지(저장) |
| `d` | 현재 episode 버리기 |
| `h` | Follower를 영점으로 보내고 일시정지. `space`로 재개 (녹화 중에는 동작하지 않음) |
| `space` | 일시정지 / 재개 (일시정지 중에는 로봇 명령이 멈춤) |
| `q` | 종료 (follower는 영점으로 돌아간 뒤 힘이 풀리고, leader는 그 자리에서 힘이 풀림) |

녹화 결과는 episode마다 폴더 하나로 저장됩니다. `--save-root`를 빼면 repo 안의 `recordings/`에 저장됩니다.

```
<save_root>/<YYYYMMDD>/episode_<HHMMSS>_<id>/
  yam_leader_left.mcap  yam_leader_right.mcap    # leader 명령 (200 Hz)
  yam_left.mcap         yam_right.mcap           # follower joint state (200 Hz)
  camera_top-images-rgb.mp4                      # 카메라별 영상 (top / left / right)
  camera_top-rgb-timestamp.npy                   # 프레임별 시각
  session_meta.json
```

- 브라우저 뷰어는 보기 전용이라, 녹화는 터미널 키로만 합니다.
- Teleop config에는 뷰어가 없습니다. 화면은 3번의 카메라 확인 세션으로 미리 봅니다.
- `rr-replay`는 teleop episode를 열지 못합니다 (policy episode만 지원). Teleop 녹화는 MP4와 MCAP 파일을 직접 확인합니다.

## 5. 데이터 수집 (LeRobot 데이터셋)

Teleop 세션과 같고, 녹화한 episode가 LeRobot v3.0 데이터셋으로도 바로 저장됩니다. 따로 변환하지 않습니다.

**① Task config 만들기** — 템플릿을 복사해서 아래 네 값을 채웁니다.

```bash
cp configs/yam/tasks/template.yaml configs/yam/tasks/<task>.yaml
```

| 값 | 내용 |
| --- | --- |
| `save_root` | 원본 MCAP / MP4 저장 위치 |
| `root` | LeRobot 데이터셋 위치. Task마다 다르게 둡니다. 같은 `root`로 다시 실행하면 이어서 저장됩니다 |
| `repo_id` | 데이터셋 이름 (`<이름>/<task>`). 업로드되지는 않습니다 |
| `task` | 지시문 (영어 문장). 학습과 inference에 그대로 쓰이므로 수집을 시작한 뒤에는 바꾸지 않습니다 |

**② 세션 실행**

```bash
uv run rr-session configs/yam/tasks/<task>.yaml
```

**③ 조작**

1. 시작하면 leader와 follower가 모두 영점으로 움직입니다 (2초). 그동안 handle에서 손을 뗍니다.
2. Handle을 잡고 `r`로 녹화를 시작합니다. 시연이 끝나면 `r`로 저장하거나 `d`로 버립니다.
3. `h`를 누르면 양팔이 영점으로 돌아가 멈춰 있습니다. 이때 물건을 다시 놓습니다.
4. Handle을 잡고 `space`를 누르면 재개됩니다. Follower가 5초에 걸쳐 leader 자세를 따라잡은 뒤 `r`을 누릅니다.
5. 2~4를 반복하고 `q`로 종료합니다.
- 녹화 중에는 `h`가 동작하지 않습니다. `r`이나 `d`를 먼저 누릅니다.
- 녹화 중에는 `space`를 누르지 않습니다. 로봇은 멈추지만 녹화는 계속되어, 로봇이 실행하지 않은 action이 저장됩니다.
- `h`로 움직이는 동안 누른 `space`와 `q`는 이동이 끝난 뒤 실행됩니다.

**④ 저장 확인** — episode 폴더의 `lerobot_recorder_summary.json`을 봅니다.

| 항목 | 정상 값 |
| --- | --- |
| `saved` | `true` |
| `frames_sampled` / `frames_written` | 서로 같음 |
| `encoder_drops` | `{}`. 값이 있으면 영상과 action이 어긋난 episode이므로 학습에서 뺍니다 |
| `clean` | 카메라가 한 프레임만 건너뛰어도 `false`가 됩니다. 위 세 항목이 정상이고 `max_gap_s`가 0.07 이하면 그대로 씁니다 |
- State와 action은 14차원입니다 (왼팔 관절 6 + gripper, 오른팔 관절 6 + gripper).
- 카메라는 `top`, `wrist_left`, `wrist_right`이고 854×480, 30 fps입니다.

## 6. Fine-tuning (MolmoAct2)

수집한 데이터셋으로 `allenai/MolmoAct2-BimanualYAM`을 학습합니다. 이 PC의 RTX 3090(24 GB)에서는 batch 1도 메모리가 부족하므로, 학습은 **별도의 GPU 서버**에서 합니다.

**① 데이터셋 옮기기** — 학습 서버에도 1번의 LeRobot을 설치합니다.

```bash
# 이 PC에서
rsync -a /mnt/hdd1/<이름>/lerobot_datasets/<task>/ <학습 서버>:<데이터셋 경로>/
```

**② 학습 실행**

```bash
# 학습 서버의 lerobot 폴더에서
uv run accelerate launch --num_processes=<GPU 수> --mixed_precision=bf16 \
  -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=<이름>/<task> \
  --dataset.root=<데이터셋 경로> \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true \
  --policy.type=molmoact2 \
  --policy.checkpoint_path=allenai/MolmoAct2-BimanualYAM \
  --policy.norm_tag=yam_dual_molmoact2 \
  --policy.setup_type="bimanual yam robotic arms in molmoact2" \
  --policy.control_mode="absolute joint pose" \
  --policy.image_keys='["observation.images.top","observation.images.wrist_left","observation.images.wrist_right"]' \
  --policy.gradient_checkpointing=true \
  --policy.push_to_hub=false \
  --policy.scheduler_decay_steps=50000 \
  --steps=50000 --save_freq=10000 --batch_size=8 \
  --output_dir=outputs/<task>
```

- 기존 `put_fruits` 학습(4 GPU, LoRA)과 같은 설정이고, step 수와 저장 주기만 다릅니다.
- `--batch_size`는 GPU 한 장 기준입니다. 시연이 200개 미만이면 전체 batch(GPU 수 × `batch_size`)를 16~32로 둡니다.
- `--steps`를 바꾸면 `--policy.scheduler_decay_steps`도 같은 값으로 바꿉니다.
- 특정 episode를 빼려면 `--dataset.exclude_episodes='[3, 7]'`을 추가합니다.

**③ Checkpoint 가져오기** — `pretrained_model` 폴더만 있으면 됩니다 (약 13 GB).

```bash
# 이 PC에서
rsync -a <학습 서버>:<lerobot 경로>/outputs/<task>/checkpoints/050000/pretrained_model/ \
    ~/project/<이름>/finetuned/<task>-50000/
```

## 7. Inference 세션 (policy 실행)

Policy는 별도의 **policy 서버**(GPU)에서 돌고, rr-session이 websocket으로 action을 받아 로봇을 움직입니다.

| Config | Policy 서버 |
| --- | --- |
| `configs/yam/yam_bimanual_openpi_policy_cvlab.yaml` | OpenPI (π0 계열) |
| `configs/yam/yam_bimanual_molmoact2_policy_cvlab.yaml` | MolmoAct2 (`scripts/serve_molmoact2.py`) |

**① Config 확인** — 그대로 써도 되지만, checkpoint에 따라 아래 값이 맞는지 확인합니다.

- `image_topics`의 key(`top_camera`, `left_camera`, `right_camera`)가 학습한 checkpoint가 기대하는 이름과 같아야 합니다.
- OpenPI는 카메라 이미지가 224×224 center crop으로 들어갑니다 (`publish_resize`). 학습 설정과 다르면 맞춥니다.
- `agent_kwargs`의 `ip` / `port`는 policy 서버 주소입니다. 기본값은 `127.0.0.1` / `8012`입니다.
- MolmoAct2는 `prompt`를 학습 데이터셋의 `task` 문장과 똑같이 맞춥니다. 카메라 이름과 이미지 크기는 바꾸지 않아도 됩니다.
- MolmoAct2 config는 관절 명령 속도를 17°/s, 실측 위치와의 명령 차이를 8.5°로 제한합니다. RTC는 남은 명령 중 최대 20개를 참조하며 버퍼가 비면 새 명령을 기다립니다.

**② Policy 서버 실행** (터미널 1)

MolmoAct2는 이 레포 폴더에서 LeRobot의 python으로 실행합니다. `Ready: ws://127.0.0.1:8012`가 나오면 준비된 것이고, 끌 때는 `Ctrl-C`를 누릅니다.

```bash
~/project/<이름>/execution/lerobot/.venv/bin/python scripts/serve_molmoact2.py \
    --num-steps 10 --checkpoint ~/project/<이름>/finetuned/<task>-50000
```

- `--checkpoint`를 빼면 fine-tuning 전의 기본 모델(`allenai/MolmoAct2-BimanualYAM`)로 실행합니다.

다른 policy는 해당 repo의 방법대로 실행합니다. 아래는 OpenPI 예시이고, 정확한 옵션은 해당 repo의 README를 따릅니다.

```bash
# openpi repo에서
uv run scripts/serve_policy.py --port 8012 policy:checkpoint \
  --policy.config=<config 이름> --policy.dir=<checkpoint 경로>

# 서버가 떴는지 확인 (8012가 보이면 준비됨)
ss -ltn | grep 8012
```

- 이 서버에는 아직 openpi가 설치되어 있지 않습니다 (2026-12-21 기준). 지금 이 장비에서 쓰는 LeRobot policy 서버(`lerobot_bridge`)는 개인 fork 전용이라 이 레포에는 들어 있지 않습니다.

**③ 세션 실행** (터미널 2) — 서버가 먼저 떠 있어야 합니다.

```bash
uv run rr-session configs/yam/yam_bimanual_openpi_policy_cvlab.yaml \
    --save-root /mnt/hdd1/<이름>/rr_recordings/<policy 이름>
```

MolmoAct2는 config만 `configs/yam/yam_bimanual_molmoact2_policy_cvlab.yaml`로 바꿔서 실행합니다.

**④ 조작**

1. 세션은 **일시정지 상태로 시작**합니다. 팔이 시작 자세로 이동한 뒤 기다립니다.
2. `space`를 누르면 policy가 로봇을 제어하기 시작하고, 녹화도 같이 시작됩니다.
3. `space`를 다시 누르면 로봇 명령이 멈춥니다 (녹화는 계속됩니다). 이상하게 움직이면 바로 누릅니다.
4. `r`로 episode를 저장하거나 `d`로 버립니다. 240초가 지나면 자동으로 저장되고 일시정지합니다.
5. 다시 시도하려면 저장하거나 버린 뒤 `h`로 팔을 영점에 보내고, 물건을 정리한 다음 `space`를 누릅니다.
6. `q`로 종료합니다. 다른 방법으로 끄지 않습니다 (아래 "종료 방식별 동작" 참고).
- 저장 위치는 `<save-root>/<날짜>/episode_*/`입니다. `--save-root`를 빼면 repo 안의 `recordings/{policy_name}`에 저장되는데, 서버가 policy 이름을 알려주지 않으면 폴더 이름이 글자 그대로 `{policy_name}`이 됩니다.
- `http://localhost:8080` 뷰어에서 policy 입력 이미지와 예측 action 경로를 볼 수 있습니다.
- 녹화한 policy episode는 `uv run rr-replay <episode 폴더>`로 다시 볼 수 있습니다 (`http://localhost:8080`).

## 8. 종료 방식별 동작

| 종료 방식 | 팔 동작 |
| --- | --- |
| `q` (정상) | Follower가 2초 동안 영점(home 자세)으로 돌아간 뒤 힘이 풀립니다. Leader는 그 자리에서 힘이 풀립니다 |
| `Ctrl-C` | Follower는 영점으로 돌아갑니다. 그래도 `q`를 씁니다 |
| `h` 이동 중 `Ctrl-C` | Follower는 바로 영점으로 돌아가고, leader는 영점까지 마저 움직인 뒤 힘이 풀립니다 |
| 터미널·tmux 닫기, SSH 끊김 | 영점 복귀 없이 **바로 힘이 풀립니다** |
| `kill <PID>` | 약 3초 동안 계속 움직인 뒤, 영점 복귀 없이 **힘이 풀립니다** |
| `kill -9 <PID>` | TUI만 죽고 **로봇은 계속 움직입니다**. `pgrep -af rr-session`으로 남은 프로세스를 찾아 종료해야 하고, 그때 힘이 풀립니다 |
- `q`를 누르기 전에 leader arm을 내려놓거나 손으로 잡습니다.
- Config의 `shutdown_duration_s`(2초)를 늘리지 않습니다. `q` 후 3초가 지나면 node가 강제 종료되므로, 2.5초 이상이면 영점에 닿기 전에 힘이 풀립니다.
- 위 표는 하드웨어 없이(가짜 드라이버) 확인한 결과입니다. 힘이 풀리는 것은 모터의 기본 timeout(명령이 0.4초 끊기면 damping 모드) 동작입니다.

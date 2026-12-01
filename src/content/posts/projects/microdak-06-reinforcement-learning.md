---
title: "[MicroDak 만들기 6] 강화학습으로 걷게 만들기"
date: 2026-12-01T10:00:00+09:00
category: robotics-project
description: "원본 MicroDuck 학습 코드에 우리 로봇 모델을 끼워 Colab T4에서 PPO로 보행 정책을 학습하고, 며칠 동안 떨기만 하던 실패를 진단해 걷게 만든 뒤 행동을 늘리고 ONNX로 내보내기까지"
tags:
  - "MicroDak"
  - "reinforcement-learning"
  - "mujoco"
  - "ppo"
  - "robotics"
---

> **MicroDak 만들기** 연재 · [0 개요](/posts/microdak-build-log/) · [1 준비](/posts/microdak-01-prep/) · [2 설계·출력](/posts/microdak-02-design-print/) · [3 전장](/posts/microdak-03-electronics/) · [4 조립](/posts/microdak-04-assembly/) · [5 모터 설정](/posts/microdak-05-motor-setup/) · **6 강화학습** · [7 첫 통전](/posts/microdak-07-first-power/)

걷는 동작은 직접 짜지 않았다. MuJoCo 시뮬레이터 안에서 PPO 강화학습으로 정책(신경망)을 학습시켰다. 학습 한 번은 Colab T4에서 8시간 남짓이면 끝난다. 오래 걸린 건 그 앞이다. 며칠 동안 로봇은 걷지 않고 떨면서 미끄러지기만 했다.

이 편의 결과는 모두 시뮬레이션이다. 학습한 정책을 실물 로봇에 올리는 건 아직 하지 않았다.

**이번 편에서 할 일**
- 원본 학습 코드(microduck_rl)를 커밋 고정으로 Colab에 설치한다
- 우리 로봇 모델(MJCF)과 모터 모델을 원본 환경에 끼운다
- 학습을 셀과 분리해 띄우고, 끊겨도 이어 갈 수 있게 체크포인트를 받는다
- 저장한 정책을 따로 걷게 해서 숫자로 잰다
- 실패 원인을 진단해 제한·참고 동작·보상을 고치고 다시 학습한다
- 정책을 ONNX로 받아 실물 실행에 필요한 규칙을 정리한다

**준비물**

| 항목 | 내용 |
|---|---|
| Google Colab | Pro 계정, T4 GPU 런타임 |
| PC | 코드 묶기·올리기·내려받기용. 시뮬레이션 계산은 하지 않는다 |
| 원본 학습 코드 | [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (커밋 고정) |
| 우리 로봇 모델 | MuJoCo 모델(MJCF): 관절·질량·발 충돌 형상, 몸통 IMU 위치 |
| 시간 | 걷기 학습 1회 약 8시간 + 평가·내려받기 |

## 1. 개념 정리 — 무엇을 학습하나

| 용어 | 뜻 | MicroDak 값 |
|---|---|---|
| 정책 | 관측을 받아 관절 목표 각을 내는 신경망 | 50 Hz, 관측 65칸 → 관절 14개 목표 각 |
| PPO | 경험을 모아 정책을 조금씩 고치는 강화학습 알고리즘 | 반복 1회 = 로봇 2,048대 × 24스텝 |
| 병렬 환경 | GPU 한 장 안에서 동시에 굴리는 로봇 수 | 2,048 |
| 참고 동작 | 걸음의 박자와 시작 자세를 알려 주는 표 | RL 없이 찾은 1.64 Hz 걸음 |
| 보상 | 매 스텝 매기는 점수. 정책은 이 합이 커지는 쪽으로 바뀐다 | 서 있으면 0점, 박자 맞춰 한 발씩 들면 + |
| 탐색 잡음 | 새 동작을 시도하려고 행동에 섞는 무작위 값 | 표준편차 0.05 rad |

정책은 1초에 50번 돈다. 자이로, 중력 방향, 관절 각도와 속도, 직전 행동, 명령, 걸음 박자 같은 숫자 65개를 넣으면 관절 14개(다리 10, 목·머리 4)의 목표 각이 나온다. 출력은 기준 선 자세에 더하는 값이고, 관절별 범위로 잘라 서보로 보낸다. 부리 서보는 정책에 들어가지 않는다.

학습 한 바퀴는 이렇다. 로봇 2,048대가 신경망 하나를 같이 쓰면서 0.48초씩 움직인다(2,048 × 24스텝, 약 5만 개 경험). 움직일 때마다 보상을 매기고, 모은 경험으로 PPO가 신경망을 고친다. 이걸 3,000번 반복하는 데 T4에서 8시간쯤 걸렸다.

참고 동작은 정책 대신 로봇을 움직이지 않는다. 일부 로봇을 걷는 도중의 자세에서 출발시키고, "지금 어느 발을 들 차례인지" 박자를 정하는 데만 쓴다.

## 2. 환경 준비

### 2-1. 원본 코드와 버전 고정

원본 학습 코드는 Pollen Robotics의 microduck_rl이다. mjlab 라이브러리(GPU용 MuJoCo Warp를 쓰는 학습 프레임워크) 위에 MicroDuck 환경 설정이 올라가 있다. 원본 코드는 고치지 않고, 커밋을 고정해서 받는다.

| 시기 | 커밋 |
|---|---|
| 첫 시도(v2) | `3750776` |
| v5 이후, 최종 v7 | `cfe1c2adcceb55f6b6e369c888b31c6873175c55` |

두 커밋은 설정이 다를 수 있다. 이 글의 코드와 수치는 모두 `cfe1c2a` 기준이다. 버전은 원본의 `uv.lock`이 정하고, 따로 넣은 건 gymnasium 하나다.

```
python 3.12, torch 2.9.1, mujoco 3.10.0, mujoco-warp 3.8.1, mjlab 1.3.0,
warp-lang 1.12.0, rsl-rl-lib 5.0.1, onnxruntime 1.24.4, gymnasium 1.2.3
```

### 2-2. Colab 설정

Colab Pro 계정에서 런타임 유형을 **T4 GPU**로 고른다. 메모리 12 GB, CPU 2개짜리 VM이 잡힌다. L4나 A100도 고를 수 있었지만 끝까지 T4로 했다. GPU는 Tesla T4(15 GiB, CUDA 12.9)다.

병렬 환경 수는 T4에서 직접 재고 정했다.

| 병렬 환경 | 처리량 (전이/초) |
|---|---|
| 1,024 | 6,079 |
| 2,048 | 8,064 |
| 4,096 | 8,583 |

4,096개는 2,048개보다 6% 빠를 뿐이라 2,048개를 기본으로 했다. 반복 1회는 약 10초다. 원본 규모(4,096개 × 3,750회)를 T4로 돌리면 18~20시간이라 Colab 세션 하나로는 모자란다.

11월 10일부터는 PC에서 시뮬레이션을 돌리지 않았다. 학습은 물론이고 평가와 재생 파일 만들기도 Colab에서 했고, PC는 파일을 묶어 올리고 결과를 받는 데만 썼다.

### 2-3. 설치

새 VM이 잡힐 때마다 설치부터 한다. 셀 원문은 남아 있지 않아 기록된 명령을 순서대로 옮긴다.

```bash
nvidia-smi
git clone https://github.com/pollen-robotics/microduck_rl.git /content/microdak/upstream
git -C /content/microdak/upstream checkout cfe1c2adcceb55f6b6e369c888b31c6873175c55
pip install -q uv
# setup_env.sh: UV_PROJECT_ENVIRONMENT=/content/microdak-v5-venv MUJOCO_GL=egl 로 setsid nohup 실행
uv sync --project /content/microdak/upstream --locked --python 3.12 && uv pip install --python /content/microdak-v5-venv/bin/python gymnasium==1.2.3
```

설치는 `setsid nohup`으로 셀과 분리해 돌리고, 로그(`/content/microdak/setup_env.log`)에 `SETUP_DONE_OK`가 찍힐 때까지 기다린다. 전체 3~5분이고 그중 의존성 설치가 1.5~2.2분이다. 끝나면 `torch.cuda.is_available()`이 참인지, mujoco 3.10.0·mjlab 1.3.0·torch 2.9.1이 잡혔는지 assert로 확인한다. GPU로 처음 학습을 띄우면 Warp 커널 컴파일에 1~2분이 더 걸린다. 두 번째부터는 캐시를 쓴다.

### 2-4. 우리 코드 올리기

우리 환경 코드와 로봇 모델은 PC에서 zip으로 묶어 올린다. 묶을 때 파일마다 sha256을 적은 목록(manifest)을 zip 안에 같이 넣는다.

```bash
python tools/build_bundle.py core   # 원본 위에 얹는 공통 코드와 로봇 모델
python tools/build_bundle.py v7     # 이번 레시피(v7) 코드
```

`build_bundle.py`(87줄)는 상대 경로가 ASCII인지 검사하고(`assert rel.isascii()`), 경로별 해시를 `R_<묶음>_manifest.json`으로 넣는다. ASCII 검사는 PC의 Windows MuJoCo가 한글 폴더 경로에서 모델을 못 열었던 일 때문에 넣었다.

올리는 건 Colab 왼쪽 **Files 패널의 업로드 버튼**을 썼다(파일 10 MB 이하). 파일은 `/content`에 들어가고, "런타임이 끝나면 파일이 삭제된다"는 경고 창을 닫아야 다음 셀이 돈다. 풀 때는 manifest의 해시를 하나씩 확인한다. 프로젝트 노트에 정리해 둔 확인 셀의 핵심이다.

```python
    with zipfile.ZipFile("/content/"+name) as z:
        man = json.loads(z.read(name.replace(".zip", "_manifest.json")))
        for rel, digest in man.items():
            p = pathlib.PurePosixPath(rel); assert not p.is_absolute() and ".." not in p.parts
            b = z.read(rel); assert hashlib.sha256(b).hexdigest() == digest, rel
            t = root.joinpath(*p.parts); t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(b)
```

v7에서는 이렇게 `/content/microdak` 아래에 풀었다. 그다음 셀 도우미를 불러 단위 시험을 돌린다. 묶음을 다시 풀었으면 `importlib.reload(ct)`를 해야 새 코드가 잡힌다.

```python
sys.path.insert(0,'/content/microdak/environment_v7'); import colab_tools as ct; ct.tests('test_R')
```
### 2-5. 우리 로봇 모델과 모터 모델 끼우기

원본 코드는 그대로 두고, 원본의 환경 설정 함수를 불러온 뒤 **로봇 엔티티와 액추에이터만 갈아 끼운다.** 아래는 첫 시도 때 파일(214줄)의 핵심이다. 액추에이터 클래스 이름만 일반 명칭으로 바꿔 적었다.

```python
def get_spec():
    spec = mujoco.MjSpec.from_file(str(HERE / "model/robot.xml"))
    spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    ...   # imu_accel(가속도), root_angmom(trunk_base 각운동량)도 같은 방식
    return spec


def make_cfg(num_envs=256, seed=724820, play=False):
    cfg = make_microduck_velocity_env_cfg(play=False, rough=False)
    ...
    cfg.scene.entities["robot"] = EntityCfg(
        spec_fn=get_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0., 0., CONTRACT["standing_root_z_m"]),
            joint_pos=dict(zip(CONTRACT["policy_joint_names"], CONTRACT["reference_joint_rad"])),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(SimMotorActuatorCfg(      # 설계 당시 시뮬 모터 모델
                target_names_expr=tuple(CONTRACT["policy_joint_names"]), stiffness=5., damping=.08,
                effort_limit=3.7 * KGCM_TO_NM, randomize=not play,
                delay_min_lag=1 if not play else 3,
                delay_max_lag=6 if not play else 3,
                delay_update_period=100,
                armature=5e-6, frictionloss=.002, viscous_damping=.002,
            ),), soft_joint_pos_limit_factor=.9),
    )
    # Remove XL330/BAM-specific hooks rather than silently executing no-op DR.
    cfg.events.pop("expand_bam_friction_fields", None)
    cfg.events.pop("randomize_joint_friction", None)
    cfg.events.pop("randomize_motor_gains", None)
```

우리 MJCF를 읽어 몸통 `imu` 사이트에 센서를 원본 환경이 읽는 이름으로 붙이고, 기준 선 자세에서 출발시킨다. 원본은 XL330을 실측해 맞춘 모터 모델(BAM)을 쓰는데, 우리는 설계 당시 쓰던 시뮬 모터 모델을 직접 만들어 넣고 BAM 전용 무작위화 이벤트는 뺐다.

뒤의 v5·v7에서는 학습용 형상 파일만 바꿨다. 이때는 `cfg.scene.entities["robot"].spec_fn = training_spec` 한 줄이면 된다.

시뮬 모터 모델은 이렇게 잡았다.
- **토크 상한:** 연속 정격 토크 0.36 N·m(3.7 kg·cm). 스톨 토크가 아니라 정격으로 잡았고, 끝까지 이 조건을 바꾸지 않았다. 실물 측정은 하지 않았다.
- **토크–속도 곡선과 전압 처짐:** 배터리 전압 6.4~8.2 V, 버스 저항 0.02~0.12 Ω에서 무작위로 뽑는다.
- **게인·지연:** Kp 5 N·m/rad, Kd 0.08, 제어 지연 1~6 물리 스텝. 힘 0.85~1.0배, 속도 0.9~1.1배, 강성·감쇠 0.8~1.2배도 무작위.

모터 모델의 계산 끝부분이다.

```python
        demand = self.stiffness * (target - cmd.pos) - self.damping * cmd.vel
        upper = torch.minimum(rated, (stall * (1 - cmd.vel / no_load)).clamp(min=0))
        lower = -torch.minimum(rated, (stall * (1 + cmd.vel / no_load)).clamp(min=0))
        effort = torch.maximum(lower, torch.minimum(upper, demand))
        self.previous_torque = effort
        return cmd.pos + (effort + self.cfg.damping * cmd.vel) / self.cfg.stiffness
```

마지막 줄이 요령이다. 계산한 토크를 "같은 순토크를 내는 위치 목표"로 바꿔 MuJoCo 위치 액추에이터에 넣는다. 작은 관성에 감쇠를 직접 넣었더니 2 ms 스텝에서 불안정했다. 이렇게 하면 implicitfast 적분기의 안정성을 그대로 쓸 수 있다.

> XL330으로 처음부터 학습한다면 이 액추에이터 교체는 필요 없다. 원본 설정이 XL330 모델(BAM)을 쓰므로 로봇 엔티티(`spec_fn`)만 바꾸면 된다. 우리는 그 조합으로 학습해 보지는 않았고, 학습한 정책을 XL330 모델에 넣어 비교만 했다(8장).

최종(v7)은 물리 스텝 1 ms(첫 시도는 2 ms) × 20 = 50 Hz 제어, 제어 지연 6 ms, 에피소드 20초다. 관절 순서와 기준 자세는 다음과 같다.

```
# 정책 관절 순서
0 L hip_yaw, 1 L hip_roll, 2 L hip_pitch, 3 L knee, 4 L ankle,
5 neck_pitch, 6 head_pitch, 7 head_yaw, 8 head_roll, 9..13 right leg in the same order.
# 기준 선 자세 (rad)
[0.0, 0.0, -0.2, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, -0.2]
```

허벅지를 앞으로 내미는 방향은 왼다리 hip_pitch가 −, 오른다리가 +다.

## 3. 학습 실행

### 3-1. 학습을 셀과 분리해 띄우기

학습 프로세스는 노트북 커널과 분리해 띄운다. `nohup setsid`로 띄우면 셀을 중단(Ctrl+M I)해도 학습은 계속된다. 처음 맡겨 둔 학습은 커널의 자식 프로세스로 돌아서, 커널을 리셋하면 같이 죽었다.

이를 위해 셀 도우미 `colab_tools.py`(183줄, 표준 라이브러리만 씀)를 만들었다. 핵심은 `launch`다.

```python
def launch(run, *flags, script="train_R.py"):
    (ROOT / "runs").mkdir(exist_ok=True)
    assert not os.path.exists(f"/content/{run}.pid") or not _alive(run), "already running"
    out = ROOT / "runs" / run
    log = f"/content/{run}.driver.log"
    command = (f"cd {V7} && nohup setsid {PY} -u {script} --out {out} {' '.join(flags)} "
               f">> {log} 2>&1 < /dev/null & echo $! > /content/{run}.pid")
    subprocess.run(command, shell=True, check=True, env=ENV)
```

나머지 도우미는 셋이다. `watch`는 2분마다 상태를 찍으며 셀을 바쁘게 유지하고(유휴 끊김 방지, 셀을 멈춰도 학습은 안 멈춤), `control`은 `runs/<run>/control.json`을 써서 재시작 없이 가중치·단계·정지를 바꾸고, `package`는 N회째 체크포인트를 sha256 16자리가 붙은 zip으로 묶는다. 실제로 쓴 셀은 이 정도다.

```python
ct.tests('test_R')
ct.launch('v7_R_20261110T0650Z_train')                     # 기본: 2048 env, 최대 3000회
ct.watch('v7_R_20261110T0650Z_train')
ct.control(RUN, weights={'heading_hold': 4.0})             # 학습 중 가중치 바꾸기
ct.control(RUN, stop=True)                                 # 그 회차 내보내고 마지막 평가 후 종료
ct.package(RUN, [750])
```

### 3-2. 학습 스크립트 인자

학습 스크립트 `train_R.py`는 566줄이다. 인자만 정리한다.

| 인자 | 기본값 | 뜻 |
|---|---|---|
| `--out` | (필수) | 실행 폴더. 이름이 `v7_R_`로 시작해야 함 |
| `--envs` | 2048 | 병렬 환경 수 |
| `--max-iterations` | 3000 | 이 회차까지 학습 |
| `--export-every` | 50 | 체크포인트 저장 간격 |
| `--audit-every` / `--audit-seconds` | 100 / 20 | CPU 평가 간격과 길이 |
| `--stage` | 1 | 명령 단계(속도 범위·명령 종류) |
| `--smoke` | — | 64환경 × 4회 예행 |
| `--resume` | — | 같은 실행 폴더에서 이어 학습 |
| `--init-from <.pt>` | — | 다른 실행의 체크포인트로 새 실행 시작 |
| `--auto-stage` | — | 명령 속도의 85% 이상을 30회 연속 내면 다음 단계 |
| `--expand-obs` / `--retune-commands` | — | 관측·명령 칸을 늘릴 때 쓰는 보정(6장) |

### 3-3. PPO 설정

| 항목 | 원본 MicroDuck | MicroDak v7 |
|---|---|---|
| 병렬 환경 × 스텝 | 4,096 × 24 | 2,048 × 24 |
| 초기 탐색 표준편차 | 1.0 | 0.05 rad (매 갱신 뒤 0.03~0.12로 clamp) |
| 학습률 | 1e-3, adaptive | 3e-4, adaptive |
| 엔트로피 계수 | 0.01 | 0.005 |
| 신경망 | MLP 512-256-128, ELU | 같은 3층 ELU (크기는 ONNX 구조로 본 추정) |
| 학습 길이 | 3,750회(배포 정책) | 3,000회 |
| 명령 재추출 | — | 5~10초마다 |

처음부터 학습할 때는 actor 마지막 층을 0으로 초기화한다(`nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)`). 그러면 학습 첫 순간의 출력이 0, 즉 선 자세 그대로다. 탐색 표준편차는 매 갱신 뒤 `actor.distribution.std_param.clamp_(*STD_RANGE)`로 자른다. `STD_RANGE`는 첫 학습 때 `(.02, .12)`였고, 지금 파일은 `(.03, .12)`다. 시드는 20261110이다.

### 3-4. 걸리는 시간

걷기 3,000회는 반복 1회 9~10초, 100회에 약 16분으로 8시간 10분 걸렸다. 자세·넘어짐 복구 700회는 반복 1회 9.7~10.9초로 약 1시간 50분이었다.

### 3-5. 체크포인트 저장과 받기

50회마다 정책을 저장한다. `checkpoints/policy_NNNNNN.{pt,onnx,controller.json,state.json}` 4개가 생긴다. `.pt`는 약 4.9 MB(critic·optimizer 포함), `.onnx`는 약 0.2 MB다. `.state.json`을 맨 마지막에 쓰기 때문에, 이어 학습은 해시가 맞는 가장 최근 것만 고른다.

PC로 받는 순서는 이렇다.
1. `ct.package(RUN, [N])`으로 `/content/<run>_<N>_<sha16>.zip`(5~6 MB)을 만든다.
2. **별도 셀에서** `files.download("/content/<run>_<N>_<sha16>.zip")`을 실행한다. 파일 하나당 셀 하나.
3. PC의 다운로드 폴더에 도착하면 해시 앞 16자리를 파일 이름과 맞춰 본다.

```bash
sha256sum v7_R_20261110T0650Z_train_000750_baa0ca7d61cf9411.zip | cut -c1-16
```

Google Drive 마운트는 이 프로젝트에서 한 번도 쓰지 않았다. 매번 이렇게 받았다.

> ⚠️ **시행착오 — `files.download()`가 안 받아진다**
> - **증상:** 다운로드 셀을 실행했는데 PC에 파일이 오지 않았다. 두 번째 파일은 아예 막혔다.
> - **원인:** `watch` 셀의 `clear_output`이 진행 중인 다운로드를 취소했다. 또 Chrome은 같은 페이지의 두 번째 자동 다운로드를 막는다.
> - **해결:** 다운로드는 감시 셀과 따로, 파일 하나당 셀 하나로 했다. 막히면 탭을 새로 고쳤다(런타임은 유지된다). 24 MB짜리 재생 HTML은 도착까지 30~70초 걸려서, 도착을 확인한 뒤 다음 셀로 넘어갔다.
> - **교훈:** 받기는 한 번에 하나씩, 도착과 해시를 확인하고 다음으로.

### 3-6. 이어 학습: `--resume`과 `--init-from`

`--resume`은 같은 실행이 죽었을 때 쓴다. 같은 실행 폴더에서 actor·critic·optimizer·정규화·회차·단계를 전부 복원해 잇는다. `--init-from <.pt>`는 다른 실행의 체크포인트로 새 실행 폴더에서 새 실험을 시작할 때 쓴다. 정책과 회차 번호를 가져오고, 단계는 새로 지정한다. 예를 들어 넘어짐 복구 정책은 200회째 체크포인트에서 이렇게 새 실행을 띄웠다.

```python
ct.launch('v7_G_<UTC>_getup2','--stage','23','--max-iterations','400','--init-from','/content/microdak/runs/v7_G_20261112T1530Z_getup/checkpoints/policy_000200.pt',script='train_G.py')
```

> ⚠️ **시행착오 — "GPU가 있는 백엔드를 사용할 수 없습니다"**
> - **증상:** 첫 본 학습이 931회째에서 끊겼고, 다시 연결하려니 이 문구가 떴다.
> - **원인:** 처음엔 컴퓨팅 단위가 바닥난 줄 알았다. 확인해 보니 단위는 그대로 남아 있었고, 일시적인 GPU 배정 실패였다.
> - **해결:** 다시 연결하니 새 T4가 잡혔다. 설치 → 코드 묶음과 PC에 받아 둔 750회 체크포인트 올리기 → 750회부터 `--resume`. 잃은 건 750~931회, 약 30분이다.
> - **교훈:** 좋은 회차는 끝나는 즉시 PC로 받아 둘 것. 안 받아 놨으면 처음부터였다.

> ⚠️ **시행착오 — 런타임이 사라져 결과가 통째로 없어짐**
> - **증상:** 밤새 돌린 4,550~5,000회 결과가 아침에 없었다. 다른 날에는 "런타임 연결이 끊어짐(활동 없음 또는 최대 한도)"과 함께 학습 중이던 실행이 사라졌다.
> - **원인:** 런타임이 회수되면 `/content`의 실행 폴더·체크포인트·가상환경이 통째로 지워진다. 정기 점검과 내려받기 예약은 세션 안에서만 살아 있어서 같이 사라졌다.
> - **해결:** 점검할 때마다 그 자리에서 바로 내려받는 방식으로 바꿨다.
> - **교훈:** 예약에 기대지 말고, 받을 수 있을 때 받을 것.

Colab에서 학습을 돌리며 지킨 것들이다.
- `watch` 셀로 세션을 바쁘게 유지하고, PC 절전을 끄고, Colab 탭을 닫지 않는다.
- 셀을 중단(Ctrl+M I)한 직후 실행 버튼을 누르면 "중단"으로 먹혀 셀이 "실행 중"으로 굳을 수 있다. 그럴 땐 같은 노트북을 새 탭으로 연다.
- 학습이 끝나면 "런타임 연결 해제 및 삭제"로 컴퓨팅 단위를 아낀다.
- 학습 중에는 VM의 코드를 고치지 않는다. 평가기가 레시피 이름과 소스 해시를 확인해서 assert로 멈춘다. 도는 중에 바꿀 건 `control.json`의 가중치뿐이고, 코드를 바꿀 땐 멈춘 뒤 `--resume`으로 잇는다.
- `--resume`이 회차를 0부터 다시 세던 버그가 있었다(`completed = int(resume[1]["iteration"])`로 고침). 이어 학습은 `--smoke` 예행으로 회차·단계 복원까지 먼저 확인한다.

## 4. 평가 — 보상 그래프 말고 직접 세라

보상 곡선은 오르는데 발은 한 번도 안 든 학습이 여러 번 있었다. 그래서 저장한 정책(ONNX)을 학습과 따로 CPU MuJoCo에서 20초씩 걷게 하고, **발을 몇 번 들었는지, 몇 cm 갔는지**를 센다.

### 4-1. 학습 중 자동 평가

100회마다 CPU 평가 프로세스를 `CUDA_VISIBLE_DEVICES=""`로 따로, 한 번에 하나씩 띄운다. GPU 학습은 멈추지 않는다. 처음 맡겨 두었던 학습은 평가를 학습 프로세스 안에서 돌려서, 그동안 GPU가 2~3분씩 놀았다. 결과는 `runs/<run>/audit_<회차>.json`과 누적 `audit_history.json`에 쌓인다.

| 평가 경우 | 길이 |
|---|---|
| 정지 명령, 전진 10·20·30 cm/s | 20초 × 시드 2개 |
| 왼쪽·오른쪽 회전, 후진 15 cm/s, 왼쪽 옆걸음 10 cm/s | 12초 × 시드 1개 |

### 4-2. 평가 스크립트

평가 스크립트 `evaluate_R.py`(307줄)는 학습과 같은 모터 모델, 1 ms 물리, 6 ms 지연, 같은 관측을 CPU MuJoCo에 넣고 ONNX를 onnxruntime으로 돌린다.

```
--policy <onnx> --out <json> --seconds 20 --seeds 93100,93101 --speeds 0.10,0.20,0.30
--extra "turn_left:0,0,0.5;..." --extra-seconds 12 --baseline
```

핵심 루프는 짧다.

```python
    while p.data.time < seconds - 1e-9:
        obs = p.observation(command)
        action = (np.zeros(14) if name == "zero_action_baseline" else
                  session.run(None, {session.get_inputs()[0].name: obs[None]})[0][0])
        state, detail = p.step(action)
```

재는 것은 전진 거리, 옆으로 벗어난 거리, 방향, 8 mm 이상 발 들림(좌/우)과 교대율, 보폭, 허벅지 전방각, 관절별 토크 포화, 머리 움직임이다. 처음 2초(명령이 서서히 오르는 구간)는 빼고 잰다. 거리 합격 기준은 다음과 같다.

```python
TARGET_FORWARD_M = .30
MAX_CROSS_M = .06
distance_ok = (vx > 0 and seconds >= 20 and completed and after_ramp >= TARGET_FORWARD_M
               and np.max(abs(cross)) <= MAX_CROSS_M and min(landings) >= 3)
```

### 4-3. 재생 HTML과 GIF

숫자만으로는 이상한 걸음을 놓친다. 그래서 정책을 CPU에서 돌린 기록을 3D 재생 HTML로 만든다. 이동 13종을 한 번에 기록하는 셀이다(약 5분).

```python
subprocess.run([ct.PY, 'make_replay.py', '--policy', '…/checkpoints/policy_00NNNN.onnx',
  '--out', '/content/MicroDak_Rwalk4_00NNNN_replay.html', '--seconds', '20', '--speeds', '0.10,0.20,0.30',
  '--extra', 'turn_left:0,0,0.5;turn_right:0,0,-0.5;turn_left_max:0,0,1.0;turn_right_max:0,0,-1.0;backward:-0.15,0,0;backward_max:-0.20,0,0;strafe_left:0,0.10,0;strafe_right:0,-0.10,0;strafe_left_max:0,0.15,0;strafe_right_max:0,-0.15,0'],
  cwd=str(ct.V7), env=dict(ct.ENV, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
```

결과 HTML 한 파일에 three.js 재생기와 25 Hz 몸체 기록이 들어 있다(20 MB 안팎). 처음엔 cdnjs의 three.js r147이 뜨지 않아서 `https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js`로 바꿨다. 파일을 직접 열 때는 인터넷이 필요하다.

GIF는 명령줄 렌더러가 아니라 브라우저에서 땄다. 재생 페이지를 띄우고 재생 시각을 옮겨 가며 캔버스를 캡처해 gifenc로 묶었다. 걷기는 0.08초 간격, 폭 480이다. 이 글의 영상은 그 GIF를 mp4로 바꾼 것이다.

## 5. 실패에서 성공까지

<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
<video src="/images/2026-12-01-microdak/early-jitter.mp4" autoplay muted loop playsinline style="width:100%;border-radius:6px"></video>
<video src="/images/2026-12-01-microdak/sim-walk.mp4" autoplay muted loop playsinline style="width:100%;border-radius:6px"></video>
</div>

*왼쪽: 학습 초기(v5, 524회째) 정책 · 초속 8 cm 명령 · 10초 동안 69 cm 미끄러지지만 발을 한 번도 들지 않는다(발바닥 최대 1.9 mm). 원 기록이 초당 10장이라 프레임 사이를 보간해 실제보다 덜 떨려 보일 수 있다. / 오른쪽: v7, 3,000회째 정책 · 초속 10 cm 명령 · 20초에 189 cm, 좌우 교대 100%.*

며칠 동안 로봇은 왼쪽 영상처럼 움직였다. 발은 바닥에서 안 떨어지는데 몸은 앞으로 간다. 진동으로 바닥을 비벼 미끄러지는 것이다. 이 장은 왼쪽에서 오른쪽으로 가기까지의 기록이다.

### 5-1. 실패한 버전들

처음엔 학습을 AI 에이전트에게 맡겨 두었다. 보상을 바꿔 다시 돌리고, 또 바꿔 다시 돌리는 일이 며칠 이어졌다.

| 버전 | 바꾼 것 | 결과 | 왜 안 됐나 |
|---|---|---|---|
| v2 | 원본 공개 정책(velstand)을 우리 형상으로 옮겨 PPO 400회. 학습은 간략 충돌, 평가는 정밀 충돌 | 20번 중 0번 통과. 이동 명령 전 0.2~0.8초에 허벅지가 몸통에 닿음 | 하중에 밀려 고관절이 목표각 제한의 3~5배까지 돌아감(롤 −23°, 제한 ±6.9°). 수렴 전에 멈춤 |
| v3 | 학습에도 정밀 충돌(4,981조각), 선 자세에서 새로 시작, 환경 8개 | 서기는 학습 전에도 통과하던 과제. 걷기로 못 넘어감 | 초당 58 전이로 v2보다 40배 느림. 잡음 0.05 rad만 줘도 10번 다 넘어짐 |
| v4 | 정밀 충돌 + 환경 256개 + 원본 탐색폭 1.0 | 에피소드가 0.05초 만에 끝남(거의 전부 자기충돌 종료) | 큰 탐색폭 + 0.1 mm 충돌 즉시 종료라 보상 받을 시간이 없음. 데이터도 수천 배 부족 |
| v5 (A~I) | 근사 충돌쌍(3 mm 여유) + 결합 고관절 제한 + 환경 4,096개, 탐색폭 0.3. 9번 변형 | 걷지 못함(위 왼쪽 영상이 이 계열) | 결합 제한이 다리 명령을 4~6배 줄임 |
| J·K·L·M | 참고 걸음 J 따라 하기. M은 "8 mm·40 ms 들기 AND …" 관문 보상 | 발 높이 0 mm, 정지 명령에서 오히려 +4.2 cm | 참고 걸음이 물리적으로 불가능, 박자 관측 없음, 관문 보상이 한 번도 안 열림 |
| N·N20 | 박자 관측(63칸), 연속 보상. N20은 허벅지 20° 목표 | N20: 발 들기 0회, −2.95 cm | 참고 동작 N이 제자리 디딤, 속도 보상 빠짐 |
| P | 원본 걷기 정책(3,750회)을 옮겨 학습 | 300회에서 발 들기 0회 | 발 높이 보상이 양발 붙인 정지에도 4점 중 3.33점을 줌 |
| Q | P 300회에서 이어 보상 수정, 100회 | 30초에 전진 18 cm, 옆 38 cm, 교대 약 50%, 정지 명령에 +23 cm, 머리 좌우 106° | 아래 원인 전부 + 학습량 1% |

평가기 자체도 두 번 말썽이었다. v4 첫 평가는 numpy bool을 JSON에 쓰다 `TypeError`로 죽었고, N20은 평가기가 특정 실행 이름 접두어만 받아서 전부 실패했다. 학습보다 평가기를 먼저 예행으로 확인해야 한다.

### 5-2. RL 전에 — 이 로봇이 발을 들 수는 있나

보상을 한 번 더 고치는 대신, RL 없이 스크립트 걸음으로 발을 들 수 있는지부터 확인했다. 같은 모델과 같은 토크 상한(0.36 N·m)을 썼다.

| 시험 | 결과 |
|---|---|
| 다리만 접어 한 발 들기 | 실패. 발이 −0.4 mm, 몸통만 4~8° 기욺 |
| 양 고관절 롤로 체중 옮기기 | 무게중심이 최대 1.8 mm만 움직임 |
| 대칭으로 좌우 흔들기 1~3 Hz | 8 mm 넘게 든 적 0번 |
| **비대칭 롤 + 다리 접기 + 위상차, 무작위 탐색 400회** | **성공.** 좌우 교대 17번(100%), 최대 높이 22~32 mm, 7.6초에 46.8 cm |

찾은 걸음은 1.64 Hz, 롤 진폭 3.6°, 디딤발 쪽 고관절만 12° 더 기울여 무게를 옮기고 그 박자에 반대 다리를 접는다. 발목에 좌우 관절이 없어서 두 발을 디디면 좌우가 잠기는데, 비대칭으로 기울이면 풀린다.

이 걸음은 7.6초 뒤 넘어졌다. 센서 없이 정해진 동작만 반복하니 당연하다. 균형은 RL이 맡을 몫이다. 여기서 "발을 들 수 있는 로봇"이라는 게 처음 확인됐다.

### 5-3. 원인 다섯 가지

코드와 기록을 처음부터 다시 읽어 보니 원인은 대부분 보상 바깥에 있었다.

1. **결합 관절 제한이 다리를 묶었다.** 몸통과 허벅지가 부딪히지 않게 고관절 롤·요를 ±1.5~5°로 묶고, 조금만 넘어도 그 다리 명령 전체를 줄이는 제한이 걸려 있었다. 정책이 낸 다리 움직임이 1/4~1/6로 줄어 전달됐다. MicroDak은 발목에 좌우 관절이 없어 고관절로 몸을 옮겨야 발을 드는데, 그 길이 막혀 있었다.
2. **참고 동작이 걷는 동작이 아니었다.** J는 한 발 지지 50프레임 모두에서 무게중심이 지지발 밖 2~6 cm에 있었다(파일에도 `dynamically_validated: False`). N은 보폭 6 mm에 허벅지가 뒤로 접히는 제자리 디딤이었다. Q의 "들다 마는" 동작은 N을 잘 따라 한 결과였다.
3. **서 있어도 점수가 나왔다.** 박자 보상을 "지금 발 상태가 목표와 얼마나 같은가"로 매겼다. 한 주기에서 발이 붙어 있어야 하는 시간이 더 길어서, 안 들어도 약 80%를 받았다. 넘어질 위험을 지고 발을 들 이유가 없다.
4. **속도 보상이 빠져 있었다.** 실험을 고치는 사이 "명령 속도로 가라"는 보상이 N20에서 빠진 채 남았다. 남은 전진 보상은 허벅지가 10° 넘게 나갈 때만 열리는 관문 하나였는데 학습 내내 0이었다. 체공 시간과 머리 자세 보상도 Q에서 빠져 있었다.
5. **탐색 잡음이 너무 컸다.** 결합 제한을 풀고 나서 드러났다. Kp=5에서 목표가 0.073 rad(약 4°)만 어긋나도 0.36 N·m 상한에 닿는다. 잡음 0.2 rad를 넣으면 모든 관절이 매 순간 상한으로 떨다가 0.3초 만에 넘어진다. 전에는 결합 제한이 잡음까지 줄여 줘서 안 보였다.

하나 더 있다. **학습량이 1%였다.** 원본은 4,096 × 3,750 ≈ 3.7억 스텝을 학습했는데, Q는 2,048 × 100 ≈ 490만 스텝이다. J부터 Q까지 매번 100~300회만 돌리고 보상을 바꿨다.

모터 여유도 빠듯했다. 설계 당시 시뮬 모터 모델로 계산하면 한 발로 설 때 무릎이 0.22~0.24 N·m, 상한의 61~67%를 쓴다. 원본 MicroDuck은 가장 힘든 관절이 16%다. 못 걸을 정도는 아니지만 큰 걸음은 어렵다.

그래서 목표를 "작은 보폭으로 곧게 걷기"로 낮췄다. 허벅지 10~20°와 보폭 3 cm는 보상 관문에서 빼고 측정 지표로만 둔다. 그리고 한 설계로 2,000~3,000회를 길게 돌리기로 했다.

### 5-4. v7에서 바꾼 것

| 항목 | 이전 (v5·v6) | v7 |
|---|---|---|
| 행동 제한 | 결합 제한. 한 관절만 넘어도 다리 전체를 줄임 | 관절별 범위만(엉덩이 피치 −81.3~24.6°, 무릎 −80.3~48.1°, 발목 −54.3~80.3°, 엉덩이 롤 −17.8~15.4° 등). 머리 4관절만 결합 제한 |
| 관측 | 61칸, 박자 없음 | 63칸: + sin/cos(2π·위상), 1.64 Hz. 나중에 방향 오차를 더해 65칸 |
| 참고 동작 | J·N (불가능하거나 제자리 디딤) | 5-2의 1.64 Hz 걸음을 Colab CPU에서 재생해 표로 저장(발 들림 32~46 mm, 교대 90~100%) |
| 참고 동작 쓰는 법 | 따라 하기 보상 위주 | 행동은 덮어쓰지 않음. 절반(50%)을 걸음 도중 자세에서 출발시키고, 박자 기준으로만 씀 |
| 보상 원칙 | 서 있어도 약 80% | **서 있으면 0점.** 박자에 맞춰 한 발이 뜨고 반대 발이 받칠 때만 + |
| 속도 보상 | 빠짐 | 선속도 추종 2 (std 0.05), 회전 추종 1 |
| 탐색 잡음 | 0.2~1.0 rad | 0.05 rad |
| 미끄러짐 벌점 | 순간 발 속도 | 접촉 구간별 저역통과(0.5초). 잡음 떨림은 빼고 지속 미끄러짐만 |
| 학습 길이 | 100~300회마다 설계 변경 | 한 설계로 3,000회. 도중엔 가중치만 조정 |

보상 코드는 `r_env.py`(476줄)에 있다. 핵심 세 가지를 싣는다. 먼저 서 있으면 0점인 접촉 보상이다.

```python
def contact_value(swing, found):
    """+1 while the scheduled foot is off the ground and the other one supports;
    -1 for every foot that is off the ground outside its scheduled swing
    (so holding one leg up for a whole cycle nets a loss, hopping always loses)."""
    good = (swing * (1. - found) * found.flip(1)).sum(-1)
    bad = ((1. - swing) * (1. - found)).sum(-1)
    return good - bad
```

관절 추적 보상도 가우시안 점수에서 선 자세가 받을 점수를 빼서, 서 있으면 0이 되게 했다. 미끄러짐 벌점은 발 속도를 접촉 구간마다 저역통과해서, 평균이 0인 잡음 떨림은 벌하지 않는다.

```python
def stance_slip(env, feet_cfg, tau=.5):
    m = motion(env)
    velocity = env.scene["robot"].data.site_lin_vel_w[:, feet_cfg.site_ids, :2]
    found = contact(env)
    if "slip" not in m:
        m["slip"] = torch.zeros_like(velocity)
    filtered = m["slip"] + (env.step_dt / tau) * (velocity - m["slip"])
    restart = (found < .5) | (env.episode_length_buf <= 1)[:, None]
    m["slip"] = torch.where(restart[:, :, None], torch.zeros_like(filtered), filtered)
    return (m["slip"].norm(dim=-1) * found).sum(-1)
```

새로 넣은 보상들의 가중치다. 파일의 최종 값이고, `command_progress`는 6장에서 더한 것이다.

```python
WEIGHTS = {
    "gait_contact": 2., "gait_clearance": 4., "gait_joint_tracking": 2.,
    "swing_thigh_forward": 1., "heading_hold": 1., "command_progress": 1.5,
    "head_deviation": -2., "stance_slip": -10., "joint_torque_l2": -.02, "stand_still": -1.,
}
```

원본에서 남긴 항목은 선속도 추종 2(std 0.05), 회전 추종 1, 직립 2(std 0.3), 머리 자세 추종 1, 행동 변화 −0.02 등이다.

### 5-5. 꼼수 막는 사전 시험

이번에는 학습을 돌리기 전에 꼼수부터 막았다. 보상 계산만 떼어 단위 시험(`test_R.py`)으로 만들고, 꼼수 동작이 전부 0점 이하인지 확인했다. 그중 하나다.

```python
    def test_hop_and_wrong_foot_lose(self):
        self.assertLess(float(contact_value(T([[0., 1.]]), T([[0., 0.]]))), 0.)   # both feet off
        self.assertLess(float(contact_value(T([[0., 1.]]), T([[0., 1.]]))), 0.)   # wrong foot off
```

시험한 꼼수는 다음과 같다.
- 가만히 서 있기 → 0점
- 두 발로 동시에 뛰기, 박자와 반대쪽 발 들기 → 음수
- 한 발을 한 주기 내내 들고 있기 → 음수
- 정지 명령에서 발 들기 → 음수
- 서 있는 자세로 관절 추적 점수 받기 → 0점
- 발이 땅에 있거나 차례가 아닐 때 허벅지 내밀기 → 0점

학습 전 점검으로 단위 시험 12개와 64환경 예행(학습 4회, ONNX 내보내기, CPU 평가 2회, 이어 학습)을 통과시킨 뒤 본 학습을 띄웠다.

> ⚠️ **시행착오 — 본 학습을 두 번 다시 띄움**
> - **증상:** 첫 실행은 탐색 잡음 0.2 rad에서 로봇이 0.3초 만에 넘어졌다. 잡음을 줄이자 이번엔 미끄러짐 벌점이 잡음 떨림까지 벌하고 있었다.
> - **원인:** 위 원인 5번(모터 여유 대비 잡음 과다). 미끄러짐 벌점은 순간 발 속도로 매겼다.
> - **해결:** 잡음을 0.05 rad로, clamp 범위를 (0.02, 0.12)로 줄이고, 벌점을 접촉 구간별 저역통과로 바꿨다. 세 번째 실행이 본 학습이 됐다.
> - **교훈:** 모터 여유가 적으면 탐색 폭부터 계산할 것. Kp=5면 목표가 0.073 rad만 어긋나도 0.36 N·m 상한이 찬다.

### 5-6. 학습 경과

저장한 정책을 CPU에서 20초씩 걷게 한 기록이다. 명령은 초속 10 cm다.

| 회차 | 경과 | 전진 | 옆으로 벗어남 | 보폭 좌/우 | 허벅지 좌/우 | 메모 |
|---|---|---|---|---|---|---|
| 31 | 수 분 | — | — | — | — | 학습 지표. 넘어짐이 1,000스텝당 약 6회 → 0 |
| 200 | 약 35분 | 124 cm | 41 cm | 0.6~1.1 cm | 1~2° | 첫 보행. 교대 92%, 포화 30~43% |
| 400 | 약 1시간 10분 | (7.3 cm/s) | 69 cm (방향 −107°) | 2.3/2.1 | −6/+3° | 원을 그리며 걸음 |
| 700 | 약 2시간 | 160 cm | 10.4 cm | 2.3/2.6 | −7.4/+7.7° | |
| 1,200 | 약 3시간 20분 | 191 cm | 30 cm | 3.4/2.7 | −3.7/+6.3° | |
| 1,800 | 약 5시간 | 196 cm | 13 cm | 3.2/3.2 | +5.1/+11.7° | |
| 2,500 | 약 7시간 | 190 cm | 15 cm | 3.5/3.1 | +11.1/+18.0° | 포화 18% |
| **3,000** | **8시간 10분** | **189 cm** | **6 cm** | **3.5/3.0** | **15.6/22.9°** | 시드 2개 중앙값, 포화 20% |

400회 이후 모든 평가에서 발 들림 30/29회, 좌우 교대 100%, 넘어짐 0이었다. 포화는 한 관절이라도 토크 상한에 닿은 시간의 비율이다.

400회쯤에는 걸음은 그럴듯한데 로봇이 빙 돌았다. 발 드는 보상이 커서 방향 맞추기가 밀린 것으로 보였다. 440회부터 학습을 멈추지 않고 `control`로 방향 유지 1→4, 회전 추종 1→3, 허벅지 전방 1→3으로 올렸다. 700회에는 옆으로 벗어남이 69 cm에서 10 cm로 줄었다.

왼쪽 허벅지는 계속 뒤로 갔다(−9°). 처음엔 양쪽 다리 점수를 더하는 식이라 오른쪽만 내밀어도 점수가 났다. 931회 끊김 뒤 750회에서 이어 갈 때 두 가지를 고쳤다. 허벅지 보상을 "두 다리 중 덜 나간 쪽"의 최근 스윙 최대각으로 주고(바닥값 −15°), 명령 속도를 3~10 cm/s에서 5~14 cm/s로 올렸다. 박자가 고정이라 보폭은 속도를 따라가기 때문이다. 왼쪽 허벅지는 −9°에서 +16°까지 올라왔다.

### 5-7. 결과

3,000회째 정책을 20초 걷게 한 결과다. 시드 2개의 중앙값이다.

| 항목 | 5 cm/s 명령 | 10 cm/s 명령 | 기준 |
|---|---|---|---|
| 전진 | 106 cm | **189 cm** | 30 cm 이상 |
| 8 mm 이상 발 들림 (좌/우), 교대 | 30/29회, 100% | 30/29회, 100% | 교대 90% 이상 |
| 보폭 (좌/우) | 2.0 / 1.9 cm | **3.5 / 3.0 cm** | 3 cm 이상 |
| 허벅지 전방각 최대 (좌/우) | 7.7° / 15.3° | **15.6° / 22.9°** | 10° 이상 |
| 옆으로 벗어남 | 22 cm | **6 cm** | 6 cm 이하 |
| 토크 포화 | — | 20% | — |
| 넘어짐 | 없음 | 없음 | 없음 |

정지 명령에서는 20초에 0.5 cm 움직였다. 14 cm/s 명령(시드 1개)에서는 250 cm를 갔다.

숫자는 넘겼지만 깔끔하지는 않다.
- **직진이 들쭉날쭉했다.** 마지막은 6 cm였지만 학습 중에는 잴 때마다 6~59 cm를 오갔다. 정책이 자기 방향은 모르고 도는 속도만 알기 때문으로 봤다. 이게 6장의 방향 관측으로 이어진다.
- **허벅지는 최대값 기준 통과다.** "모든 걸음에서 10° 이상"으로는 통과하지 못했다.
- **거리 기준을 한 번에 다 만족한 건 4번 중 1번이다.** 전진·옆 이탈·착지 조건을 한 시험에서 함께 따진 결과다.
- 자기충돌은 계산하지 않았다. 학습·평가 모델 모두 몸끼리 부딪힘이 없다.

## 6. 걷기 이후 행동 늘리기

### 6-1. 원본 정책은 그대로 못 쓴다

원본 MicroDuck은 공개 정책 10개와 동작 29개(이동 13, 자세 4, 넘어짐 복구 5, 재주 4 등)를 갖고 있다. 원본 정책을 우리 형상에 그대로 넣어 26개 동작을 돌려 봤더니 **전부 넘어졌다.** 서 있기는 6.4초, 이동은 명령 후 2.5~10.9초에 넘어졌고, 넘어짐 복구는 한 번도 일어나지 못했다. 결국 우리 형상으로 하나씩 학습해야 한다.

### 6-2. 이동 13종

이동 13종은 전진(10·20·30 cm/s), 회전(보통·최대, 좌우), 후진(보통·최대), 옆걸음(보통·최대, 좌우)이다. 처음부터 다시 학습하지 않고 3,000회 정책에서 `--init-from`으로 이어 갔다. 개정마다 명령 종류를 단계별로 하나씩 더했다.

| 개정 (회차) | 바꾼 것 | 결과 |
|---|---|---|
| 빠른 걸음 (3,000→3,500) | 박자를 14 cm/s까지 1.64 Hz, 그 위는 속도에 비례해 30 cm/s에서 2.5 Hz. 명령을 8~18 → 14~30 cm/s로 자동 단계 상승 | 20 cm/s에 19.9, 30 cm/s에 31.2 cm/s. 직진은 15~226 cm로 불안정 |
| 방향 관측 (3,500→4,100) | 방향 오차 sin/cos 관측 추가(63→65칸, 새 입력 가중치는 0에서 시작). 회전·호·후진·옆걸음을 단계마다 추가 | **직진 해결**(옆 10~18 cm). 왼쪽 회전 29.6°/s. **오른쪽은 −3°/s, 발을 안 듦** |
| 정규화 보정 (3,600→3,900) | 새 명령 칸의 입력 정규화 통계 보정 + 첫 층 가중치 0 | 오른쪽 −10.7°/s, 미끄러지듯 돎. 정지에서 20초에 209° 돎 |
| 항상 걷는 정책 (4,200→4,500) | 명령 0에도 제자리걸음. 서기는 별도 정책에 맡김 | **4,300회부터 오른쪽 회전 해결.** 4,500회: +30.4 / −28.5°/s |
| 진행 보상 (4,800→5,500) | `command_progress` 1.5, 0을 지나는 느린 옆걸음 명령 | 후진 12.6 cm/s(명령 15), 옆 왼 7.8 / 오 3.5 cm/s |
| 오른쪽 옆걸음 (5,500→6,100) | 오른쪽 옆걸음 전용 명령 15%, 제자리 15% | 6,000회에 13종 처음 완성 |
| 마무리 (6,000→6,500) | 제자리 20%·전진 20%, 선속도 추종 2→3 | 최종 정책 |

오른쪽 회전이 끝까지 안 됐던 이유는 둘이었다. 첫째는 **입력 정규화**였다. 3,000회까지는 전진 명령(vx)만 줬기 때문에, 정책 입력 정규화기의 옆 속도·회전 속도 칸 표준편차가 0이었다. 그래서 0.5 rad/s 회전 명령이 0.5 / 0.01 = **50**으로 부풀어, 한 번도 학습되지 않은 가중치를 통해 들어갔다. `--retune-commands`로 새 칸의 정규화를 옆 속도 0.08, 회전 0.5로 맞추고 첫 층 가중치를 0으로 했다. 고친 코드다.

```python
            # The source run only ever commanded vx. Its input normalizer therefore holds std 0 for
            # vy and the yaw rate, so a 0.5 rad/s command reached the first layer as 0.5 / 0.01 = 50
            # through random, never-trained weights ...
                    for offset, std in ((1, .08), (2, .5)):
                        i = start + offset
                        module.obs_normalizer._mean[0, i] = 0.
                        module.obs_normalizer._var[0, i] = std ** 2
                        module.obs_normalizer._std[0, i] = std
                        first.weight[:, i] = 0.
```

그래도 오른쪽은 미끄러지기만 했다. 원인 진단이 절반만 맞았던 것이다. 둘째 원인은 **정책 구조**였다. 한 정책에 "명령이 0이면 서기, 아니면 걷기"를 가르치니, 처음 보는 명령(오른쪽 회전, 후진)에는 0 근처의 안전한 답인 서기를 골랐다. 원본 MicroDuck처럼 걷기 정책과 서기 정책을 나눴다. 걷기 정책은 명령 0에도 제자리걸음을 하고(`ALWAYS_WALK = True`), 서기는 3,600회 정책에 맡긴다. 그러자 바로 풀렸고, 좌우를 뒤집어 가르치는 대칭 증강은 필요 없었다.

<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
<video src="/images/2026-12-01-microdak/turn-left.mp4" autoplay muted loop playsinline style="width:100%;border-radius:6px"></video>
<video src="/images/2026-12-01-microdak/turn-right.mp4" autoplay muted loop playsinline style="width:100%;border-radius:6px"></video>
</div>

*왼쪽: 4,100회째, 왼쪽 회전(초당 0.5 rad 명령). 이때는 오른쪽 회전이 안 됐다. / 오른쪽: 4,500회째(항상 걷는 정책), 오른쪽 회전 −28.5°/s.*

> ⚠️ **시행착오 — 오른쪽 회전 실패를 늦게 알았다**
> - **증상:** 자동 평가에는 문제가 안 보였는데, 오른쪽 회전과 후진은 발을 안 들고 버티고 있었다.
> - **원인:** 자동 평가 경우에 왼쪽 회전만 있었다. 실패 자체는 위의 정규화(입력 50배)와 정책 구조 두 가지였다.
> - **해결:** `turn_right`를 평가에 넣고, 정규화 보정과 항상 걷는 정책으로 고쳤다.
> - **교훈:** 이어 학습에서 새 입력 축을 쓸 때는 정규화 통계부터 손보고, 좌우는 따로 잴 것.

멀리 있는 명령을 못 배우는 문제도 있었다. 후진 20 cm/s를 시키면 7 cm/s에서 멈췄다. 속도 추종 보상이 폭 5 cm/s 가우시안이라, 실력에서 먼 명령은 조금 가까워져도 점수가 거의 없다. 그래서 명령 방향으로 낸 속도에 비례해 주는 진행 보상(`command_progress`, 명령 대비 비율을 −1~1로 자름)을 더했다.

최종 6,500회 정책의 결과다(20초 또는 12초, CPU).

| 행동 | 명령 | 결과 |
|---|---|---|
| 전진 | 10 / 20 / 30 cm/s | 10.4 / 19.1 / 28.3 cm/s |
| 회전 왼 / 오 | ±28.6°/s | 29.7 / 28.2°/s |
| 최대 회전 왼 / 오 | ±57.3°/s | 58.6 / 57.0°/s |
| 후진 | 15 / 20 cm/s | 13.3 / 17.3 cm/s |
| 옆걸음 왼 | 10 / 15 cm/s | 9.0 / 11.7 cm/s |
| 옆걸음 오 | 10 / 15 cm/s | 7.4 / 10.9 cm/s |

토크 포화는 45%로 올라갔다. 제자리걸음에서 20초에 54 cm 왼쪽으로 쏠리는 문제는 남았고, 이동 학습은 여기서 마무리했다.

<video src="/images/2026-12-01-microdak/strafe-left.mp4" autoplay muted loop playsinline style="width:100%;border-radius:6px"></video>

*6,500회째 정책의 왼쪽 옆걸음(초속 10 cm 명령에 9.0 cm/s).*

### 6-3. 자세 4종

서서 고개를 돌리고 몸통을 낮추거나 기울이는 자세 정책 P는 걷기와 따로 만들었다. 발은 늘 바닥에 붙인다. 명령은 고개 4개(선 자세 대비 관절각 차)와 몸통 높이·롤·피치다. 관측은 걷기와 같은 65칸 구조이고, 끝 4칸(위상·방향)은 상수 (0, 1, 0, 1)이다. 학습 스크립트는 `train_R`의 전역 값만 바꿔 끼워 재사용했다.

| 개정 | 바꾼 것 | 결과 |
|---|---|---|
| P1 | 보상만 (고개 3, 몸통 4, 발 고정 −2) | 고개 오차 1.5°. 높이는 15~30 mm 명령에 4 mm만 내려감 |
| P2 | 높이 범위 −22~0 mm, 다리 굽힘 표 기반 무릎 보상 | 무릎을 안 굽힘. 가중치를 올려도 그대로 |
| P3 | **제어기 피드포워드:** 높이 명령만큼 다리 굽힘 표 값을 행동에 더함 | 학습할수록 나빠짐(15 mm 명령에 25 mm) |
| P4 | P3 코드로 처음부터 | 높이 해결(15 mm 명령에 15.6 mm). 서 있기 밀림 5~7 cm, 고개 오차 6° |
| **P5** | 정책 출력을 **EMA 0.2**로 거르고 고개 명령을 직접 더함. 행동 변화 벌점 −0.05 → −0.5 | 밀림 0.4 cm, 고개 오차 0.15°, 높이 오차 0.2 mm, 기울기 0.09°, 포화 0 |

선 자세에서는 엉덩이 1 rad에 몸통이 2.2 cm, 무릎 1 rad에 0.8 cm밖에 안 내려간다. 이렇게 둔한 동작은 보상으로 가르치기보다 제어기가 직접 더해 주는 게 확실했다. P3가 학습할수록 나빠진 건 P2에서 물려받은 정책이 무릎을 더 굽히는 버릇 때문이었다. P4의 밀림은 진단해 보니 정책 그대로 6.0 cm, EMA 0.2로 거르면 0.1 cm였다. 출력 떨림 탓이었던 것이다.

<video src="/images/2026-12-01-microdak/posture-head.mp4" autoplay muted loop playsinline style="width:100%;border-radius:6px"></video>

*자세 정책 P5(500회째)가 서서 고개 명령을 따르는 모습.*

정리하면 이렇다. 관절 민감도가 작은 동작은 제어기 피드포워드로 넣는다. 이어 학습한 정책이 이상하면 처음부터 돌려 본다. 떨림으로 생기는 밀림은 행동 필터(EMA)로 잡는다.

원본식 앉기에는 무릎 77°가 필요한데 지금 행동 범위의 무릎 한계는 48.1°다. 그래서 22 mm 낮췄다 서기까지만 했다.

### 6-4. 넘어짐 복구 5종

넘어짐 복구 정책 G는 넘어짐과 몸통 바닥 닿음으로 에피소드를 끝내지 않는다. 넘어져도 해가 없으니 탐색 잡음을 0.15로 키웠다.

```python
EPISODE_S = 10.
ACTION_STD = .15                 # falling over is harmless here, unlike in recipes R and P
START_MIX = {"stand": .10, "tilt": .30, "lying": .50, "drop": .10}
WEIGHTS = {"g_upright": 2., "g_height": 2., "g_standing": 3., "g_support": 2.,
           "g_moving": -.5, "g_nonfoot": -.5}
```

시작 자세는 서 있기 10%, 넘어지기 직전 30%, 누운 자세 50%(앞·뒤·옆, 관절은 흩뜨림), 20~30 cm에서 떨어뜨리기 10%다. **200회에서 5종을 모두 통과했다.** 판정은 누운 채 1초 둔 뒤 정책을 켜고, 14초 안에 서서 1초 이상 버티면 복구로 친다.

| 시작 자세 | 앞 | 뒤 | 왼쪽 | 오른쪽 | 떨어뜨림 |
|---|---|---|---|---|---|
| 일어서기까지 | 4.1초 | 3.5초 | 3.5초 | 3.1초 | 4.7초 |

<video src="/images/2026-12-01-microdak/getup-front.mp4" autoplay muted loop playsinline style="width:100%;border-radius:6px"></video>

*넘어짐 복구 정책(200회째)이 앞으로 엎어진 자세에서 일어나는 모습.*

300·400회는 떨림 때문에 오히려 미달이었다. 200회에서 행동 변화 벌점만 올려 이어 학습한 것도 300회 평가에서 5종 모두 미달이었다. 이 모델은 자기충돌을 계산하지 않는다. 실물에서는 일어나는 도중 다리와 몸통이 걸릴 수 있다.

### 6-5. 공 차기는 준비만

공 차기 B는 제어기가 차는 궤적을 재생하고 정책은 균형 보정만 배우는 구조로 짰다. 궤적은 Colab CPU의 진화 전략으로 찾았다(오른발 발끝 0.59~0.61 m/s). 처음 탐색은 차지 않고 서 있는 궤적을 최고점으로 골랐다. 실제 제어기와 같은 시작 조건(0.5초 선 뒤 시작, 시드 3개, 기울기 22° 초과 벌점)으로 다시 탐색해 바로잡았다. 정책 하나로 양발을 다 차고, 행동은 EMA 0.3으로 거른다. 단위 시험 39개와 CPU 예행까지는 통과했지만, 본 학습은 GPU 사용량 제한에 걸려 돌리지 못했다.

> ⚠️ **시행착오 — "현재 Colab의 사용량 제한으로 인해 GPU에 연결할 수 없습니다"**
> - **증상:** 하루에 세 번 T4 연결을 시도했지만 이 문구가 떴다. 런타임 유형 창에서 A100·L4는 회색이었고 T4도 연결되지 않았다.
> - **원인:** Colab GPU 사용량 제한이다.
> - **해결:** GPU 없는 CPU 런타임(2코어, 12 GB)에서 단위 시험, 예행, 궤적 탐색 같은 준비 작업만 했다. 파일과 체크포인트는 모두 PC에 받아 두어서 잃은 건 없었다.
> - **교훈:** 제한이 풀리면 새 VM에 설치부터 다시 해야 한다. 그래서 묶음과 체크포인트를 PC에 두는 습관이 중요하다.

## 7. ONNX 내보내기와 실물 준비

### 7-1. ONNX

따로 내보내기 명령은 없다. 체크포인트마다 `runner.export_policy_to_onnx()`가 `policy_NNNNNN.onnx`를 만든다. 이 ONNX에는 **관측 정규화가 들어 있다.** 연산 목록이 `Sub, Div, Gemm, Elu, Gemm, Elu, Gemm, Elu, Gemm`이다. 그래서 실행기는 원시 관측을 그대로 넣으면 된다.

```python
session = ort.InferenceSession(str(policy), sess_options=options, ...)
action = session.run(None, {session.get_inputs()[0].name: obs[None]})[0][0]   # 14개
```

ONNX 옆의 `.controller.json`에 실행 조건이 같이 저장된다. 관측 규칙, 물리 실행 조건, 행동 제한 설정, EMA 사용 여부, 그리고 `self_collision_clearance_guaranteed: False`, `hardware_qualified: False` 같은 표시다. ONNX만 떼어 하드웨어에 연결하지 말고, 목표각 제한·지연·관측 규칙을 같이 맞춰야 한다.

### 7-2. 관측 65칸

| 칸 | 내용 |
|---|---|
| 0–2 | 자이로(각속도) |
| 3–5 | 중력 방향(projected gravity) |
| 6–19 | 관절 위치 14 |
| 20–33 | 관절 속도 14 |
| 34–47 | 직전 행동 14 (**필터 전 정책 원출력**) |
| 48–50 | 이동 명령 vx, vy, wz |
| 51–54 | 고개 명령 neck_pitch, head_pitch, head_yaw, head_roll |
| 55–60 | 몸통 명령 x, y, z, roll, pitch, yaw |
| 61–62 | sin/cos(2π·걸음 위상) |
| 63–64 | sin/cos(방향 오차) |

### 7-3. 위상·방향 규칙

실물 실행기는 시뮬레이션과 똑같이 위상과 방향 오차를 만들어야 한다.

- **위상:** 전진 명령이 0.14 m/s 이하면 1.6388 Hz다. 그 위는 선형으로 올라가 0.30 m/s에서 2.5 Hz다. 위상은 이 주파수의 시간 적분이고, 각 제어 주기는 **직전 관측의 명령**을 쓴다. 리셋 때 위상은 0이다.
- **방향 오차:** 목표 방향 = 리셋 때 방향 + 회전 명령의 시간 적분. 오차는 ±0.6 rad로 자르고, 잘리면 목표를 로봇 쪽으로 끌어온다. 실물에서는 **자이로 z를 적분해** 방향을 얻는다. 시간이 지나면 틀어질 수 있어 실물에서 확인할 부분이다.

CPU 실행기의 관측 함수(67줄 파일의 핵심)가 이 규칙을 그대로 구현한다.

```python
    def observation(self, desired_command=(0., 0., 0.)):
        base = super().observation(desired_command)      # 61-D; command (ramped) sits at 48..60
        now = float(self.data.time)
        elapsed = now - self._phase_time
        rate = cadence_hz(self._phase_speed, REFERENCE["frequency_hz"])
        self.gait_phase = (self.gait_phase + elapsed * rate) % 1.
        target = self._heading_target + elapsed * self._heading_rate
        yaw = float(self.state()["yaw"])
        error = math.atan2(math.sin(target - yaw), math.cos(target - yaw))
        error = min(HEADING_CLAMP_RAD, max(-HEADING_CLAMP_RAD, error))
        if not ALWAYS_WALK and float(np.abs(base[48:51]).sum()) <= WALK_THRESHOLD:
            error = 0.          # standing: nothing to chase, the target follows the robot
        self._heading_target = yaw + error
        self.heading_error = error
        self._phase_time, self._phase_speed, self._heading_rate = now, float(base[48]), float(base[50])
        angle = 2 * math.pi * self.gait_phase
        obs = np.r_[base, math.sin(angle), math.cos(angle),
                    math.sin(error), math.cos(error)].astype(np.float32)
        assert obs.shape == (65,) and np.isfinite(obs).all()
        return obs
```

### 7-4. 실행 순서와 정책 전환

행동에서 관절 목표까지는 `목표 = 기준 자세 + project(행동)`이다. 관절별 범위로 자르고 머리 결합 제한을 건다. 걷기 정책은 필터 없이 원출력을 쓴다.

자세 정책 P는 순서가 하나 더 있다(`p_control.py`의 `step`). 실물 실행기도 이 순서를 지켜야 한다.

1. 정책 출력을 EMA 0.2로 거른다(리셋 때 0).
2. 높이 명령만큼 다리 굽힘 표 값과 고개 명령을 더한다.
3. 관절별 범위로 투영해 모터로 보낸다.
4. 관측의 "직전 행동"에는 거르기 전 원출력을 넣는다.

공 차기 B도 같은 구조이고 EMA가 0.3이다.

정책 전환도 정해 둬야 한다. 최종 걷기 정책(6,500회)은 항상 걷는다. 명령이 0이면 서기 정책(3,600회)이나 자세 정책 P로 바꿔야 한다. 원본 MicroDuck도 걷기 정책과 서기 정책을 명령 크기에 따라 바꿔 쓴다.

![Radxa와 PC MuJoCo 연동 화면](/images/2026-12-01-microdak/radxa-build.webp)
*9월 말, Radxa에서 원본 로봇 실행 프로그램을 시뮬 모드로 돌리고 PC의 MuJoCo를 몸 대신 붙여 본 화면. 이때는 원본 공개 정책(걷기·서기 따로)을 썼다. 이번 편에서 학습한 정책은 아직 Radxa에 올리지 않았다.*

## 8. 시뮬 모터 모델과 실물 모터 모델

여기까지의 정책은 모두 설계 당시 쓰던 시뮬 모터 모델로 학습했다. 실물 XL330 모터에서도 버티는지 보려고, 재학습 없이 CPU 평가기의 모터만 XL330 모델로 바꿔 22개 행동(이동 13·자세 4·복구 5)을 다시 돌렸다. XL330 모델은 원본 학습 코드가 쓰는 BAM 식별값(kt 0.366, 저항 2.81 Ω, 전류 제한 1.75 A 등)을 그대로 옮겼고, 7.4 V 직결(부하에 따라 6 V까지 처짐)과 5 V 고정 두 경우를 봤다. 두 전압 모두 22개 행동에서 넘어지지 않았지만, 초속 30 cm 걸음의 토크 포화(PWM 100% 또는 전류 제한에 걸린 시간 비율)가 5 V에서 89%, 7.4 V에서 62%로 5 V는 여유가 거의 없었고, 초속 10 cm 느린 걸음의 옆 밀림은 학습 때 모델(30 cm)의 약 3배(97~107 cm)였다. XL330 공식 최대 전압이 6 V라 7.4 V로 써도 되는지는 이 시뮬레이션으로 알 수 없고, 자기충돌도 계산하지 않았으며, XL330 모델로 이어 학습하면 밀림이 줄 가능성은 있지만 아직 해 보지 않았다.

> ⚠️ **시행착오 — `pkill -f run.sh`로 Colab VM이 통째로 초기화됨**
> - **증상:** 돌던 작업을 끄려고 `pkill -f run.sh`를 쳤더니 VM이 초기화됐다.
> - **원인:** 패턴이 Colab 자체의 `/datalab/run.sh`까지 잡아 죽였다.
> - **해결:** 환경을 다시 설치했다(약 3분). 이후 병렬 실행은 파이썬 ThreadPool로 했다.
> - **교훈:** Colab에서 `pkill -f`에 넓은 패턴을 쓰지 말 것. 끌 때는 자기가 저장한 PID로.

> ⚠️ **시행착오 — 넘어짐 복구 5종이 모두 정확히 2.2초**
> - **증상:** XL330 모델로 바꾼 첫 실행에서 복구 5종이 시작 자세와 상관없이 전부 정확히 2.2초에 일어났다.
> - **원인:** 모터 설정을 바꾸려고 부른 `mj_setConst`가 현재 관절 상태를 기본 자세로 덮어썼다. 누운 자세가 아니라 선 자세에서 시작한 셈이다.
> - **해결:** 호출 전에 `qpos·qvel·act·ctrl·time`을 저장했다가 되돌리고 `mj_forward`를 다시 불렀다. 6개 실행을 전부 다시 돌렸다.
> - **교훈:** 결과가 지나치게 똑같으면 의심할 것.

## 확인 체크리스트

다음 편으로 넘어가기 전에 확인할 것.

- [ ] Colab VM에서 `torch.cuda.is_available()`이 참이고 mujoco 3.10.0, mjlab 1.3.0이 잡힌다
- [ ] 단위 시험(`ct.tests('test_R')`)이 통과하고, 서 있기 보상이 0점이다
- [ ] `--smoke` 예행에서 학습·ONNX 내보내기·CPU 평가·이어 학습이 모두 돈다
- [ ] 50회마다 체크포인트가 생기고, 좋은 회차를 PC로 받아 해시를 맞춰 봤다
- [ ] 저장한 정책을 CPU에서 20초 걷게 해 발 들림 횟수·교대율·전진·옆 이탈을 직접 셌다
- [ ] 정지 명령에서 제자리에 있고, 좌우 회전을 따로 쟀다
- [ ] ONNX와 `.controller.json`을 같이 받았고, 관측 65칸과 위상·방향 규칙을 실행기 쪽에 적어 두었다

## 정리

며칠 동안 보상만 고쳤는데 원인은 대부분 보상 바깥에 있었다. 부딪히지 말라고 넣은 제한이 걷는 걸 막고 있었고, 도우려고 넣은 참고 동작이 엉뚱한 걸 가르치고 있었다. 보상 그래프가 오르는 것만 보면 이런 건 안 보인다. 저장한 정책을 직접 걷게 해서 발을 몇 번 들었는지, 몇 cm 갔는지 세는 게 가장 확실했다.

그리고 RL에 맡기기 전에 "이 로봇이 그 동작을 할 수는 있나"부터 스크립트로 확인할 것. 설정이 맞으면 학습은 금방 됐다. 몇십 시간을 돌려도 안 되면 더 돌릴 게 아니라 설정을 의심해야 한다.

---

이전 편: [5 모터 설정](/posts/microdak-05-motor-setup/) · 다음 편: [7 첫 통전](/posts/microdak-07-first-power/)

---
title: "[MicroDak 만들기 3] 전장 — HAT, Radxa, IMU"
date: 2026-12-01T09:30:00+09:00
category: robotics-project
description: "공개 회로 HAT C1을 주문·점검하고 Radxa ZERO 3W에 올려 I²C로 내장 IMU와 몸통 IMU를 읽은 뒤, 배터리에서 서보 버스까지 전원 결선을 정한다."
tags:
  - "MicroDak"
  - "electronics"
  - "radxa"
  - "i2c"
  - "robotics"
---

> **MicroDak 만들기** 연재 · [0 개요](/posts/microdak-build-log/) · [1 준비](/posts/microdak-01-prep/) · [2 설계·출력](/posts/microdak-02-design-print/) · **3 전장** · [4 조립](/posts/microdak-04-assembly/) · [5 모터 설정](/posts/microdak-05-motor-setup/) · [6 강화학습](/posts/microdak-06-reinforcement-learning/) · [7 첫 통전](/posts/microdak-07-first-power/)

이번 편은 로봇의 "전장"이다. 머리 안에 들어가는 HAT(확장 보드)와 Radxa ZERO 3W, 몸통의 IMU(관성 측정 장치), 그리고 배터리에서 서보까지 가는 전원선을 다룬다. 기구를 조립하기 전에 책상 위에서 끝낼 수 있는 일들이다.

전기는 처음이라 실수를 꽤 했다. HAT 한 장은 전원을 잘못 대 입력 콘덴서 C19가 녹아 손상됐다. 실수한 자리는 모두 해당 단계 바로 뒤에 상자로 적어 둔다.

## 이번 편에서 할 일

- [ ] HAT C1을 부품 실장까지 주문하고, 빈 채로 오는 스루홀 커넥터를 직접 납땜한다
- [ ] 첫 전원 전에 쇼트를 재고, 전류를 제한해서 처음 켠다
- [ ] Radxa ZERO 3W에 HAT을 겹쳐 꽂고 OS·Wi-Fi·SSH를 잡는다
- [ ] I²C를 켜서 HAT 내장 칩과 몸통 IMU(주소 0x6B)가 보이는지 확인한다
- [ ] IMU 값으로 3D 모델을 실시간으로 움직여 본다
- [ ] 배터리 → HAT → 서보 버스 결선을 정한다

## 준비물

| 구분 | 품목 | 비고 |
|---|---|---|
| 보드 | Pollen Robotics RPI Robot HAT C1 | 공개 회로(Apache-2.0)를 PCBA(부품 실장까지 한 보드)로 3장 주문 |
| 보드 | Radxa ZERO 3W | RK3566, eMMC에 OS |
| 센서 | SparkFun LSM6DSV16X (Qwiic) | 몸통 IMU, I²C 주소 0x6B |
| 센서 | SparkFun VL53L5CX ToF 보드 | 머리 거리 센서(ToF), 주소 0x29. 이번 편에서는 자리만 잡는다 |
| 커넥터 | JST B3B-EH-A (EH 3핀, 2.5 mm, 세로형) | J14 서보 버스용. 10개 1,100원 |
| 커넥터 | JST PH 2핀 세로 헤더 | J13 전원 입력용 |
| 케이블 | Qwiic 케이블 | IMU ↔ HAT J5 |
| 전원 | 휴대폰 충전기 5 V 2 A 이상 + USB-C 케이블 | Radxa 단독 시험용. 노트북 USB는 쓰지 않는다 |
| 전원 | NP-F550 규격 2S 배터리(7.4 V) + 포고 핀 접점 기판 | 접점 기판에 PH 2핀(CN2)이 달려 있다 |
| 전원 | 초소형 토글 스위치 C&K 7101SYZQE | SPDT, 5 A |
| 서보 | 3P JST 확장보드(허브) | 서보 줄을 3갈래로 나눈다 |
| 도구 | 멀티미터, 인두, 플럭스, 니퍼, 수축 튜브 | |
| 첫 통전 | 전류 제한 직류 전원 또는 10 Ω 2 W 저항 / 1 A 퓨즈 | 실수해도 연기가 안 나게 |
| 기타 | 모니터(마이크로 HDMI), 키보드 | Wi-Fi·SSH를 처음 켤 때 |

## 전체 그림

전장은 머리와 몸통에 나뉘어 들어간다. Radxa와 HAT은 40핀으로 겹쳐 꽂아 머리 안에 넣고, 배터리·허브·IMU는 몸통에 둔다.

```
[머리]  Radxa ZERO 3W ═══ 40핀 ═══ HAT C1
                                     ├─ J13 (PH 2P) ← 토글 스위치 ← 배터리 접점 기판 CN2   [몸통]
                                     ├─ J14 (EH 3P) → 3P 확장보드 → 오른다리 / 목·머리 / 왼다리
                                     └─ J5  (Qwiic) → ToF → 몸통 IMU
        Radxa CSI ← FFC ← 카메라
```

| 보드 | 하는 일 |
|---|---|
| Radxa ZERO 3W | 리눅스 컴퓨터. 정책을 돌리고 서보·센서와 통신한다 |
| HAT C1 | 배터리 전압을 5 V로 낮춰 Radxa에 준다. 서보 버스(TTL 반이중), 내장 IMU(BMI088), 오디오, Qwiic 단자가 있다 |
| 몸통 IMU | 몸통 기울기와 각속도. 정책 입력에 들어간다 |

---

## 1. HAT C1 주문하기

HAT C1은 Pollen Robotics가 공개한 로봇용 HAT이다([elec_RPI_Robot_HAT](https://github.com/pollen-robotics/elec_RPI_Robot_HAT)). 원래 Raspberry Pi용 40핀 규격이지만 Radxa ZERO 3W에도 그대로 꽂힌다. 판매품이 아니라서 설계 파일을 업체에 보내 만들었다.

### 1-1. 저장소를 커밋 하나로 고정한다

공개 저장소는 계속 바뀐다. 그래서 받은 날의 커밋 하나에 고정해 34개 파일을 받고, 파일마다 GitHub 트리의 blob 해시와 대조했다.

- 저장소: `https://github.com/pollen-robotics/elec_RPI_Robot_HAT`
- 커밋: `88d51faf7f5fcc845d2e3b42d4f05ebb98b963b9`

보드가 온 뒤에는 업체에 보낸 파일이 이 원본과 같은지 md5로 한 번 더 봤다. 같은 해시가 두 번씩 나오면 같은 파일이다. 결과는 바이트 단위로 같았고, 받은 보드는 공식 C1 그대로다.

```bash
md5sum 공식원본/production/* 업체전달/*.{csv,pdf,zip} | sort | awk '{print $1, $2}' | uniq -c -w32
```

### 1-2. 제조 조건

| 항목 | 값 | 메모 |
|---|---|---|
| 층수·두께 | 4층, 총 1.0 mm | PCB 원본 설정 |
| 동박 | 외층 70 μm, 내층 35 μm | PCB PDF 글자에는 "35 μm"로 적혀 있어 서로 다르다. 업체 적층표로 확인할 것 |
| 실장 | 양면 | 40핀 소켓(J4)이 뒷면에 붙는다 |
| 표면처리 | 따로 정함 | PCB 설정이 None이다 |
| 보낸 파일 | Gerber ZIP, BOM, POS, 회로도 PDF, PCB PDF, STEP, LICENSE | 원본 그대로, 고치지 않음 |

### 1-3. BOM의 함정

BOM(부품 목록)은 그대로 넘기면 안 된다. 파일을 열어 보니 걸리는 곳이 몇 군데 있었다.

| 함정 | 내용 | 대응 |
|---|---|---|
| DNP 부품 | BOM 수량 123에 DNP(Do Not Populate, 실장 안 함) 9개(C25, R10, R11, R16, R17, R36, R37, R41, U4)와 로고가 섞여 있다 | 실제 실장 대상은 113개. 업체와 제외 목록을 맞춘다 |
| 버전 표기 | 파일은 C1인데 회로도 타이틀블록은 B1 | 업체에 C1 PCB와 대조를 요청 |
| 충전 회로 | `pwr_supply_charge.kicad_sch`가 있지만 회로도 계층에 연결돼 있지 않다 | 이 HAT은 배터리를 충전하지 않는다 |
| 설정 예제 | `docs/config.txt`는 Raspberry Pi용 | Radxa에는 쓰지 않는다. Radxa 설정은 4장에서 |
| THT 커넥터 | 구멍에 꽂아 납땜하는 커넥터 작업 범위 | 견적서에 품목으로 적어 달라고 할 것 (아래 상자) |

3장을 배송비 포함 681,495원에 주문했다. 선결제였다. 견적상으로는 발주 후 출발까지 4주였는데, 9월 29일에 발주해 10월 15일에 받았다.

> ⚠️ **시행착오 — 스루홀 커넥터가 빈 채로 왔다**
> - **증상:** 받은 HAT의 J3, J11, J13, J14가 구멍만 뚫려 있었다.
> - **원인:** KiCad PCB를 열어 보니 이 보드의 THT(스루홀) 부품은 이 넷과 테스트 포인트 몇 개뿐이었다. 견적서는 "PCB Assembly" 한 줄이라 업체는 SMD 부품만 실장했다. 제작 전 확인 메모에 "THT 작업 범위 명시"를 써 두었지만 견적에는 들어가지 않았다.
> - **해결:** B3B-EH-A를 사서 직접 납땜한다. J3·J11(RS-485 4핀)은 안 쓰니 비워 둔다.
> - **교훈:** PCBA 견적은 "THT 커넥터 수삽 포함 여부"를 품목 단위로 확인받는다.

---

## 2. 받은 보드: 커넥터, 핀 번호, 첫 전원

### 2-1. 커넥터 표

| 자리 | 규격 | 핀 | MicroDak에서 |
|---|---|---|---|
| **J13** | EH 3핀 자리 (스루홀) | 1 GND · 2 +BATT · 3 DATA | **배터리 전원 입력.** 1·2번 패드에 PH 2핀을 납땜 |
| **J14** | EH 3핀 (B3B-EH-A, 세로형) | 1 GND · 2 +BATT · 3 DATA | **서보 버스.** → 3P 확장보드 |
| J3, J11 | EH 4핀 자리 | 1 GND · 2 +BATT · 3/4 RS-485 | 비움 |
| **J5** | JST SH 4핀 (Qwiic) | 1 GND · 2 3.3 V · 3 SDA · 4 SCL | **ToF·몸통 IMU.** 하드웨어 I²C(i2c-3) |
| J7 | JST SH 4핀 | 1 GND · 2 3.3 V · 3 40핀 24번 · 4 40핀 21번 | **쓰지 않음.** I²C가 안 된다(5장) |
| J4 | 40핀 소켓 (뒷면) | 2·4번 5 V, 6번 GND | Radxa에 적층 |
| J1, J2, J9 | Wago 2핀 | — | 스피커·마이크. **전원 입력이 아니다** |

회로도에서 확인한 J13·J14의 속은 이렇다.

- 2번은 **배터리 전압(+BATT)이 그대로** 나온다. 강압 회로를 거치지 않는다.
- 3번 DATA에는 150 Ω 저항, PTC(복귀형 퓨즈), 5.1 V 제너가 보호용으로 붙어 있다.
- 회로도의 서보 커넥터 옆에는 "3A max"라고 적혀 있다. EH 커넥터 핀 하나의 한계(약 3 A)와 같은 값이다. 7장처럼 J13에 PH 커넥터를 달면 그쪽은 핀당 약 2 A로 더 낮아진다.
- J13과 J14는 전기적으로 같은 서보 포트다. 핀 배열도 같다.

전원부는 +BATT → AP63205 강압(약 2 A) → LM5050 + MOSFET 역류 방지 → +5 V → 40핀 2·4번 → Radxa 순서다. 입력 범위는 공식 README 기준 5~28 V라 2S 배터리도 들어간다. **배터리 입력에 역극성 보호는 없다.** 입력 콘덴서 C19(10 µF 전해)가 1·2번 사이에 바로 붙어 있다.

![HAT과 IMU 커넥터 위치](/images/2026-12-01-microdak/imu-hat-connectors.webp)
*3D 설계 모델에서 뽑은 커넥터 위치. 아래가 머리 안 HAT을 뒤에서 본 모습으로, J5(Qwiic), J13(배터리 전원), J14(서보)가 한쪽 끝에 모여 있다.*

### 2-2. 핀 번호 읽는 법

1. **1번은 네모 패드다.** 나머지는 둥근 패드다.
2. **"위에서부터 몇 번"으로 세지 않는다.** 보드를 어느 쪽으로 드느냐에 따라 1번이 오른쪽 끝에도, 맨 위에도 온다. 나도 사진만 보고 3번 핀을 1번으로 읽은 적이 있다(아래 연기 사고 상자).
3. 커넥터를 납땜할 때는 실크 테두리의 잠금 턱 표시에 방향을 맞춘다.
4. 헷갈리면 멀티미터 도통 모드로 J13 1번과 40핀 6번(GND) 사이를 잰다. 삐 소리가 나면 그 패드가 GND다.

<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;align-items:start">
<img src="/images/2026-12-01-microdak/hat-power-correct.webp" alt="J13 올바른 전원 연결 위치" style="width:100%;border-radius:6px">
<img src="/images/2026-12-01-microdak/hat-power-mistake.webp" alt="J13 잘못 고른 전원 연결 위치" style="width:100%;border-radius:6px">
</div>

*왼쪽: 맞는 자리. J5가 위, J13·J14 글씨가 아래인 방향에서 가운데가 2번(+BATT), 아래 네모 패드가 1번(GND)이다. 오른쪽: 내가 처음 댄 자리. 위(3번 DATA)와 가운데(2번)로, 여기에 전원을 대면 안 된다. 오른쪽 사진 가운데의 은색 원통(10 / 50v 인쇄)이 입력 콘덴서 C19다.*

### 2-3. 커넥터 고르기

EH 3핀 헤더는 품번 **B3B-EH-A** 하나만 기억하면 된다. 해외 부품몰이면 LCSC C160259가 HAT BOM에 지정된 바로 그 부품이다.

> ⚠️ **시행착오 — "B3B-EH-A"로 검색했더니 XH가 나왔다**
> - **증상:** 쇼핑몰 검색 결과가 B3B-**XH**-A(3핀), B4B-**XH**-A(4핀)였다.
> - **원인:** 유사어 검색이다. XH와 EH는 둘 다 2.5 mm 간격이라 구멍에는 들어가지만 하우징 모양이 달라, 서보의 EH 플러그가 XH 소켓에 맞지 않는다.
> - **해결:** 상품 페이지에서 네 가지를 확인하고 샀다. ① 품명에 EH, ② 3핀, ③ 세로형(품번이 **B**3B, 가로형은 **S**3B), ④ 보드용 헤더(케이블 쪽 하우징 EHR-3이 아님).
> - **교훈:** 커넥터는 시리즈명·핀 수·방향·헤더/하우징 네 가지를 다 본다. 이름에 XH, 5264, 5051이 들어간 케이블도 EH에 안 맞는다.

### 2-4. 납땜

커넥터는 앞면에서 꽂고 **뒷면에서** 납땜한다. 처음 하는 납땜이라 몇 가지를 배웠다.

| 상황 | 요령 |
|---|---|
| 납이 사라지는 느낌 | 실제로는 납 속 플럭스가 타는 것이다. 플럭스 펜을 쓰고, 유연납은 330~350 ℃, 무연납은 360~380 ℃ |
| 납이 동그랗게 뭉침 | 열이 부족하다. 인두를 핀과 패드에 동시에 대고, 납은 인두 반대편 핀·패드에 댄다. 반짝이는 원뿔 모양이면 성공 |
| J13 1번(GND)만 잘 안 붙음 | 넓은 구리면이 열을 빼앗는다. 온도를 20~30 ℃ 올리거나 끌 팁으로 3~4초 데운다 |
| 다리가 너무 김 | 정상이다. 납땜 후 니퍼로 잘라 1 mm 정도만 남긴다. 길면 옆 핀이나 Radxa에 닿는다 |
| 전선 | 피복을 3~4 mm 벗기고 꼬아서 예비 납땜한 뒤 붙인다 |

보드용 소켓(B3B-EH-A)의 다리에 선을 직접 납땜해 플러그처럼 쓰지는 말 것. 납땜부가 드러나 옆 핀에 닿기 쉽다. 내가 그렇게 만든 것을 사진으로 보니 한쪽에 그을음이 있었다.

### 2-5. 첫 전원 전 점검 순서

받은 PCBA에는 납땜 브리지, 부품 방향 반대 같은 불량이 있을 수 있다. 3장 중 1장만 먼저 아래 순서로 본다.

1. **눈으로 보기 (전원 없음).** 강압 칩 U9(AP63205) 주변 납땜 브리지, 서보 버스 칩(74LVC1G125/126) 방향, 40핀 소켓 J4가 붙어 있는지.
2. **무전원 저항 측정.** 멀티미터 저항 모드로 아래 세 곳을 잰다.

| 측정 위치 | 정상 | 이상 |
|---|---|---|
| J13 2번(+BATT) ↔ 1번(GND) | 처음 낮다가 콘덴서가 충전되며 수 kΩ 이상 또는 `0.L` | 0~몇 Ω에 머묾 → 쇼트, 전원 금지 |
| 40핀 2번(+5 V) ↔ 6번(GND) | 수백 Ω 이상 | 쇼트 |
| 40핀 1번(+3.3 V) ↔ 6번(GND) | 수백 Ω 이상 | 쇼트 |

3. **전류를 제한해서 HAT만 켜기 (Radxa 없이).** 전류 제한 전원이 있으면 7.4 V, 제한 0.2~0.3 A. 없으면 + 선 중간에 **10 Ω 2 W 저항**이나 **1 A 퓨즈**를 끼운다. 쇼트가 남아 있어도 연기가 나지 않는다.
4. **5 V 확인.** 40핀 **2번(+5 V)과 6번(GND)** 사이가 약 5 V(4.9~5.1 V)인지 잰다. 이 HAT에는 **전원 LED가 없어서** 켜져도 아무 표시가 없다. 3.3 V는 이 단계에서 안 나오는 게 정상이다(Radxa에서 받아 쓴다).
5. **5 V를 확인한 다음에만** Radxa를 꽂는다.

> ⚠️ **시행착오 — HAT 입력 콘덴서가 녹았다 (10월 23일)**
> - **증상:** 처음엔 J13에 전원선을 대도 아무 반응이 없었다. 다시 연결하자 연기가 났고, 은색 원통형 입력 콘덴서 C19가 녹아 손상됐다. 이때 HAT은 Radxa에 꽂힌 채였고 USB 전원은 연결하지 않았다.
> - **원인:** 두 실수가 이어졌다. ① 첫 연결은 핀 번호를 "위에서부터 1번"으로 읽어 위(3번 DATA)·가운데(2번 +BATT) 패드에 댔다. GND가 연결되지 않아 전류가 돌아갈 길이 없었다. ② 두 번째는 1번 GND·2번 +로 자리는 맞았지만, 선을 납땜하지 않고 **구멍에 끼워 대기만** 했다. 구멍 간격이 2.5 mm라 가는 가닥이 옆 구멍에 닿기 쉽다. 손상된 보드를 정밀 분석하지는 않아서 어느 경로로 고장 났는지는 단정하지 않는다.
> - **해결:** 바로 전원을 뺐다. 멀티미터로 본 전원 극성은 맞았다. 손상된 보드는 빼 두고 **예비 HAT으로 바꿔 정상 부팅**을 확인했다. 그 뒤 J13·J14에는 선을 대지 않고 커넥터를 납땜했고, 11월 30일에는 배터리 → HAT → Radxa로 켜지는 것을 확인했다.
> - **교훈:** 전원선은 반드시 납땜하거나 하우징 커넥터로 꽂는다. 핀 번호는 네모 패드로 읽는다. 첫 통전은 Radxa를 빼고, 10 Ω 저항이나 1 A 퓨즈를 끼운 채 40핀 2·6번 5 V부터 본다. HAT을 여유 있게 주문해 두면 이런 사고에도 바로 바꿀 수 있다.

**쇼트 점검 자세히.** 위 2번 측정을 처음 하는 사람을 위한 순서다.

1. 전원선을 보드에서 완전히 뺀다. 전원이 걸린 채 저항을 재면 멀티미터가 상할 수 있다.
2. 검정 프로브는 COM, 빨강은 VΩ 구멍에 꽂는다. 다이얼은 도통(스피커 기호) 또는 Ω 2k 이상.
3. 두 프로브 끝을 맞대 삐 소리나 0 근처가 나오는지 본다. 멀티미터 자체 확인이다.
4. 검정을 J13 1번(네모), 빨강을 2번에 대고 2~3초 지켜본다. `0.L`이나 맨 왼쪽 `1`은 "범위를 넘을 만큼 크다"는 뜻으로, 쇼트가 아니라는 좋은 신호다.

---

## 3. Radxa ZERO 3W 준비

![Radxa ZERO 3W](/images/2026-12-01-microdak/radxa.webp)
*Radxa ZERO 3W. 오른쪽 USB-C 두 개 중 하나(USB 2.0 OTG)만 전원 입력이다.*

### 3-1. OS

OS는 eMMC에 깔았다. 설치 과정은 기록이 없어 Radxa 공식 문서 절차를 따르면 된다. `rsetup`이 있는 것으로 보아 Radxa OS로 보인다(추정). 상태는 아래 한 줄로 확인했다.

```bash
ls /dev/i2c-*; ls /boot/dtbo/ | grep -v disabled; uname -r; which dtc; head -2 /etc/os-release
```

결과는 Debian 12, 커널 6.1(rk2410), `dtc` 설치됨이었다. 오버레이를 직접 만들 때 `dtc`가 필요하다.

### 3-2. HAT 적층

HAT과 Radxa 사이에는 선이 없다. HAT 뒷면의 40핀 소켓을 Radxa 앞면 핀에 겹쳐 꽂으면 전원(HAT → Radxa 5 V), 서보 통신(UART), 센서(I²C), 오디오가 전부 이 40핀으로 오간다.

1. **전원을 끈 상태에서** 꽂고 뺀다. 켜진 채로 하면 핀이 비스듬히 닿는 순간 합선될 수 있다.
2. 두 보드 외곽선과 나사 구멍이 위아래로 겹치게 놓는다. HAT J4 1번과 Radxa 헤더 1번이 같은 모서리에 와야 한다.
3. 꽂기 전에 옆에서 보며 **한 칸 밀리지 않았는지** 확인한다. 밀리면 5 V가 엉뚱한 핀에 들어간다.
4. 양쪽을 고르게 눌러 끝까지 넣는다. microSD·카메라 케이블은 Radxa 뒷면이라 미리 꽂아 두는 게 편하다.

### 3-3. 전원 포트와 전원 경로

Radxa의 USB-C 두 개 중 **USB 2.0 OTG 포트만 전원 입력**이다. USB 3.0 HOST 포트는 키보드·메모리용이다. 충전기는 5 V 2 A 이상, HAT까지 꽂으면 5 V 3 A급이 여유 있다. 9 V·12 V 전용 어댑터는 안 된다.

| 상황 | 전원 경로 |
|---|---|
| 책상 시험 | 충전기 → Radxa OTG → 40핀 → HAT. HAT 3.3 V 센서는 동작, 서보는 전원 없음. HAT의 LM5050 역류 방지 덕분에 5 V가 배터리 쪽으로 새지 않는다 |
| 로봇 | 배터리 → HAT J13 → 5 V 강압 → 40핀 2·4번 → Radxa |

**두 전원을 동시에 넣지 않는다.** 배터리를 꽂을 때는 `sudo poweroff`로 끄고 충전기를 뺀 다음 꽂는다. HAT 쪽에는 역류 방지가 있지만 Radxa USB-C 쪽에도 있는지는 확인하지 못했다.

> ⚠️ **시행착오 — eMMC에 OS를 깔았는데 Maskrom으로만 잡혔다 (10월 19일)**
> - **증상:** 노트북 USB에 꽂으면 부팅하지 않고, PC 장치 목록에 `USB\VID_2207&PID_350A`로만 잡혔다. 2207은 Rockchip, 350A는 RK3566/3568의 Maskrom(펌웨어 굽기 대기) 모드다.
> - **원인:** 노트북 USB 전류가 모자란 것으로 본다(HAT까지 꽂혀 있었다, 추정). 다른 후보는 Maskrom 버튼이 눌린 채 통전, eMMC 부팅 영역 손상이다.
> - **해결:** 휴대폰 충전기를 OTG 포트에 꽂자 LED가 하트비트로 깜빡이며 정상 부팅했다.
> - **교훈:** Radxa는 충전기로 켠다. 원인을 좁힐 때는 HAT을 빼고 Radxa만 켠다. Maskrom으로 잡힌 상태에서 드라이버나 굽기 프로그램(RKDevTool 등)을 돌리지 않는다. 저장장치가 지워질 수 있다.

### 3-4. LED 읽는 법

| LED | 뜻 |
|---|---|
| 초록 하트비트(일정하게 깜빡임) | 리눅스 커널까지 떴다. 정상 |
| 초록이 계속 켜져만 있음 | 전원은 들어왔지만 커널까지 못 갔다. Maskrom 상태일 수 있다 |

> ⚠️ **시행착오 — 초록불이 깜빡이지 않고 계속 켜져 있었다 (11월 30일)**
> - **증상:** 전원을 넣었는데 초록 LED가 하트비트 없이 켜져만 있고, 네트워크에도 안 보였다.
> - **원인:** 충전기를 꽂은 포트를 확인하니 OTG와 USB 3.0 두 포트가 헷갈렸다. USB 3.0 쪽에 꽂았던 것으로 보인다(추정).
> - **해결:** OTG 포트에 다시 꽂자 깜빡이기 시작했고 SSH가 다시 됐다. 안 되면 새로 꽂은 선(모터, 배터리, IMU)을 모두 빼고 Radxa + HAT만으로, 그래도 안 되면 Radxa만으로 켜 본다.
> - **교훈:** 전원 포트를 실크 표시로 한 번 확인해 두고, 케이블에 표시해 둔다.

### 3-5. Wi-Fi, SSH, 비밀번호

처음 한 번은 모니터와 키보드를 연결해 Wi-Fi와 SSH를 켠다. Wi-Fi는 `sudo rsetup` → **Connectivity → Wi-Fi**에서 잡는다. 비밀번호는 직접 입력한다.

```bash
sudo apt install -y openssh-server
sudo systemctl enable --now ssh
hostname -I
systemctl status ssh --no-pager
```

`active (running)`이 나오고 `hostname -I`에 주소가 나오면 PC에서 접속한다. 기본 계정은 `radxa`다.

```bash
ssh radxa@192.168.x.x
```

접속하면 바로 비밀번호를 바꾼다. 기본값은 공식 문서에 공개된 값이라 그대로 두면 안 된다. 새 비밀번호는 비밀번호 관리자에 두고, 프로젝트 폴더나 노트에 적지 않는다.

```bash
passwd
```

> ⚠️ **시행착오 — USB로 꽂으면 PC에서 보일 줄 알았다**
> - **증상:** Radxa를 노트북 USB에 꽂아도 PC에 아무 장치가 안 나타났고 SSH도 안 됐다.
> - **원인:** Radxa는 리눅스 컴퓨터 한 대다. USB 네트워크(gadget, RNDIS/NCM) 기능을 켜야 PC에 장치로 보이는데, 기본 OS에서는 꺼져 있어 USB는 사실상 전원만 준다. 다른 날 SSH가 안 된 건 노트북이 Radxa와 **다른 Wi-Fi**에 붙어 있어서였다.
> - **해결:** 모니터로 Wi-Fi·SSH를 켜고, 노트북을 같은 Wi-Fi에 붙여 접속했다.
> - **교훈:** 헤드리스 보드는 첫 부팅 때 Wi-Fi·SSH를 켤 길(모니터, 또는 SD에 설정을 미리 넣기)을 먼저 확보한다.

SSH가 안 잡힐 때 PC(PowerShell)에서 같은 네트워크의 22번 포트를 훑는 한 줄이다. `192.168.x`는 자기 공유기 대역으로 바꾼다.

```powershell
$hits = @(); $tasks = @{}; foreach ($i in 2..254) { $c = New-Object System.Net.Sockets.TcpClient; $tasks[$i] = @($c, $c.ConnectAsync("192.168.x.$i", 22)) }; Start-Sleep -Milliseconds 1500; foreach ($k in $tasks.Keys) { $c = $tasks[$k][0]; if ($c.Connected) { $hits += "192.168.x.$k" }; $c.Dispose() }; if ($hits.Count) { $hits -join "`n" } else { 'SSH 열린 장치 없음' }
```

공유기가 DHCP로 주소를 주면 Radxa 주소가 바뀔 수 있다. 실제로 몇 주 사이에 주소가 바뀌었다. 공유기에서 Radxa에 고정 주소(DHCP 예약)를 주는 게 편하다.

> ⚠️ **시행착오 — "호스트 키가 바뀌었다" 경고**
> - **증상:** 접속하려니 SSH가 경고를 띄우고 막았다.
> - **원인:** 예전에 같은 IP를 쓰던 다른 보드의 키가 PC에 남아 있었다.
> - **해결:** Radxa 화면에서 지문을 보고, PC에서 본 지문과 같으면 옛 기록을 지운 뒤 접속했다.
>
> ```bash
> ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub   # Radxa에서: 지문 확인
> ssh-keygen -R 192.168.x.x                          # PC에서: 옛 기록 지우기
> ```
> - **교훈:** 지문이 같은지 먼저 보고 지운다. 주소가 바뀌었을 때도 이 키로 같은 보드인지 확인할 수 있다.

---

## 4. I²C 켜고 HAT 내장 칩 확인

HAT의 40핀 3·5번(I²C3)에는 칩 세 개가 붙어 있다. 이 칩들이 응답하면 적층, 3.3 V, I²C, 납땜이 모두 정상이라는 뜻이다.

| 주소 | 칩 | 칩 ID (정상 값) |
|---|---|---|
| 0x18 | TLV320AIC3104 오디오 코덱 | (응답만 확인) |
| 0x19 | BMI088 가속도 | 0x1e |
| 0x68 | BMI088 자이로 | 0x0f |

**1단계: 도구 설치.**

```bash
sudo apt install -y i2c-tools
```

**2단계: I²C3 오버레이 켜기.**

```bash
sudo rsetup
```

메뉴는 키보드로만 움직인다. ↑↓ 이동, Enter 선택, Space 체크, Tab으로 `<OK>` 버튼, Esc 뒤로.

1. **Overlays** → 경고창은 Yes
2. **Manage overlays** (목록을 불러오느라 몇 초 걸린다)
3. **"Enable I2C3-M0"** 를 Space로 `[*]`. 비슷한 I2C1, I2C4는 건드리지 않는다
4. Tab → `<OK>` → Esc 여러 번

```bash
sudo reboot
```

**3단계: 확인.**

```bash
ls /dev/i2c-*
sudo i2cdetect -y 3
sudo i2cget -y 3 0x19 0x00     # 0x1e 가 나와야 한다
sudo i2cget -y 3 0x68 0x00     # 0x0f 가 나와야 한다
```

`i2cdetect` 표는 왼쪽 행 번호 + 위쪽 열 번호가 주소다. `10:` 행에 18·19, `60:` 행에 68이 보이면 정상이다. 아무것도 안 보이면 오버레이가 안 켜졌거나 HAT이 덜 꽂힌 것이고, 일부만 보이면 빠진 칩 쪽 납땜을 본다.

내 결과는 18, 19, 68이 모두 보였고 `20:` 행에 `UU`가 하나(0x22) 있었다. `UU`는 리눅스 드라이버가 이미 잡아 둔 주소라 검사를 건너뛰었다는 뜻이다. 무엇인지는 확인하지 않았고 동작에는 상관없었다.

**4단계(선택): HAT IMU 값 보기.** 보드에서 한 번 돌려 보는 진단은 파일로 만들기보다 붙여넣기 블록이 편하다. SSH 창에 통째로 붙여 넣으면 Radxa에 파일이 남지 않는다. `Ctrl+C`로 끝낸다.

```bash
sudo apt install -y python3-smbus
```

```bash
sudo python3 - <<'EOF'
import math, time
try:
    from smbus2 import SMBus
except ImportError:
    from smbus import SMBus
A, G = 0x19, 0x68
def s16(lo, hi):
    v = lo | (hi << 8); return v - 65536 if v > 32767 else v
with SMBus(3) as b:
    print("chip id acc 0x%02x (ok 0x1e)  gyro 0x%02x (ok 0x0f)" % (b.read_byte_data(A, 0), b.read_byte_data(G, 0)))
    b.write_byte_data(A, 0x7E, 0xB6); time.sleep(0.05); b.read_byte_data(A, 0)
    b.write_byte_data(A, 0x7C, 0x00); time.sleep(0.005)
    b.write_byte_data(A, 0x7D, 0x04); time.sleep(0.05)
    b.write_byte_data(A, 0x41, 0x01)
    b.write_byte_data(G, 0x0F, 0x00); time.sleep(0.05)
    print("   ax     ay     az  | |a|  |   gx      gy      gz   | roll pitch | temp   (Ctrl+C to stop)")
    try:
        while True:
            a = b.read_i2c_block_data(A, 0x12, 6); g = b.read_i2c_block_data(G, 0x02, 6); t = b.read_i2c_block_data(A, 0x22, 2)
            ax, ay, az = [s16(a[i], a[i+1]) / 32768 * 6 for i in (0, 2, 4)]
            gx, gy, gz = [s16(g[i], g[i+1]) / 32768 * 2000 for i in (0, 2, 4)]
            rt = (t[0] << 3) | (t[1] >> 5); rt = rt - 2048 if rt > 1023 else rt
            n = math.sqrt(ax*ax + ay*ay + az*az)
            roll = math.degrees(math.atan2(ay, az)); pitch = math.degrees(math.atan2(-ax, math.hypot(ay, az)))
            print("\r%+6.2f %+6.2f %+6.2f | %4.2f | %+7.1f %+7.1f %+7.1f | %+4.0f %+5.0f | %4.1fC " % (ax, ay, az, n, gx, gy, gz, roll, pitch, rt*0.125+23), end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\ndone")
EOF
```

가속도 ±6 g, 자이로 ±2000 °/s 설정이다. 가만히 두면 `|a|`가 약 1.00, 자이로는 0 근처여야 한다. 이 블록 자체를 돌린 기록은 남아 있지 않다. 다만 같은 레지스터 설정을 6장의 3D 뷰어 서버에 넣어 칩 ID(0x1E, 0x0F)와 값이 들어오는 것은 확인했다.

---

## 5. 몸통 IMU (LSM6DSV16X)

![SparkFun LSM6DSV16X](/images/2026-12-01-microdak/imu.webp)
*몸통 IMU로 쓴 SparkFun LSM6DSV16X 보드(뒷면). 양옆의 Qwiic 단자 둘은 전기적으로 같다.*

몸통 IMU는 완제품 Qwiic 보드를 샀다. 처음 계획은 HAT의 J7에 꽂는 것이었는데, 결론부터 말하면 **J5에 꽂아야 한다.** J7에서 막힌 과정도 남겨 둔다. 같은 함정에 빠질 사람이 있을 것 같다.

### 5-1. 처음 시도: J7을 소프트웨어 I²C로 (실패)

J7의 두 신호 핀은 40핀 21번(GPIO4_C5)과 24번(GPIO4_C6)이다. 하드웨어 I²C 핀이 아니라서, 두 핀을 소프트웨어 I²C(i2c-gpio)로 만드는 장치 트리 오버레이를 직접 만들었다.

**① dts를 쓰고 컴파일한다.** 부팅 설정은 아직 안 바뀐다.

```bash
mkdir -p ~/microdak && cat > ~/microdak/j7-i2c-gpio.dts <<'EOF'
/dts-v1/;
/plugin/;

/ {
	fragment@0 {
		target-path = "/";
		__overlay__ {
			i2c_j7: i2c-gpio-j7 {
				compatible = "i2c-gpio";
				sda-gpios = <&gpio4 22 6>;	/* GPIO4_C6 = 40핀 24번 = HAT J7-3 */
				scl-gpios = <&gpio4 21 6>;	/* GPIO4_C5 = 40핀 21번 = HAT J7-4 */
				i2c-gpio,delay-us = <2>;
				#address-cells = <1>;
				#size-cells = <0>;
				status = "okay";
			};
		};
	};
};
EOF
dtc -@ -I dts -O dtb -o ~/microdak/j7-i2c-gpio.dtbo ~/microdak/j7-i2c-gpio.dts && echo COMPILE_OK; which u-boot-update; grep -n fdtoverlays /boot/extlinux/extlinux.conf | head -3
```

**② 적용한다.** 이 Radxa는 `/boot/extlinux/extlinux.conf`의 `fdtoverlays` 줄로 오버레이를 건다. `rsetup`도 같은 방식이다. `u-boot-update`는 `/usr/sbin`에 있어서 일반 사용자 `which`로는 안 보인다. 원래 설정은 `.bak`으로 백업한다.

```bash
sudo cp /boot/extlinux/extlinux.conf /boot/extlinux/extlinux.conf.bak && sudo cp ~/microdak/j7-i2c-gpio.dtbo /boot/dtbo/ && ls -l /usr/sbin/u-boot-update && sudo u-boot-update && grep -n fdtoverlays /boot/extlinux/extlinux.conf
sudo reboot
```

**③ 확인한다.** 처음 명령은 맨 앞 `i2cdetect`에 `sudo`가 빠져 "명령 없음"으로 실패했다(`/usr/sbin`에 있다). 고친 명령이다.

```bash
sudo i2cdetect -l; B=$(sudo i2cdetect -l | grep -i gpio | cut -f1 | sed 's/i2c-//'); echo "J7 bus = $B"; sudo i2cdetect -y $B; sudo i2cget -y $B 0x6b 0x0f
```

새 버스가 생기지 않았다. 목록에는 원래 있던 `i2c-0`, `i2c-3`, `i2c-6`뿐이었다. 원인을 한 줄로 진단했다.

```bash
ls /proc/device-tree/ | grep -i gpio-j7; grep I2C_GPIO /boot/config-$(uname -r); find /lib/modules/$(uname -r) -name 'i2c-gpio*'; sudo dmesg | grep -i -E 'i2c-gpio|i2c_gpio|overlay' | tail -5
```

| 확인 | 결과 | 뜻 |
|---|---|---|
| 장치 트리에 `i2c-gpio-j7` | 있음 | 오버레이는 제대로 들어갔다 |
| `CONFIG_I2C_GPIO` | `is not set` | 커널에 소프트웨어 I²C 드라이버가 없다 |
| `i2c-gpio.ko` | 없음 | 따로 불러올 모듈도 없다 |

> ⚠️ **시행착오 — J7은 I²C 자리가 아니었다 (10월 19일)**
> - **증상:** 오버레이는 들어갔는데 J7용 I²C 버스가 생기지 않았다.
> - **원인:** 이 Radxa 커널에는 i2c-gpio 드라이버가 아예 없다. J7 핀은 UART9 기능만 있고 하드웨어 I²C 기능이 없다. 거슬러 올라가 보니, 참고한 다른 제작자 빌드에서 J7은 몸통 보드 IMU의 **UART** 신호를 받는 자리였다. "J7에 I²C IMU"는 9월에 내 사양서가 그 연결을 확인하지 않고 옮겨 적은 것이었다. 원본 MicroDuck은 몸통 IMU를 서보 버스 위의 ID 200 장치로 둔다.
> - **해결:** IMU를 하드웨어 I²C인 J5로 옮겼다(아래).
> - **교훈:** 같은 4핀 단자라도 그 핀이 UART인지 I²C인지 회로도에서 먼저 확인한다. 벤더 커널에는 i2c-gpio가 없을 수 있다.

### 5-2. J5로 옮기기

J5는 Radxa의 하드웨어 I²C(i2c-3)에 연결돼 있다. 4장에서 HAT 내장 칩을 본 바로 그 버스다. 핀 순서가 Qwiic과 같아 케이블을 옮겨 꽂기만 하면 된다.

| 확인 | 결과 |
|---|---|
| 핀 순서 | 1 GND · 2 3.3 V · 3 SDA · 4 SCL (Qwiic과 같음) |
| 주소 충돌 | 없음. 0x18, 0x19, 0x68(HAT) + 0x6B(몸통 IMU) + 0x29(ToF) |
| 전원 | 3.3 V, IMU 사양과 맞음 |

```bash
sudo poweroff        # 끄고 Qwiic 케이블을 J7 → J5로 옮김
```
```bash
sudo i2cdetect -y 3; sudo i2cget -y 3 0x6b 0x0f
```

18, 19, 68 옆에 **6b**가 새로 보였고, 칩 ID 레지스터(WHO_AM_I, 0x0F)는 **0x70**이 나왔다. LSM6DSV16X 고유값과 같다. 케이블, J5 핀 순서, 전원, I²C, IMU 칩까지 모두 정상이다.

쓸모없어진 J7 오버레이는 지운다. 마지막 줄 `fdtoverlays`에 `rk3568-i2c3-m0.dtbo` **하나만** 남으면 된다. 이 오버레이는 J5와 HAT IMU가 쓰니 꼭 남긴다.

```bash
sudo rm /boot/dtbo/j7-i2c-gpio.dtbo && sudo u-boot-update && grep -n fdtoverlays /boot/extlinux/extlinux.conf
```

### 5-3. ToF와 같이 쓰기, 선 다루기

J5는 하나뿐이고 원래 ToF 자리다. Qwiic 장치는 줄줄이 이을 수 있어서 **HAT J5 → ToF(머리) → 몸통 IMU** 순서로 잇는다. 최종 설계에서는 IMU 선을 ToF 보드 아래 핀 줄(GND·3V3·SDA·SCL)에 납땜하고, ToF의 Qwiic에서 HAT J5로 간다. ToF를 아직 안 달았으면 IMU를 J5에 바로 꽂아도 된다.

- 몸통까지 가는 I²C 선(조립 자세 기준 약 33 cm)은 **서보 전원선과 같이 묶지 않는다.**
- Qwiic 선 색: 검정 GND, 빨강 3.3 V, 파랑 SDA, 노랑 SCL.
- 통신 오류가 잦으면 SparkFun 보드 뒷면 풀업 점퍼를 끊는 방법이 있다(시도는 안 함).

### 5-4. 몸통 IMU 값 빠르게 보기

`i2cget`으로 0x70이 나왔으면 칩은 살아 있다. 값을 숫자로 보는 붙여넣기 블록도 4장 BMI088 블록과 같은 모양으로 만들 수 있지만, 나는 바로 다음 6장의 3D 뷰어로 넘어가 값을 확인했다. LSM6DSV16X 레지스터 설정은 6장 ②에 있다.

| 출력 | 정상 |
|---|---|
| 가속도 크기(세 축 합성) | 가만히 두면 약 1.00 g |
| 자이로 | 가만히 두면 0 근처 |
| 롤·피치 | 보드를 기울이는 방향대로 변함 |

---

## 6. IMU 3D 뷰어 — 기울이면 로봇 모델이 따라 기운다

숫자만 보면 축 방향이 맞는지 감이 안 온다. 그래서 IMU 값으로 로봇 3D 모델을 실시간으로 움직이는 화면을 만들었다. 구성은 세 조각이다.

| 조각 | 어디서 | 하는 일 |
|---|---|---|
| `imu_stream.py` | Radxa | 몸통 IMU(0x6B)와 HAT IMU(0x19·0x68)를 읽어 자세(쿼터니언)를 계산하고, 포트 8766에서 SSE로 보낸다 |
| `build_model.py` | PC | 시뮬레이션 모델의 보이는 부품을 `model.json`·`model.bin`으로 바꾼다(부품 109개) |
| `index.html` | PC 브라우저 | three.js 뷰어. SSE를 받아 몸통 전체와 머리를 따로 돌린다 |

SSE(Server-Sent Events)는 서버가 HTTP 연결 하나로 데이터를 계속 흘려보내는 방식이다. 브라우저의 `EventSource` 한 줄로 받을 수 있어 웹소켓보다 간단하다.

**실행 순서.**

```bash
scp imu_stream.py radxa@192.168.x.x:~/microdak/     # PC에서
```
```bash
sudo python3 ~/microdak/imu_stream.py               # Radxa에서
```

"자이로 영점 잡는 중"이 나오는 2초 동안 IMU를 가만히 둔다. "송신 시작"이 나오면 PC에서 뷰어를 열고 [연결]을 누른다. 서버 전체는 240줄이고, 핵심만 싣는다.

> ⚠️ **시행착오 — smbus2도 없고 apt도 안 됐다**
> - **증상:** 서버를 켜자 `smbus2`가 없다고 나왔다. `sudo apt install -y python3-smbus`도 Radxa의 DNS 문제로 실패했다.
> - **원인:** 패키지가 깔려 있지 않았고, 그 시점에 Radxa가 인터넷 주소를 찾지 못했다(DNS 문제는 아직 그대로다).
> - **해결:** 파이썬 표준 라이브러리 `ctypes`로 `/dev/i2c-3`에 `I2C_RDWR` ioctl을 직접 보내게 바꿨다. 구조체 크기(i2c_msg 16바이트, buf 오프셋 8, rdwr 16바이트, 64비트 리눅스)는 PC에서 먼저 확인했다.
> - **교훈:** 보드에서 도는 진단 스크립트는 패키지 없이도 돌게 만들어 둔다.

**① smbus가 없을 때 쓰는 I²C 접근.** smbus2 → smbus → 이 클래스 순서로 고른다.

```python
class _Msg(ctypes.Structure):          # linux/i2c.h struct i2c_msg
    _fields_ = [("addr", ctypes.c_uint16), ("flags", ctypes.c_uint16),
                ("len", ctypes.c_uint16), ("buf", ctypes.POINTER(ctypes.c_uint8))]

class _RdWr(ctypes.Structure):         # linux/i2c-dev.h struct i2c_rdwr_ioctl_data
    _fields_ = [("msgs", ctypes.POINTER(_Msg)), ("nmsgs", ctypes.c_uint32)]

class _DevSMBus:
    """smbus 패키지가 없을 때 /dev/i2c-N 에 I2C_RDWR ioctl로 직접 접근한다 (표준 라이브러리만 사용)."""
    I2C_RDWR, I2C_M_RD = 0x0707, 0x0001

    def __init__(self, bus):
        self.fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)

    # (__enter__/__exit__ 는 생략)

    def _xfer(self, addr, wr, rlen):
        u8p = ctypes.POINTER(ctypes.c_uint8)
        wbuf = (ctypes.c_uint8 * len(wr))(*wr)
        msgs = [_Msg(addr, 0, len(wr), ctypes.cast(wbuf, u8p))]
        rbuf = (ctypes.c_uint8 * rlen)() if rlen else None
        if rlen:
            msgs.append(_Msg(addr, self.I2C_M_RD, rlen, ctypes.cast(rbuf, u8p)))
        arr = (_Msg * len(msgs))(*msgs)
        fcntl.ioctl(self.fd, self.I2C_RDWR, _RdWr(arr, len(msgs)))
        return list(rbuf) if rlen else None

    def read_byte_data(self, addr, reg):
        return self._xfer(addr, [reg], 1)[0]

    def write_byte_data(self, addr, reg, val):
        self._xfer(addr, [reg, val], 0)

    def read_i2c_block_data(self, addr, reg, n):
        return self._xfer(addr, [reg], n)

try:
    from smbus2 import SMBus
except ImportError:
    try:
        from smbus import SMBus
    except ImportError:
        SMBus = _DevSMBus
```

**② LSM6DSV16X 설정.** WHO_AM_I가 0x70이 아니면 바로 멈춘다.

```python
def setup(b):
    who = b.read_byte_data(ADDR, 0x0F)
    if who != 0x70:
        raise SystemExit(f"WHO_AM_I 0x{who:02x} (정상 0x70). 배선과 주소를 확인할 것")
    b.write_byte_data(ADDR, 0x12, 0x01)   # CTRL3: 소프트 리셋
    time.sleep(0.05)
    b.write_byte_data(ADDR, 0x12, 0x44)   # CTRL3: BDU + 주소 자동 증가
    b.write_byte_data(ADDR, 0x17, 0x01)   # CTRL8: 가속도 ±4g
    b.write_byte_data(ADDR, 0x15, 0x04)   # CTRL6: 자이로 ±2000dps
    b.write_byte_data(ADDR, 0x10, 0x07)   # CTRL1: 가속도 240Hz
    b.write_byte_data(ADDR, 0x11, 0x07)   # CTRL2: 자이로 240Hz
    time.sleep(0.1)
```

**③ 자세 추정: Mahony 필터.** 자이로를 적분해 자세를 돌리고, 가속도로 본 "아래" 방향과의 차이만큼 조금씩 바로잡는다. 세게 흔들려 가속도 크기가 0.5~1.5 g를 벗어나면 보정을 건너뛴다.

```python
def mahony(q, a, g, dt, kp=1.5):
    """자이로 적분 + 가속도로 기울기 보정. q = 센서 → 세계(z 위) 회전 [w, x, y, z]."""
    w, x, y, z = q
    gx, gy, gz = g
    ax, ay, az = a
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if 0.5 < n < 1.5:                                   # 세게 흔들릴 때는 보정 생략
        ax, ay, az = ax / n, ay / n, az / n
        vx = 2 * (x * z - w * y)
        vy = 2 * (w * x + y * z)
        vz = w * w - x * x - y * y + z * z
        gx += kp * (ay * vz - az * vy)
        gy += kp * (az * vx - ax * vz)
        gz += kp * (ax * vy - ay * vx)
    h = 0.5 * dt
    w2 = w + h * (-x * gx - y * gy - z * gz)
    x2 = x + h * (w * gx + y * gz - z * gy)
    y2 = y + h * (w * gy - x * gz + z * gx)
    z2 = z + h * (w * gz + x * gy - y * gx)
    n = math.sqrt(w2 * w2 + x2 * x2 + y2 * y2 + z2 * z2)
    return [w2 / n, x2 / n, y2 / n, z2 / n]
```

PC에서 단위 검산을 먼저 했다. 30° 기울인 가속도에서 30°로 수렴하고, 자이로 90 °/s를 1초 적분하면 정확히 90°가 나왔다.

**④ SSE로 보내기.** 표준 `http.server`만 쓴다. 초당 30번 현재 상태를 JSON 한 줄로 흘린다.

```python
    def do_GET(self):
        if self.path.startswith("/imu"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            try:
                while True:
                    with lock:
                        msg = json.dumps(state)
                    self.wfile.write(("data: " + msg + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(1 / 30)
            except (BrokenPipeError, ConnectionResetError):
                return
```

**⑤ 브라우저 쪽.** `EventSource`로 받아 모델에 쿼터니언을 넣는다.

```javascript
  es = new EventSource(`http://${host}/imu`);
  es.onopen = () => { $("st").textContent = "연결됨"; $("st").className = "status ok" };
  qHeadMount = null; qYawZero.identity();                       // 새로 연결하면 기준을 다시 잡는다
  es.onmessage = ev => {
    const d = JSON.parse(ev.data);
    if (d.ok) { apply(d); $("st").textContent = "연결됨"; $("st").className = "status ok" }
    else $("st").textContent = "연결됨 · IMU 영점 잡는 중";
  };
```

**결과.** 두 IMU를 같이 읽어 약 130회/초가 나왔다. 몸통 IMU를 수평으로 두면 롤 1.2°, 피치 −0.2°, 가속도 Z 1.01 g였다. 몸통 IMU는 모델 전체를, HAT IMU는 몸통 기준으로 머리만 돌린다.

- **장착 방향:** 몸통 IMU를 붙인 방향에 맞춰 화면의 "로봇 앞(+X) =", "로봇 위(+Z) =" 칸을 고른다. 보드에 인쇄된 X·Y 화살표를 보면 된다.
- **머리 기준 잡기:** HAT은 머리 안에 세워져 있어 센서 축이 몸통과 다르다. 로봇을 똑바로 세우고 머리를 정면에 둔 채 [지금 자세를 기준으로]를 누르면, 그 순간을 중립으로 보고 머리 IMU 장착 방향을 `qHeadMount = qh⁻¹·qb·Mb`로 계산한다. 누르기 전에는 머리 각도가 엉뚱하게(55°, −3°, 47° 같은 값) 보이는 게 정상이다.
- **요(방향) 드리프트:** 요는 자이로 적분이라 시간이 지나면 조금씩 돈다. 그때 기준 버튼을 다시 누른다.

---

## 7. 전원·서보 버스 결선 (최종형)

### 7-1. J13 = 전원, J14 = 서보 버스

J13과 J14는 원래 같은 서보 포트(1 GND · 2 +BATT · 3 DATA)라서 어느 쪽을 무엇에 써도 전기적으로는 같다. MicroDak은 이렇게 나눴다.

| 커넥터 | 납땜한 것 | 용도 |
|---|---|---|
| **J13** | JST PH 2핀 세로 헤더 (1·2번 패드) | **배터리 전원 입력.** 3번(DATA)은 비운다 |
| **J14** | JST B3B-EH-A | **서보 버스.** GND·+BATT·DATA 3가닥 → 3P 확장보드 |

PH는 핀 간격이 2.0 mm, J13 구멍은 EH용 2.5 mm라 간격이 다르다. 납땜 전에 실물로 맞춰 볼 것.

```
배터리(NP-F550 2S) ─ 접점 기판 CN2(PH 2P)
     + ──→ 토글 스위치(COM → 한쪽 끝 단자) ──→ HAT J13 2번 (+BATT)
     − ─────────────── (스위치 안 거침) ──────→ HAT J13 1번 (GND)

HAT 안:  +BATT ─┬→ AP63205 5 V(약 2 A) → LM5050 역류 방지 → 40핀 2·4번 → Radxa
                └→ J14 2번 (배터리 전압 그대로)

HAT J14 (EH 3P) ──→ 3P 확장보드 P1
                      P2 → 오른다리 (ID 10~14)
                      P3 → 목·머리 (ID 30~34)
                      P4 → 왼다리 (ID 20~24)
```

- **토글 스위치:** 가운데 단자(COM)에 배터리 +, 끝 단자 하나에 J13 쪽 +, 나머지 끝 단자는 비운다. GND는 스위치를 거치지 않는다.
- **서보 통신:** HAT의 서보 버스는 Radxa UART2(`/dev/ttyS2`, 40핀 8·10번)로 나간다. 포트 설정과 모터 ID는 5편에서 다룬다.
- **배터리를 처음 꽂을 때:** 모터 선을 J14에서 빼 두고, 배터리를 켜서 J14 1번(GND)과 2번 사이가 **+7.4~8.4 V**인지 멀티미터로 본다. 배터리 전압이 보호 회로 없이 J14로 나가므로 극성이 뒤집히면 모터가 바로 상한다. 확인 뒤 끄고 모터를 꽂는다.
- **USB-C 충전기와 배터리를 동시에 꽂지 않는다.**

> 📌 **주의 — 서보 전류가 전부 HAT을 지난다**
> 이 구성에서는 서보 15개의 전류가 모두 J13(PH, 핀당 약 2 A)과 J14(EH, 약 3 A)를 지난다. 걸을 때 순간 전류는 약 8.5 A로 계산돼 커넥터 정격을 넘는다. 원래 참고한 배선은 배터리 → 10 A 퓨즈 → 주 스위치 → 허브로 굵은 선(16 AWG)을 직접 납땜하고, 서보 줄 끝에서 HAT을 받는 구조다. 걷기 시험 전에는 그렇게 굵은 주 전원선을 확장보드에 직접 다는 편이 안전하다. 지금 구성에는 퓨즈가 없다. 토글 스위치(5 A)도 서보가 한꺼번에 힘을 쓰면 넘을 수 있으니 처음 걸 때 스위치가 뜨거워지는지 본다.

XL330의 공식 정격은 3.7~6.0 V인데 이 배선은 배터리 전압(공칭 7.4 V, 만충 최대 8.4 V)을 서보에 그대로 넣는다. 전압을 어떻게 할지는 아직 정하지 않았고, 처음 힘을 넣었을 때 생긴 문제와 함께 7편에서 다룬다.

---

## 8. 전장 배치 (요약)

자리는 기구 설계에서 정했고, 자세한 조립 순서와 선 길이는 4편에서 다룬다. 여기서는 어디에 무엇이 들어가는지만 적는다.

| 부품 | 자리 | 메모 |
|---|---|---|
| Radxa + HAT | 머리 안 전자 프레임, 적층 | 뒤쪽 머리 모터 받침에서 HAT C19(높이 7.7 mm)·J13·J14 플러그 자리를 조금 깎음 |
| 카메라 (IMX219-77) | 머리 앞, 렌즈 홀더 | FFC로 Radxa CSI |
| ToF (VL53L5CX, 25.4 mm 보드) | 머리 아래 껍데기 시야 구멍 뒤, ToF 받침 | 오른쪽 Qwiic 사용(왼쪽은 선이 렌즈 앞을 가로지름) |
| 배터리 (70.6×38.5×22.8 mm) | 몸통 안에 세워서, 단자 끝이 위 | 등쪽 혹으로 공간 확보 |
| 토글 스위치 | 엉덩이 아래 껍데기 바닥, Ø6.8 구멍 | 손잡이 뒤쪽 보호 날개 |
| 3P 확장보드 | 목 바로 아래 몸통 안, 포트가 뒤로 | 32.5×10.5 mm |
| 몸통 IMU | 골반 가운데 세로 벽 앞면, Qwiic이 좌우로 | 2.5 mm 양면 폼테이프, 선은 골반 베어링판 Ø6 구멍으로 |

> ⚠️ **시행착오 — 커넥터 높이를 두 배로 잡았다 (10월 27일)**
> - **증상:** 3D 설계에서 HAT 커넥터가 뒤쪽 머리 모터 받침에 닿는다고 나왔다.
> - **원인:** PH 커넥터 높이를 데이터시트 결합 높이 8.0 mm에 선 꺾임 3 mm를 더해 11 mm로 잡았다. 실물 사진에서 핀 간격 2.0 mm를 자로 삼아 재 보니, 꽂은 상태로 기판 면에서 **약 6.2 mm**였고 선은 하우징 끝에서 바로 빠졌다.
> - **해결:** 6.2 mm로 고치자 J13 플러그와 머리 모터 받침 사이에 1.0 mm가 남았다. J14(EH, 꽂은 높이 8.1 mm)는 받침에 0.3 mm 여유로 작은 홈을 냈다.
> - **교훈:** 커넥터 높이는 데이터시트 최대값에 여유를 얹지 말고 실물로 잰다.

---

## 확인 체크리스트

다음 편으로 넘어가기 전에 확인한다.

- [ ] J13 1번(네모) ↔ 2번 저항이 수 kΩ 이상 또는 `0.L`로 올라간다
- [ ] HAT만 전류 제한해서 켰을 때 40핀 2번 ↔ 6번이 약 5 V다
- [ ] Radxa가 충전기(OTG 포트)로 하트비트 LED를 깜빡이며 부팅하고, SSH로 접속된다
- [ ] 기본 비밀번호를 바꿨다
- [ ] `extlinux.conf`의 `fdtoverlays`에 `rk3568-i2c3-m0.dtbo` 하나만 있다
- [ ] `sudo i2cdetect -y 3`에 18, 19, 68, 6b가 보인다 (ToF를 달면 29도)
- [ ] `i2cget`으로 0x6b 0x0f = 0x70, 0x19 0x00 = 0x1e, 0x68 0x00 = 0x0f
- [ ] 배터리로 켰을 때 J14 1번 ↔ 2번이 + 극성으로 7~8 V대다
- [ ] 충전기와 배터리를 동시에 꽂지 않는다

---

이전 편: [2 3D 설계와 출력](/posts/microdak-02-design-print/) · 다음 편: [4 조립과 배선](/posts/microdak-04-assembly/)

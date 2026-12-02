"""
skeleton_utils.py
판정 파트 공통 함수 (정규화 / 가려진 관절 보간 / 창 자르기)
학습 쪽(분류기)과 판정 쪽이 같은 정규화를 쓰도록 이 파일 하나를 같이 import 해서 사용.

좌표 규칙
- 입력 seq: (T, 17, 3) = 프레임 수, COCO 17 관절, [x, y, conf]  (픽셀 좌표)
- 이미지 y축은 아래로 갈수록 커짐
"""
import numpy as np

# ---------------------------------------------------------------
# COCO 17 관절 번호
# ---------------------------------------------------------------
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
NOSE, L_SH, R_SH, L_HIP, R_HIP = 0, 5, 6, 11, 12

# 키(신장) 계산용 뼈 사슬: 코-어깨-골반-무릎-발목
# 세로 길이로 키를 재면 누웠을 때 값이 틀어지므로, 자세와 무관한 뼈 길이 합을 사용
LEFT_CHAIN = [(0, 5), (5, 11), (11, 13), (13, 15)]
RIGHT_CHAIN = [(0, 6), (6, 12), (12, 14), (14, 16)]

CONF_TH = 0.3   # 이 값보다 신뢰도가 낮은 관절은 '안 보임'으로 처리


# ---------------------------------------------------------------
# 키(신장) 계산
# ---------------------------------------------------------------
def body_height(k, conf_th=CONF_TH):
    """한 프레임 (17,3) 에서 뼈 길이 합으로 키를 계산. 계산 불가면 NaN."""
    lens = []
    for chain in (LEFT_CHAIN, RIGHT_CHAIN):
        if all(k[a, 2] >= conf_th and k[b, 2] >= conf_th for a, b in chain):
            lens.append(sum(np.linalg.norm(k[a, :2] - k[b, :2]) for a, b in chain))
    return float(np.mean(lens)) if lens else np.nan


def sequence_height(seq, conf_th=CONF_TH, fallback=None):
    """시퀀스 전체에서 키의 중앙값. 전부 계산 불가면 fallback(예: 박스 높이 중앙값) 사용."""
    hs = np.array([body_height(k, conf_th) for k in seq])
    h = np.nanmedian(hs) if np.isfinite(hs).any() else np.nan
    if not np.isfinite(h) or h <= 0:
        h = fallback if fallback is not None else np.nan
    return h


# ---------------------------------------------------------------
# 가려진 관절 보간
# ---------------------------------------------------------------
def interpolate(seq, conf_th=CONF_TH, max_gap=10):
    """
    신뢰도가 낮은 관절 중 '짧게 빈 구간'(max_gap 프레임 이하)만 앞뒤 값으로 선형 보간.
    긴 구간은 지어내지 않고 그대로 둠 (conf 는 원래 값 유지).

    반환
    - out: 보간된 (T,17,3)
    - filled: (T,17) 보간으로 채운 위치
    - missing: (T,17) 보간 후에도 비어 있는 위치
    """
    out = seq.copy().astype(np.float32)
    T = len(out)
    t = np.arange(T)
    filled = np.zeros((T, 17), dtype=bool)

    for j in range(17):
        ok = out[:, j, 2] >= conf_th
        if ok.sum() < 2:
            continue
        i = 0
        while i < T:
            if ok[i]:
                i += 1
                continue
            s = i
            while i < T and not ok[i]:
                i += 1
            gap = i - s
            # 앞뒤에 보이는 프레임이 모두 있고, 짧은 구간일 때만 채움
            if s > 0 and i < T and gap <= max_gap:
                for c in range(2):
                    out[s:i, j, c] = np.interp(t[s:i], t[ok], out[ok, j, c])
                filled[s:i, j] = True

    visible = out[:, :, 2] >= conf_th
    missing = ~(visible | filled)
    return out, filled, missing


# ---------------------------------------------------------------
# 정규화
# ---------------------------------------------------------------
def normalize(seq, height=None, origin="first", missing=None):
    """
    (T,17,3) 픽셀 좌표 -> 키 단위 좌표
    - origin="first": 첫 프레임 골반 중심을 원점으로 (넘어질 때 아래로 이동하는 정보 유지)
      ※ 매 프레임 골반을 빼면 낙상의 '하강 이동'이 사라지므로 사용하지 않음
    - 키(height): 뼈 길이 합 기준. 넘겨주지 않으면 시퀀스에서 계산
    - missing 위치는 좌표를 0 으로 둠 (conf 도 0)

    반환: norm (T,17,3), height, origin_xy
    """
    if height is None:
        height = sequence_height(seq)
    if not np.isfinite(height) or height <= 0:
        raise ValueError("키를 계산할 수 없습니다 (관절이 거의 안 보이는 시퀀스).")

    pelvis = (seq[:, L_HIP, :2] + seq[:, R_HIP, :2]) / 2
    if origin == "first":
        # 첫 프레임 골반이 안 보이면 처음으로 보이는 프레임 사용
        vis = (seq[:, L_HIP, 2] >= CONF_TH) & (seq[:, R_HIP, 2] >= CONF_TH)
        idx = int(np.argmax(vis)) if vis.any() else 0
        origin_xy = pelvis[idx]
    else:
        raise ValueError("origin 은 'first' 만 지원")

    norm = seq.copy().astype(np.float32)
    norm[:, :, :2] = (seq[:, :, :2] - origin_xy) / height
    if missing is not None:
        norm[missing, :2] = 0.0
        norm[missing, 2] = 0.0
    return norm, float(height), origin_xy


# ---------------------------------------------------------------
# 분류기 입력용 창 자르기 (창 길이/간격은 학습 담당과 합의 후 수정)
# ---------------------------------------------------------------
WINDOW = 60   # 2초 (30fps 기준)  [합의 필요]
STRIDE = 15   # 0.5초              [합의 필요]


def make_windows(norm, window=WINDOW, stride=STRIDE):
    """(T,17,3) -> (N, 3, window, 17, 1)  = 분류기 입력 (C, T, V, M) 형태"""
    T = len(norm)
    if T < window:
        pad = np.zeros((window - T, 17, 3), dtype=norm.dtype)
        norm = np.concatenate([norm, pad], axis=0)
        T = window
    starts = list(range(0, T - window + 1, stride))
    wins = np.stack([norm[s:s + window] for s in starts])      # (N, window, 17, 3)
    wins = wins.transpose(0, 3, 1, 2)[..., None]               # (N, 3, window, 17, 1)
    return wins, starts

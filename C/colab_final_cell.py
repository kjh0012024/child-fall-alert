# Colab (T4 GPU) cell: 9 LSTC runs. Needs colab_upload_*.zip in Drive CV/ (upfall_A09_yolo26 and data/ are already there).
# Safe to re-run after a disconnect: finished runs are skipped, partial ones resume.
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/CV
import glob
parts = sorted(glob.glob('colab_upload_*.zip'))
assert len(parts) == 4, parts
for z in parts:
    !unzip -o -q {z}
!pip install -q timm
![ -d /content/LSTC-MDA ] || git clone -q https://github.com/xiaobaoxia/LSTC-MDA /content/LSTC-MDA
import os, subprocess, torch
assert torch.cuda.is_available(), '런타임 > 런타임 유형 변경 > T4 GPU 를 선택하세요'
os.environ['LSTC_MDA_DIR'] = '/content/LSTC-MDA'
assert '--occ' in open('scripts/train_cls.py').read(), 'scripts/ 가 옛날 버전입니다'
for d, n in (('upfall_A09_yolo26', 428), ('train_mix_child', 1845)):
    got = len([f for f in os.listdir(f'{d}/poses') if f.endswith('.npz')])
    assert got == n, (d, got, n)
for s in range(3):
    for cond, data, occ in (('adult_occ', 'upfall_A09_yolo26', 0.5), ('mix', 'train_mix_child', 0), ('mix_occ', 'train_mix_child', 0.5)):
        out = f'runs_final/lstc_{cond}_s{s}'
        if os.path.exists(f'{out}/ext_preds.csv') and not os.path.exists(f'{out}/last.pt'):
            print('skip', out); continue
        falls = "data/fall_times_a09.csv 'data/A_02/evidence/*phase_QC.csv'" + (' train_mix_child/fall_times_child.csv' if data == 'train_mix_child' else '')
        print('start', out, flush=True)
        !python -u -W ignore scripts/train_cls.py {data} --model lstc --lr 3e-4 --binary --win 3 --stride 0.5 --epochs 30 --bs 64 --seed {s} --occ {occ} --out {out} --falls {falls} --ext data/A_02
        assert os.path.exists(f'{out}/ext_preds.csv'), f'{out} failed'
print('all 9 done')

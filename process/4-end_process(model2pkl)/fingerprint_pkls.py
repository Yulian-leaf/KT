# fingerprint_pkls.py
import sys, os, hashlib, pandas as pd, numpy as np, torch
from itertools import combinations

def tensor_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().to(torch.float32).contiguous()
    return t.numpy().astype('<f4', copy=False).tobytes()  # 小端+float32保证稳定

def file_fingerprint(path, only_valid=True):
    df = pd.read_pickle(path).sort_values('student_id')
    h = hashlib.blake2b(digest_size=16, person=b'code_emb_v1')
    elems = 0
    for _, row in df.iterrows():
        ce: torch.Tensor = row['code_emb']
        m: torch.Tensor = row['mask'].view(-1).bool()
        if only_valid:
            ce = ce[~m]  # 只取有效步
        h.update(tensor_bytes(ce))
        h.update(np.array(ce.shape, dtype='<i8').tobytes())  # 编码形状，防止维度碰撞
        elems += ce.numel()
    return h.hexdigest(), elems, len(df)

if __name__ == "__main__":
    paths = sys.argv[1:]
    fps = {}
    for p in paths:
        fp, n_elem, n_students = file_fingerprint(p)
        print(f"{p}\n  code_emb_fp={fp}  elems={n_elem}  students={n_students}")
        fps[p] = fp
    for a, b in combinations(paths, 2):
        print(f"cmp {os.path.basename(a)} vs {os.path.basename(b)}: {'SAME' if fps[a]==fps[b] else 'DIFF'}")

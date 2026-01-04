import subprocess
import sys

files = [
    # "/data/YCH/process/3-finetuning/codeemb/3fc_spiltdataset_bottleneck.py",
    "/data/YCH/process/4-end_process(model2pkl)/old/fc3_load/end_process_codeemb_dev_yx.py",
    "/data/YCH/IICE_PKT/IICE_PKT_5_flod_train_codeemb.py",
    # "/data/YCH/IICE_PKT/IICE_PKT_5_flod_train_codeemb.py",
]

for f in files:
    print(f"\n===== Running {f} =====")
    ret = subprocess.run([sys.executable, f])
    if ret.returncode != 0:
        print(f"❌ {f} 出错，中止")
        sys.exit(1)
    print(f"===== Finished {f} =====")

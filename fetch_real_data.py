# -*- coding: utf-8 -*-
"""
fetch_real_data.py —— 下载公开真实雷达数据集 RadIOCD 并提取样例 CSV。

数据出处：RadIOCD（TI IWR1443Boost 实测室内点云，Scientific Data 2024）
  论文：https://www.nature.com/articles/s41597-024-03678-2
  数据：https://zenodo.org/records/10731407  （RadIOCD.zip，约 82 MB）
  代码：https://github.com/ounospanas/RadIOCD

功能：断点续传下载 RadIOCD.zip 到临时目录 -> 提取 2 个样例 CSV 到
data/real/radiocd/（subject_1/env_1 下 human 与 wall 各 1 个）-> 删除临时 zip。
已提取过则跳过下载直接提示。

运行：python fetch_real_data.py
"""

import os
import time
import zipfile
import urllib.request

URL = "https://zenodo.org/records/10731407/files/RadIOCD.zip"
ZIP_TEMP = os.path.join(os.environ.get("TEMP", "."), "RadIOCD.zip")
DEST = os.path.join("data", "real", "radiocd")
# (目录前缀, 提取个数)
PICKS = [("dataset/subject_1/env_1/human/", 1), ("dataset/subject_1/env_1/wall/", 1)]
CHUNK = 1024 * 256
MAX_RETRY = 10


def download_with_resume():
    """断点续传下载：已有部分文件则用 Range 头接着下，中断自动重试。"""
    for attempt in range(1, MAX_RETRY + 1):
        done = os.path.getsize(ZIP_TEMP) if os.path.exists(ZIP_TEMP) else 0
        req = urllib.request.Request(URL)
        if done:
            req.add_header("Range", "bytes={}-".format(done))
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                # 服务器不支持 Range 时会返回 200 全量：重新从头写
                mode = "ab" if (done and resp.status == 206) else "wb"
                if mode == "wb":
                    done = 0
                total = resp.headers.get("Content-Length")
                total = int(total) + done if total else None
                with open(ZIP_TEMP, mode) as f:
                    while True:
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                if total is None or done >= total:
                    print("下载完成：{:.1f} MB".format(done / 1e6))
                    return True
        except Exception as exc:
            print("第 {} 次尝试中断（{}），已下载 {:.1f} MB，2 秒后续传...".format(
                attempt, exc, done / 1e6))
            time.sleep(2)
    return False


def extract_samples():
    """从 zip 中按 PICKS 规则提取样例 CSV 到项目目录。"""
    os.makedirs(DEST, exist_ok=True)
    got = []
    with zipfile.ZipFile(ZIP_TEMP) as zf:
        for prefix, num in PICKS:
            names = [n for n in zf.namelist()
                     if n.startswith(prefix) and n.endswith(".csv")][:num]
            for name in names:
                out = os.path.join(DEST, os.path.basename(name))
                with zf.open(name) as src, open(out, "wb") as dst:
                    dst.write(src.read())
                got.append(out)
                print("已提取：{} -> {}".format(name, out))
    return got


def main():
    """已有样例则提示；否则下载、提取并清理临时 zip。"""
    existing = [f for f in os.listdir(DEST) if f.endswith(".csv")] if os.path.isdir(DEST) else []
    if existing:
        print("data/real/radiocd 已有 {} 个真实 CSV，无需重复下载：".format(len(existing)))
        for f in existing:
            print("  - {}".format(f))
        print("如需更多序列：删除本目录文件后重跑，或手动从 Zenodo 下载解压。")
        return
    print("开始下载 RadIOCD.zip（约 82MB，断点续传）...")
    if not download_with_resume():
        raise SystemExit("下载失败：请检查网络后重跑 python fetch_real_data.py（会自动续传）")
    got = extract_samples()
    os.remove(ZIP_TEMP)
    print("完成：{} 个真实 CSV 已就绪，临时 zip 已删除。".format(len(got)))
    print("引用：Kasnesis et al., Scientific Data 11, 842 (2024); Zenodo:10731407")


if __name__ == "__main__":
    main()

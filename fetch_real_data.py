import os
import time
import zipfile
import urllib.request

URL = "https://zenodo.org/records/10731407/files/RadIOCD.zip"
ZIP_TEMP = os.path.join(os.environ.get("TEMP", "."), "RadIOCD.zip")
DEST = os.path.join("data", "real", "radiocd")
PICKS = [("dataset/subject_1/env_1/human/", 1), ("dataset/subject_1/env_1/wall/", 1)]
CHUNK = 1024 * 256
MAX_RETRY = 10


def download_with_resume():
    for attempt in range(1, MAX_RETRY + 1):
        done = os.path.getsize(ZIP_TEMP) if os.path.exists(ZIP_TEMP) else 0
        req = urllib.request.Request(URL)
        if done:
            req.add_header("Range", "bytes={}-".format(done))
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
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
    existing = [f for f in os.listdir(DEST) if f.endswith(".csv")] if os.path.isdir(DEST) else []
    if existing:
        print("data/real/radiocd 已有 {} 个真实 CSV，无需重复下载：".format(len(existing)))
        for f in existing:
            print("  - {}".format(f))
        return
    print("开始下载 RadIOCD.zip（约 82MB，断点续传）...")
    if not download_with_resume():
        raise SystemExit("下载失败：请检查网络后重跑 python fetch_real_data.py（会自动续传）")
    got = extract_samples()
    os.remove(ZIP_TEMP)
    print("完成：{} 个真实 CSV 已就绪，临时 zip 已删除。".format(len(got)))


if __name__ == "__main__":
    main()
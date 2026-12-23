import importlib
import sys
import time

from tests._util import summary

SECTIONS = [
    ("TLV 协议解析", "tests.test_tlv"),
    ("数据清洗与异常检测", "tests.test_process"),
    ("DBSCAN 聚类", "tests.test_cluster"),
    ("微多普勒与分类", "tests.test_micro"),
    ("GUI 核心逻辑", "tests.test_gui"),
    ("C/Python 阈值一致性", "tests.test_c_consistency"),
]


def main():
    start = time.perf_counter()
    crashed = []
    for title, module in SECTIONS:
        print("\n" + "=" * 60)
        print("== {}".format(title))
        print("=" * 60)
        try:
            importlib.import_module(module).run()
        except Exception as exc:
            crashed.append(title)
            print("[FAIL] {} 模块运行异常：{}: {}".format(title, type(exc).__name__, exc))
    passed, total, failed = summary()
    print("\n" + "=" * 60)
    print("自检汇总：{}/{} 项通过，用时 {:.1f} s".format(passed, total, time.perf_counter() - start))
    for name in failed:
        print("  未通过：{}".format(name))
    for name in crashed:
        print("  模块异常：{}".format(name))
    ok = passed == total and not crashed
    print("自检结果：{}".format("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

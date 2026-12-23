RESULTS = []


def check(name, ok, detail=""):
    ok = bool(ok)
    RESULTS.append((name, ok, detail))
    print("[{}] {}{}".format("PASS" if ok else "FAIL", name, ("  " + str(detail)) if detail else ""))
    return ok


def skip(name, reason):
    print("[SKIP] {}  {}".format(name, reason))


def info(text):
    print("[INFO] {}".format(text))


def summary():
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = [name for name, ok, _ in RESULTS if not ok]
    return passed, len(RESULTS), failed

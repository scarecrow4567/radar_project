RESULTS = []

REAL_FILES = {
    "human": "moving_1681309012.4207432.csv",
    "wall": "moving_1681230144.2696714.csv",
}


def load_real(name="human"):
    import os

    import process_data as P
    import radar_source

    path = os.path.join(radar_source.REAL_DIR, REAL_FILES[name])
    df, meta = radar_source.load_radiocd(path)
    df = P.clean_df(df, subset=radar_source.CORE_COLUMNS, verbose=False)
    df, clutter = P.filter_clutter(df, verbose=False)
    return df, clutter


def load_sim():
    import os

    import process_data as P
    import radar_source

    df, _ = radar_source.load_sim(os.path.join("data", "radar_data.csv"))
    return P.clean_df(df, verbose=False)


def raises(exc_type, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except exc_type as exc:
        return str(exc)
    except Exception as exc:
        return "WRONG_EXC:{}:{}".format(type(exc).__name__, exc)
    return "NO_EXC"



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

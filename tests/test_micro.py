import contextlib
import io
import os
import tempfile

import numpy as np
import pandas as pd

import cluster_analysis as C
import micro_doppler as M
from tests._util import check, info, raises, skip


def _t(n, fs=10.0):
    return np.arange(n) / fs


def _synth(n_person=1, n_vehicle=1, n_static=1, frames=30, seed=3):
    df = M.synth_dataset(n_person=n_person, n_vehicle=n_vehicle, n_static=n_static,
                         seed=seed, frames=frames)
    return C.add_cluster_labels(df, eps=M.EPS, min_samples=M.MIN_SAMPLES, window=M.WINDOW)


def _with_truth(df):
    truth = df[df["cluster_id"] >= 0].groupby("cluster_id")["truth"].first()
    feats = M.cluster_features(df)
    feats["truth"] = feats["cluster_id"].map(truth)
    feats["pred"] = feats.apply(lambda r: M.classify(r)[0], axis=1)
    return feats


def run():
    t30, t60 = _t(30), _t(60)
    check("gait_score：1.8Hz 正弦（30 帧）显著周期",
          M.gait_score(t30, -5 + 1.6 * np.sin(2 * np.pi * 1.8 * t30)) >= 0.8)
    noisy = [M.gait_score(t60, 0.8 * np.sin(2 * np.pi * 1.8 * t60)
                          + np.random.default_rng(s).normal(0, 0.3, 60)) for s in range(5)]
    check("gait_score：含噪正弦（幅值 0.8/噪声 0.3）5 组均 >= 0.4", all(v >= 0.4 for v in noisy),
          "实际={}".format([round(v, 3) for v in noisy]))
    check("gait_score：周期脉冲串（周期 0.8 s）>= 0.8",
          M.gait_score(t60, np.exp(-0.5 * (((np.arange(60) % 8) - 4) / 1.0) ** 2)) >= 0.8)
    noise = [M.gait_score(_t(n), np.random.default_rng(s).normal(0, 1, n))
             for n in (30, 100) for s in range(5)]
    check("gait_score：白噪声 N=30/100 共 10 组均不误判", all(v == 0.0 for v in noise),
          "实际={}".format([round(v, 3) for v in noise]))
    check("gait_score：单个高斯凸起（宽/窄）不误判",
          M.gait_score(_t(40), np.exp(-0.5 * ((np.arange(40) - 20) / 5.0) ** 2)) == 0.0
          and M.gait_score(_t(40), np.exp(-0.5 * ((np.arange(40) - 20) / 2.0) ** 2)) == 0.0)
    check("gait_score：线性趋势不误判", M.gait_score(_t(40), 0.3 * np.arange(40)) == 0.0)
    check("gait_score：0.3Hz 慢周期（步频带外）不误判",
          M.gait_score(t60, np.sin(2 * np.pi * 0.3 * t60)) == 0.0)
    check("gait_score：常数/短序列/全 NaN 返回 0",
          M.gait_score(_t(40), np.ones(40)) == 0.0
          and M.gait_score(_t(6), np.arange(6.0)) == 0.0
          and M.gait_score(_t(20), np.full(20, np.nan)) == 0.0)
    ti = np.sort(np.random.default_rng(1).uniform(0, 3, 45))
    check("gait_score：不规则采样正弦 >= 0.8", M.gait_score(ti, 1.6 * np.sin(2 * np.pi * 1.8 * ti)) >= 0.8)
    xn = 1.6 * np.sin(2 * np.pi * 1.8 * t30)
    xn[5] = np.nan
    check("gait_score：序列含 NaN 自动剔除", M.gait_score(t30, xn) >= 0.8)
    td = np.repeat(_t(40), 2)
    check("gait_score：重复时间戳自动合并",
          M.gait_score(td, np.repeat(1.6 * np.sin(2 * np.pi * 1.8 * _t(40)), 2)) >= 0.8)
    msg = raises(ValueError, M.gait_score, _t(10), np.zeros(9))
    check("gait_score：时间与数值长度不一致报错", "等长" in msg, msg)

    rs = M.resample_uniform(_t(20), np.sin(_t(20)))
    check("resample_uniform：均匀输入保持长度与采样率",
          rs is not None and len(rs[0]) == 20 and abs(rs[2] - 10.0) < 1e-9)
    ti2 = np.sort(np.random.default_rng(2).uniform(0, 2.0, 40))
    rs = M.resample_uniform(ti2, np.sin(ti2))
    check("resample_uniform：不规则输入重采样为均匀网格",
          rs is not None and len(rs[0]) == len(rs[1])
          and np.allclose(np.diff(rs[0]), 1.0 / rs[2], atol=1e-9)
          and abs(rs[2] - 1.0 / np.median(np.diff(ti2))) < 1e-9)
    check("resample_uniform：少于 2 点返回 None",
          M.resample_uniform([0.0], [1.0]) is None and M.resample_uniform([], []) is None)

    res = M.doppler_fft(1.6 * np.sin(2 * np.pi * 2.0 * t60), 10.0)
    fpk = float(res[0][np.argmax(res[1])])
    check("doppler_fft：2Hz 正弦峰值频率在 2±0.5Hz", abs(fpk - 2.0) <= 0.5, "峰值={:.2f}Hz".format(fpk))
    res = M.doppler_fft(np.ones(30), 10.0)
    check("doppler_fft：常数序列幅度为 0", res is not None and float(np.max(res[1])) < 1e-9)
    check("doppler_fft：短序列/非法采样率返回 None",
          M.doppler_fft(np.arange(5.0), 10.0) is None and M.doppler_fft(np.arange(20.0), 0.0) is None)

    st = M.doppler_stft(_t(80), 1.6 * np.sin(2 * np.pi * 2.0 * _t(80)))
    check("doppler_stft：输出维度/时间轴/0dB 归一化",
          st is not None and st["db"].shape[0] == st["nfft"] // 2 + 1
          and st["db"].shape[1] == len(st["times"]) and abs(float(st["db"].max())) < 1e-9,
          "db.shape={}".format(None if st is None else st["db"].shape))
    fpk = float(st["freqs"][np.argmax(st["db"].mean(axis=1))])
    check("doppler_stft：2Hz 正弦能量集中在 2±0.5Hz", abs(fpk - 2.0) <= 0.5, "峰值={:.2f}Hz".format(fpk))
    check("doppler_stft：短序列返回 None", M.doppler_stft(_t(6), np.arange(6.0)) is None)
    st2 = M.doppler_stft(_t(20), np.sin(_t(20)))
    check("doppler_stft：窗长按序列长度自适应（8~32 点）",
          st2 is not None and 8 <= st2["nperseg"] <= M.STFT_NPERSEG and st2["db"].shape[1] >= 2,
          "nperseg={} 帧数={}".format(None if st2 is None else st2["nperseg"],
                                     None if st2 is None else st2["db"].shape[1]))
    st3 = M.doppler_stft(_t(20), np.sin(_t(20)), nperseg=64)
    check("doppler_stft：窗长大于序列时收缩为单帧",
          st3 is not None and st3["nperseg"] == 20 and st3["db"].shape[1] == 1)

    f, r = M.modulation_features(t60, 1.6 * np.sin(2 * np.pi * 1.8 * t60))
    check("modulation_features：1.8Hz 正弦 -> 调制频率 1.8±0.5Hz 且峰值突出",
          abs(f - 1.8) <= 0.5 and r >= 3.0, "f={:.2f}Hz snr={:.2f}".format(f, r))
    check("modulation_features：常数/短序列返回 (0, 0)",
          M.modulation_features(_t(30), np.ones(30)) == (0.0, 0.0)
          and M.modulation_features(_t(5), np.arange(5.0)) == (0.0, 0.0))

    feats = pd.DataFrame({
        "cluster_id": [0, 1, 2, 3, 4],
        "frame_start": [0, 5, 10, 5, 40],
        "frame_end": [4, 9, 14, 9, 44],
        "cx_m": [1.0, 1.2, 1.1, 8.0, 1.0],
        "cy_m": [2.0, 2.1, 2.0, 8.0, 2.0],
    })
    tr = M.link_tracks(feats)
    check("link_tracks：相邻窗口近邻簇归为同一轨迹、同窗口远簇独立",
          tr[0] == tr[1] == tr[2] and tr[3] != tr[0], "track={}".format(tr.tolist()))
    check("link_tracks：帧间隔超过一个窗口则新轨迹", tr[4] != tr[0] and tr[4] != tr[3])
    check("link_tracks：空表返回空数组", len(M.link_tracks(feats.iloc[0:0])) == 0)

    rows = []
    for fr in range(10):
        for k in range(3):
            rows.append({"frame_id": fr, "timestamp": fr / 10.0, "range": 3.0, "doppler": -5.0,
                         "azimuth": 0.0, "snr": 20.0, "is_anomaly": 0, "cluster_id": 0, "is_noise": 0})
            rows.append({"frame_id": fr, "timestamp": fr / 10.0, "range": 3.0, "doppler": -5.2,
                         "azimuth": 5.0, "snr": 20.0, "is_anomaly": 0, "cluster_id": -1, "is_noise": 1})
            rows.append({"frame_id": fr, "timestamp": fr / 10.0, "range": 3.0, "doppler": 30.0,
                         "azimuth": 60.0, "snr": 20.0, "is_anomaly": 0, "cluster_id": 1, "is_noise": 0})
    manual = pd.DataFrame(rows)
    manual_feats = pd.DataFrame([
        {"cluster_id": 0, "track_id": 0, "frame_start": 0, "frame_end": 9, "cx_m": 0.0, "cy_m": 3.0},
        {"cluster_id": 1, "track_id": 1, "frame_start": 0, "frame_end": 9, "cx_m": 2.598, "cy_m": 1.5},
    ])
    s0 = M.track_series(manual, manual_feats)[0]
    check("track_series：含门限内孤立点、不含门限外其他簇",
          len(s0) == 10 and abs(float(s0.mean()) + 5.1) < 1e-6,
          "帧数={} 均值={:.3f}".format(len(s0), float(s0.mean())))

    df = _synth()
    feats = _with_truth(df)
    check("cluster_features：输出列齐全", list(M.cluster_features(df).columns) == M.FEATURE_COLUMNS)
    human = feats["truth"] == "人"
    veh = feats["truth"] == "车"
    still = feats["truth"] == "静态其他"
    check("合成人 -> 人，且 gait_score >= 0.4",
          bool((feats.loc[human, "pred"] == "人").all())
          and bool((feats.loc[human, "gait_score"] >= 0.4).all()),
          "gait={} mod_freq={}".format(feats.loc[human, "gait_score"].tolist()[:3],
                                       feats.loc[human, "mod_freq_hz"].tolist()[:3]))
    check("合成人：调制频率落在步频带 0.8–2.5Hz",
          bool(feats.loc[human, "mod_freq_hz"].between(M.GAIT_BAND[0], M.GAIT_BAND[1]).all()))
    check("合成车 -> 车，且 gait_score 为 0（刚体无周期调制）",
          bool((feats.loc[veh, "pred"] == "车").all())
          and bool((feats.loc[veh, "gait_score"] == 0.0).all()))
    check("合成静态 -> 静态其他", bool((feats.loc[still, "pred"] == "静态其他").all()))
    check("同一轨迹的簇共享轨迹级特征",
          int(feats.groupby("track_id")["gait_score"].nunique().max()) == 1
          and int(feats.groupby("track_id")["mod_freq_hz"].nunique().max()) == 1)
    empty = M.cluster_features(df.iloc[0:0])
    check("cluster_features：空数据/无 cluster_id 列返回空表",
          list(empty.columns) == M.FEATURE_COLUMNS and len(empty) == 0
          and list(M.cluster_features(df.drop(columns=["cluster_id"])).columns) == M.FEATURE_COLUMNS)
    thin = M.cluster_features(df.drop(columns=["snr"]))
    check("cluster_features：缺 snr/z_m/presence 列时对应列为 NaN 且不报错",
          len(thin) == len(feats) and bool(thin["snr_mean"].isna().all())
          and bool(thin["z_mean"].isna().all()) and bool(thin["pres_frac"].isna().all()))

    base = {"v_mean": -5.0, "spread_ratio": 0.3, "limb_frac": 0.4, "gait_score": 0.8}
    check("classify：静态/车/人/未知 四条分支",
          M.classify(base)[0] == "人"
          and M.classify({**base, "v_mean": 0.2})[0] == "静态其他"
          and M.classify({**base, "v_mean": 30.0, "spread_ratio": 0.01, "limb_frac": 0.0,
                          "gait_score": 0.0})[0] == "车"
          and M.classify({**base, "spread_ratio": 0.1, "limb_frac": 0.0,
                          "gait_score": 0.0})[0] == "未知")

    m = M.classification_metrics(["人", "人", "车", "车", "车", "静态其他"],
                                 ["人", "车", "车", "车", "静态其他", "静态其他"],
                                 labels=["人", "车", "静态其他"])
    ok = (m["accuracy"] == 0.6667 and m["n"] == 6
          and m["per_class"]["人"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2}
          and m["per_class"]["车"] == {"precision": 0.6667, "recall": 0.6667, "f1": 0.6667, "support": 3}
          and m["per_class"]["静态其他"] == {"precision": 0.5, "recall": 1.0, "f1": 0.6667, "support": 1}
          and m["macro"] == {"precision": 0.7222, "recall": 0.7222, "f1": 0.6667}
          and int(m["confusion"].to_numpy().sum()) == 6)
    check("classification_metrics：逐类 P/R/F1、准确率、宏平均、混淆矩阵", ok,
          "acc={} macro={}".format(m["accuracy"], m["macro"]))
    msg = raises(ValueError, M.classification_metrics, ["人"], ["人", "车"])
    check("classification_metrics：长度不一致报错", "长度不一致" in msg, msg)
    m0 = M.classification_metrics([], [], labels=["人", "车"])
    check("classification_metrics：空输入不报错", m0["n"] == 0 and m0["accuracy"] == 0.0)
    m1 = M.classification_metrics(["人", "车"], ["人", "车"], labels=["人", "车", "未知"])
    check("classification_metrics：未出现类别 support=0 且不计入宏平均",
          m1["per_class"]["未知"]["support"] == 0 and m1["macro"]["f1"] == 1.0)

    with contextlib.redirect_stdout(io.StringIO()):
        ms = M.evaluate_synthetic(seed=11)
    check("evaluate_synthetic：规则基线在合成数据上准确率 1.0（156 簇）",
          ms["accuracy"] == 1.0 and ms["n"] == 156, "acc={} n={}".format(ms["accuracy"], ms["n"]))

    with tempfile.TemporaryDirectory() as tmp:
        res = M.analyze(df, tag="_ut", imgs_dir=os.path.join(tmp, "imgs"),
                        out_dir=os.path.join(tmp, "out"))
        check("analyze：返回特征表/两张图/CSV 且文件存在",
              len(res[0]) > 0 and len(res[1]) == 2 and all(os.path.exists(p) for p in res[1])
              and os.path.exists(res[2]) and "类别" in res[0].columns and "依据" in res[0].columns)
        res0 = M.analyze(df.iloc[0:0], tag="_ut0", imgs_dir=os.path.join(tmp, "imgs"),
                         out_dir=os.path.join(tmp, "out"))
        check("analyze：空数据不报错并生成占位图",
              len(res0[0]) == 0 and all(os.path.exists(p) for p in res0[1]))

    if os.path.exists(M.HUMAN_CSV) and os.path.exists(M.WALL_CSV):
        with contextlib.redirect_stdout(io.StringIO()):
            out = M.evaluate_real()
        check("evaluate_real：规则基线评估 66 簇（真实数据）",
              out is not None and out["rule"]["n"] == 66,
              "rule acc={}".format(None if out is None else out["rule"]["accuracy"]))
        if out is not None and "logreg_cv" in out:
            check("evaluate_real：逻辑回归 CV 准确率高于规则基线（域不匹配对照）",
                  out["logreg_cv"]["accuracy"] > out["rule"]["accuracy"],
                  "logreg={} rule={}".format(out["logreg_cv"]["accuracy"], out["rule"]["accuracy"]))
            info("真实数据（66 簇）：规则基线 acc={:.3f}；逻辑回归 5 折 CV acc={:.3f}；"
                 "跨场景 human->wall acc={:.3f}、wall->human acc={:.3f}".format(
                     out["rule"]["accuracy"], out["logreg_cv"]["accuracy"],
                     out["cross_radiocd_radiocd_wall"]["accuracy"],
                     out["cross_radiocd_wall_radiocd"]["accuracy"]))
        else:
            skip("逻辑回归对照", "未安装 scikit-learn（python -m pip install scikit-learn）")
    else:
        skip("真实数据评估", "缺少 data/real/radiocd 下的 RadIOCD 文件")

    check("micro_doppler.selftest() 通过", M.selftest())


if __name__ == "__main__":
    run()
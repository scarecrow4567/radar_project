# -*- coding: utf-8 -*-
"""
gui_app.py —— Qt 上位机界面（PySide6）。

五个标签页：Range-Doppler 散点 / 单帧异常折线 / X-Y 俯视聚类 /
微多普勒时频图 / 分类特征表。
顶部：数据源下拉 + [运行分析] + [微多普勒分类] + 状态栏。
复用 main.run_pipeline 与 micro_doppler.run。

用法：
  python gui_app.py             打开窗口（启动自动跑一遍真实数据 human）
  python gui_app.py --selftest  无显示自检：跑通并抓窗口预览图 imgs/gui_preview.png
依赖：PySide6（python -m pip install PySide6），其余与主程序相同
"""

import os
import sys

if "--selftest" in sys.argv:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QComboBox, QPushButton, QLabel,
                               QTabWidget, QTableWidget, QTableWidgetItem,
                               QHeaderView)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap, QFont, QFontDatabase

import main as pipeline
import micro_doppler as micro

# 下拉 key -> (run_pipeline 源, 额外参数)
SOURCE_MAP = {
    "radiocd": ("radiocd", {}),
    "radiocd_wall": ("radiocd", {"real_csv": micro.WALL_CSV}),
    "sim_vehicle": ("sim", {"csv_path": micro.VEHICLE_CSV, "tag": "_vehicle"}),
    "sim": ("sim", {}),
}
MICRO_NAME = {"radiocd": "radiocd", "radiocd_wall": "radiocd_wall",
              "sim_vehicle": "sim_vehicle", "sim": "sim"}
DISPLAY = {"radiocd": "真实数据 human（RadIOCD）",
           "radiocd_wall": "真实数据 wall（RadIOCD）",
           "sim_vehicle": "车辆刚体仿真", "sim": "仿真基线（10异常）"}


class ImageTab(QWidget):
    """图片标签页：QLabel 承载 QPixmap，随窗口缩放等比例重缩放。"""

    def __init__(self, placeholder):
        super().__init__()
        self._pix = None
        self.label = QLabel(placeholder)
        self.label.setAlignment(Qt.AlignCenter)
        lay = QVBoxLayout(self)
        lay.addWidget(self.label)

    def set_image(self, path):
        """载入图片路径；None/不存在时显示占位文字。"""
        if path and os.path.exists(path):
            self._pix = QPixmap(path)
            self._rescale()
        else:
            self._pix = None
            self.label.setText("无图（该数据源不产出此图）")

    def _rescale(self):
        """等比例平滑缩放到标签当前大小。"""
        if self._pix is not None:
            self.label.setPixmap(self._pix.scaled(
                self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        """窗口/标签页尺寸变化时重缩放。"""
        super().resizeEvent(event)
        self._rescale()


class MainWindow(QMainWindow):
    """主窗口：顶部控制条 + 五个标签页。"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("毫米波雷达点云异常分析上位机 v4")
        self.resize(1100, 760)
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        top = QHBoxLayout()
        top.addWidget(QLabel("数据源："))
        self.combo = QComboBox()
        for key in SOURCE_MAP:
            self.combo.addItem(DISPLAY[key], key)
        top.addWidget(self.combo)
        self.btn_run = QPushButton("运行分析")
        self.btn_run.clicked.connect(self.run_all)
        top.addWidget(self.btn_run)
        self.btn_micro = QPushButton("微多普勒分类")
        self.btn_micro.clicked.connect(self.run_micro)
        top.addWidget(self.btn_micro)
        self.status = QLabel("就绪")
        top.addWidget(self.status, 1)
        root.addLayout(top)

        self.tabs = QTabWidget()
        self.tab_rd = ImageTab("Range-Doppler 散点图")
        self.tab_frame = ImageTab("单帧异常数量折线图")
        self.tab_xy = ImageTab("X-Y 俯视聚类图")
        self.tab_micro = ImageTab("微多普勒时频图")
        self.tabs.addTab(self.tab_rd, "RD散点")
        self.tabs.addTab(self.tab_frame, "单帧异常")
        self.tabs.addTab(self.tab_xy, "俯视聚类")
        self.tabs.addTab(self.tab_micro, "微多普勒")
        self.table = QTableWidget()
        self.table.setColumnCount(9)
        self.table.setHorizontalHeaderLabels(
            ["簇号", "点数", "均速km/h", "速度std", "spread_ratio",
             "limb_frac", "gait_score", "类别", "依据"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabs.addTab(self.table, "分类结果")
        root.addWidget(self.tabs)

        QTimer.singleShot(300, self.run_all)

    def _current(self):
        """当前下拉 key。"""
        return self.combo.currentData()

    def run_all(self):
        """运行分析 + 微多普勒：刷新四图、表格与状态栏。"""
        key = self._current()
        source, kwargs = SOURCE_MAP[key]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = pipeline.run_pipeline(source, **kwargs)
            feats, mpath = micro.run(MICRO_NAME[key], verbose=False)
            imgs = res["imgs"]
            self.tab_rd.set_image(imgs[0] if len(imgs) > 0 else None)
            self.tab_frame.set_image(imgs[1] if len(imgs) > 1 else None)
            self.tab_xy.set_image(imgs[2] if len(imgs) > 2 else None)
            self.tab_micro.set_image(mpath)
            self._fill_table(feats)
            ci = res["cluster_info"]
            self.status.setText("{}：{}点 / 异常{} / 簇{} / 孤立{} | 类别{}".format(
                DISPLAY[key], res["points"], res["abnormal"],
                ci["clusters"] if ci else 0, ci["noise"] if ci else 0,
                feats["类别"].value_counts().to_dict() if len(feats) else {}))
        except Exception as exc:
            self.status.setText("运行失败：{}".format(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def run_micro(self):
        """仅微多普勒分类：刷新时频图与表格。"""
        key = self._current()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            feats, mpath = micro.run(MICRO_NAME[key], verbose=False)
            self.tab_micro.set_image(mpath)
            self._fill_table(feats)
            self.status.setText("微多普勒：{}".format(
                feats["类别"].value_counts().to_dict() if len(feats) else "无簇"))
        except Exception as exc:
            self.status.setText("微多普勒失败：{}".format(exc))
        finally:
            QApplication.restoreOverrideCursor()

    def _fill_table(self, feats):
        """特征表填入 QTableWidget。"""
        cols = ["cluster_id", "point_count", "v_mean", "v_std",
                "spread_ratio", "limb_frac", "gait_score", "类别", "依据"]
        self.table.setRowCount(len(feats))
        for r, (_, row) in enumerate(feats.iterrows()):
            for c, col in enumerate(cols):
                self.table.setItem(r, c, QTableWidgetItem(str(row[col])))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    _msyh = r"C:\Windows\Fonts\msyh.ttc"
    if os.path.exists(_msyh):
        QFontDatabase.addApplicationFont(_msyh)
    app.setFont(QFont("Microsoft YaHei", 9))
    win = MainWindow()
    win.show()
    if "--selftest" in sys.argv:
        def _grab():
            os.makedirs("imgs", exist_ok=True)
            win.grab().save(os.path.join("imgs", "gui_preview.png"))
            print("GUI 自检通过：预览图 imgs/gui_preview.png，状态栏=", win.status.text())
            app.quit()
        QTimer.singleShot(2500, _grab)
        sys.exit(app.exec())
    sys.exit(app.exec())

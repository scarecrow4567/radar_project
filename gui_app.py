import contextlib
import io
import os
import sys

if "--selftest" in sys.argv:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QComboBox, QPushButton, QLabel,
                               QTabWidget, QTableWidget, QTableWidgetItem,
                               QHeaderView, QProgressBar, QPlainTextEdit,
                               QLineEdit, QFileDialog, QMessageBox, QCheckBox)
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QPixmap, QFont, QFontDatabase

import main as pipeline
import micro_doppler as micro
import process_data as P

SOURCE_MAP = {
    "radiocd": ("radiocd", {}),
    "radiocd_wall": ("radiocd", {"real_csv": micro.WALL_CSV, "tag": "_wall"}),
    "sim_vehicle": ("sim", {"csv_path": micro.VEHICLE_CSV, "tag": "_vehicle"}),
    "sim": ("sim", {}),
    "ti_replay": ("ti_replay", {}),
    "ti_serial": ("ti_serial", {}),
}
MICRO_NAME = {"radiocd": "radiocd", "radiocd_wall": "radiocd_wall",
              "sim_vehicle": "sim_vehicle", "sim": "sim"}
DISPLAY = {"radiocd": "真实数据 human（RadIOCD）",
           "radiocd_wall": "真实数据 wall（RadIOCD）",
           "sim_vehicle": "车辆刚体仿真", "sim": "仿真基线（10异常）",
           "ti_replay": "TI 录制回放（.dat/.bin）",
           "ti_serial": "TI 串口实时采集"}
TABLE_COLUMNS = ["cluster_id", "track_id", "point_count", "v_mean", "v_std",
                 "spread_ratio", "limb_frac", "gait_score", "mod_freq_hz",
                 "mod_snr", "类别", "依据"]
TABLE_TITLES = ["簇号", "轨迹", "点数", "均速km/h", "速度std", "spread_ratio",
                "limb_frac", "gait_score", "调制频率Hz", "调制峰值比", "类别", "依据"]


class _LineEmitter(io.TextIOBase):
    def __init__(self, signal):
        super().__init__()
        self._signal = signal
        self._buf = ""

    def write(self, text):
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._signal.emit(line)
        return len(text)

    def flush(self):
        if self._buf:
            self._signal.emit(self._buf)
            self._buf = ""


class Worker(QThread):
    progress = Signal(int, int, str)
    log = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, task, parent=None):
        super().__init__(parent)
        self._task = task
        self._cancel = False

    def request_cancel(self):
        self._cancel = True
        self.requestInterruption()

    def _is_cancelled(self):
        return self._cancel or self.isInterruptionRequested()

    def run(self):
        emitter = _LineEmitter(self.log)
        try:
            with contextlib.redirect_stdout(emitter):
                result = self._task(self.progress.emit, self._is_cancelled)
            emitter.flush()
        except P.PipelineCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit("{}: {}".format(type(exc).__name__, exc))
        else:
            self.succeeded.emit(result)


class ImageTab(QWidget):
    def __init__(self, placeholder):
        super().__init__()
        self._pix = None
        self.label = QLabel(placeholder)
        self.label.setAlignment(Qt.AlignCenter)
        lay = QVBoxLayout(self)
        lay.addWidget(self.label)

    def set_image(self, path):
        if path and os.path.exists(path):
            self._pix = QPixmap(path)
            self._rescale()
        else:
            self._pix = None
            self.label.setText("无图（该数据源不产出此图）")

    def _rescale(self):
        if self._pix is not None:
            self.label.setPixmap(self._pix.scaled(
                self.label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("毫米波雷达点云异常分析上位机 v5")
        self.resize(1180, 800)
        self.worker = None
        self._selftest = "--selftest" in sys.argv
        self._show_dialogs = "--selftest" not in sys.argv
        self._selftest_done = False
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        top = QHBoxLayout()
        top.addWidget(QLabel("数据源："))
        self.combo = QComboBox()
        for key in SOURCE_MAP:
            self.combo.addItem(DISPLAY[key], key)
        self.combo.currentIndexChanged.connect(self._on_source_changed)
        top.addWidget(self.combo)
        self.chk_micro = QCheckBox("分析后自动做微多普勒分类")
        self.chk_micro.setChecked(True)
        top.addWidget(self.chk_micro)
        self.btn_run = QPushButton("运行分析")
        self.btn_run.clicked.connect(self.run_all)
        top.addWidget(self.btn_run)
        self.btn_micro = QPushButton("仅微多普勒分类")
        self.btn_micro.clicked.connect(self.run_micro)
        top.addWidget(self.btn_micro)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_task)
        top.addWidget(self.btn_cancel)
        root.addLayout(top)

        io_row = QHBoxLayout()
        self.lbl_replay = QLabel("录制文件：")
        self.edt_replay = QLineEdit()
        self.edt_replay.setPlaceholderText("TI mmWave 串口录制的 .dat / .bin 文件")
        self.btn_browse = QPushButton("浏览…")
        self.btn_browse.clicked.connect(self._browse_replay)
        self.lbl_port = QLabel("串口：")
        self.cmb_port = QComboBox()
        self.cmb_port.setEditable(True)
        self.btn_refresh = QPushButton("刷新")
        self.btn_refresh.clicked.connect(self._refresh_ports)
        for w in (self.lbl_replay, self.edt_replay, self.btn_browse,
                  self.lbl_port, self.cmb_port, self.btn_refresh):
            io_row.addWidget(w)
        self.io_row = QWidget()
        self.io_row.setLayout(io_row)
        root.addWidget(self.io_row)

        status_row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, pipeline.STEPS)
        self.progress.setValue(0)
        self.progress.setFixedWidth(240)
        self.status = QLabel("就绪")
        status_row.addWidget(self.progress)
        status_row.addWidget(self.status, 1)
        root.addLayout(status_row)

        self.tabs = QTabWidget()
        self.tab_rd = ImageTab("Range-Doppler 散点图")
        self.tab_frame = ImageTab("单帧异常数量折线图")
        self.tab_xy = ImageTab("X-Y 俯视聚类图")
        self.tab_density = ImageTab("时间–速度点密度图（非 STFT）")
        self.tab_stft = ImageTab("STFT 微多普勒时频图")
        for tab, title in ((self.tab_rd, "RD散点"), (self.tab_frame, "单帧异常"),
                           (self.tab_xy, "俯视聚类"), (self.tab_density, "点密度"),
                           (self.tab_stft, "STFT时频")):
            self.tabs.addTab(tab, title)
        self.table = QTableWidget()
        self.table.setColumnCount(len(TABLE_COLUMNS))
        self.table.setHorizontalHeaderLabels(TABLE_TITLES)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabs.addTab(self.table, "分类结果")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(3000)
        self.tabs.addTab(self.log, "运行日志")
        root.addWidget(self.tabs)

        self._on_source_changed()
        if self._selftest:
            self.combo.setCurrentIndex(self.combo.findData("sim"))
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self.run_all)
        self._auto_timer.start(300)

    def _current(self):
        return self.combo.currentData()

    def _busy(self):
        return self.worker is not None and self.worker.isRunning()

    def _on_source_changed(self):
        key = self._current()
        is_replay = key == "ti_replay"
        is_serial = key == "ti_serial"
        for w in (self.lbl_replay, self.edt_replay, self.btn_browse):
            w.setVisible(is_replay)
        for w in (self.lbl_port, self.cmb_port, self.btn_refresh):
            w.setVisible(is_serial)
        self.io_row.setVisible(is_replay or is_serial)
        if is_serial and self.cmb_port.count() == 0:
            self._refresh_ports()

    def _refresh_ports(self):
        self.cmb_port.clear()
        try:
            from serial.tools import list_ports
            ports = [p.device for p in list_ports.comports()]
        except Exception as exc:
            ports = []
            self._append_log("无法列出串口：{}".format(exc))
        if ports:
            self.cmb_port.addItems(ports)
        else:
            self.cmb_port.addItem(pipeline.CONFIG["ti_port"])
        self.cmb_port.setEditable(True)

    def _browse_replay(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 TI 录制文件", "", "雷达录制 (*.dat *.bin);;所有文件 (*)")
        if path:
            self.edt_replay.setText(path)

    def _capture(self):
        key = self._current()
        source, base = SOURCE_MAP[key]
        kwargs = dict(base)
        if key == "ti_replay":
            kwargs["replay_path"] = self.edt_replay.text().strip()
        elif key == "ti_serial":
            kwargs["port"] = self.cmb_port.currentText().strip()
        return key, source, kwargs

    def _warn(self, text):
        self.status.setText(text)
        self._append_log(text)
        if self._show_dialogs:
            QMessageBox.warning(self, "参数不完整", text)

    def _validate(self, key, kwargs):
        if key == "ti_replay":
            path = kwargs.get("replay_path", "")
            if not path:
                self._warn("请先选择 TI 录制文件（.dat/.bin）")
                return False
            if not os.path.exists(path):
                self._warn("录制文件不存在：{}".format(path))
                return False
        if key == "ti_serial" and not kwargs.get("port"):
            self._warn("请填写或选择雷达串口（如 COM5）")
            return False
        return True

    def _pipeline_task(self, key, source, kwargs, with_micro):
        def task(progress, cancel):
            res = pipeline.run_pipeline(source, progress=progress, cancel=cancel, **kwargs)
            feats, mpaths = None, []
            if with_micro:
                progress(pipeline.STEPS, pipeline.STEPS, "微多普勒特征提取与分类")
                feats, mpaths, _ = micro.analyze(res["df"], tag=res["tag"], cancel=cancel)
            return {"key": key, "res": res, "feats": feats, "micro_paths": mpaths}
        return task

    def _micro_task(self, key, source, kwargs):
        def task(progress, cancel):
            if source in ("ti_replay", "ti_serial"):
                progress(0, 2, "读取数据并清洗")
                df, _, _ = pipeline.load_clean(source, **kwargs)
                tag = pipeline.default_tag(source)
            else:
                progress(0, 2, "读取数据、清洗并聚类")
                df, tag = micro.load_scene(MICRO_NAME[key])
            if cancel():
                raise P.PipelineCancelled("任务已取消")
            progress(1, 2, "微多普勒特征提取与分类")
            feats, mpaths, _ = micro.analyze(df, tag=tag, cancel=cancel)
            return {"key": key, "res": None, "feats": feats, "micro_paths": mpaths}
        return task

    def _start(self, task, title):
        self.worker = Worker(task, self)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self._append_log)
        self.worker.succeeded.connect(self._on_success)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.progress.setValue(0)
        self.status.setText("{}：正在运行…".format(title))
        self.log.clear()
        self.worker.start()

    def _set_running(self, running):
        for w in (self.btn_run, self.btn_micro, self.combo, self.chk_micro,
                  self.btn_browse, self.btn_refresh, self.cmb_port, self.edt_replay):
            w.setEnabled(not running)
        self.btn_cancel.setEnabled(running)

    def run_all(self):
        if self._busy():
            return
        key, source, kwargs = self._capture()
        if not self._validate(key, kwargs):
            return
        self._start(self._pipeline_task(key, source, kwargs, self.chk_micro.isChecked()),
                    "运行分析")

    def run_micro(self):
        if self._busy():
            return
        key, source, kwargs = self._capture()
        if not self._validate(key, kwargs):
            return
        self._start(self._micro_task(key, source, kwargs), "微多普勒分类")

    def cancel_task(self):
        if self._busy():
            self.worker.request_cancel()
            self.btn_cancel.setEnabled(False)
            self.status.setText("正在取消…")

    def _on_progress(self, index, total, text):
        self.progress.setRange(0, total)
        self.progress.setValue(index)
        self.status.setText("进行中：{}（{}/{}）".format(text, index, total))

    def _append_log(self, line):
        if line.strip():
            self.log.appendPlainText(line)

    def _on_success(self, result):
        key = result["key"]
        res = result["res"]
        feats = result["feats"]
        if res is not None:
            imgs = res["imgs"]
            self.tab_rd.set_image(imgs[0] if len(imgs) > 0 else None)
            self.tab_frame.set_image(imgs[1] if len(imgs) > 1 else None)
            self.tab_xy.set_image(imgs[2] if len(imgs) > 2 else None)
        if feats is not None:
            mpaths = result["micro_paths"]
            self.tab_density.set_image(mpaths[0] if mpaths else None)
            self.tab_stft.set_image(mpaths[1] if len(mpaths) > 1 else None)
            self._fill_table(feats)
        parts = [DISPLAY[key]]
        if res is not None:
            ci = res["cluster_info"]
            parts.append("{}点 / 异常{} / 簇{} / 孤立{}".format(
                res["points"], res["abnormal"],
                ci["clusters"] if ci else 0, ci["noise"] if ci else 0))
        if feats is not None:
            parts.append("类别{}".format(
                feats["类别"].value_counts().to_dict() if len(feats) else {}))
        self.progress.setValue(self.progress.maximum())
        self.status.setText("完成：" + " | ".join(parts))
        if self._selftest:
            self._selftest_finish(True)

    def _on_failed(self, message):
        self.status.setText("运行失败：{}".format(message))
        self._append_log("运行失败：{}".format(message))
        if self._selftest:
            self._selftest_finish(False)
        elif self._show_dialogs:
            QMessageBox.critical(self, "运行失败", message)

    def _on_cancelled(self):
        self.status.setText("已取消")
        self._append_log("任务已取消")

    def _on_finished(self):
        self._set_running(False)
        if self._selftest and not self._selftest_done:
            self._selftest_finish(False)

    def _selftest_finish(self, ok):
        if self._selftest_done:
            return
        self._selftest_done = True

        def grab():
            os.makedirs("imgs", exist_ok=True)
            self.grab().save(os.path.join("imgs", "gui_preview.png"))
            print("GUI 自检{}：预览图 imgs/gui_preview.png，状态栏={}".format(
                "通过" if ok else "失败", self.status.text()))
            QApplication.exit(0 if ok else 1)

        if ok:
            QTimer.singleShot(600, grab)
        else:
            grab()

    def _fill_table(self, feats):
        self.table.setRowCount(len(feats))
        for r, (_, row) in enumerate(feats.iterrows()):
            for c, col in enumerate(TABLE_COLUMNS):
                self.table.setItem(r, c, QTableWidgetItem(str(row[col])))

    def closeEvent(self, event):
        if self._busy():
            self.worker.request_cancel()
            self.worker.wait(5000)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    _msyh = r"C:\Windows\Fonts\msyh.ttc"
    if os.path.exists(_msyh):
        QFontDatabase.addApplicationFont(_msyh)
    app.setFont(QFont("Microsoft YaHei", 9))
    win = MainWindow()
    win.show()
    sys.exit(app.exec())

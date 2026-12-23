import os
import sys
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import process_data as P
from tests._util import check, info

import gui_app as G

_APP = None


def _app():
    global _APP
    if _APP is None:
        _APP = QApplication.instance() or QApplication([])
    return _APP


def _pump(seconds=0.05):
    app = _app()
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.01)


def _wait(win, timeout=180.0):
    app = _app()
    end = time.perf_counter() + timeout
    while win.worker.isRunning() and time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.02)
    _pump(0.2)
    return not win.worker.isRunning()


class _Collector:
    def __init__(self):
        self.progress, self.log, self.ok, self.fail, self.cancel = [], [], [], [], []


def _bind(worker, c):
    worker.progress.connect(lambda *a: c.progress.append(a))
    worker.log.connect(c.log.append)
    worker.succeeded.connect(c.ok.append)
    worker.failed.connect(c.fail.append)
    worker.cancelled.connect(lambda: c.cancel.append(True))


def run():
    _app()

    class _Sig:
        def __init__(self):
            self.lines = []

        def emit(self, text):
            self.lines.append(text)

    sig = _Sig()
    em = G._LineEmitter(sig)
    em.write("a\nb")
    em.write("c\n")
    em.flush()
    check("_LineEmitter：按行切分并转发日志", sig.lines == ["a", "bc"],
          "实际={}".format(sig.lines))

    def ok_task(progress, cancel):
        progress(1, 2, "步骤")
        print("日志行")
        return {"v": 42}

    c = _Collector()
    w = G.Worker(ok_task)
    _bind(w, c)
    w.run()
    check("Worker：成功任务返回结果并转发进度/日志",
          c.ok == [{"v": 42}] and c.progress == [(1, 2, "步骤")] and c.log == ["日志行"]
          and not c.fail and not c.cancel)
    check("Worker：运行结束后恢复 stdout", sys.stdout is sys.__stdout__)

    def bad_task(progress, cancel):
        raise ValueError("坏了")

    c = _Collector()
    w = G.Worker(bad_task)
    _bind(w, c)
    w.run()
    check("Worker：异常任务转发失败信息", c.fail == ["ValueError: 坏了"] and not c.ok)

    def cancel_task(progress, cancel):
        raise P.PipelineCancelled("任务已取消")

    c = _Collector()
    w = G.Worker(cancel_task)
    _bind(w, c)
    w.run()
    check("Worker：取消异常转发 cancelled", c.cancel == [True] and not c.ok and not c.fail)

    win = G.MainWindow()
    win._auto_timer.stop()
    win._show_dialogs = False
    check("MainWindow：控件齐全",
          all(hasattr(win, n) for n in ("combo", "chk_micro", "btn_run", "btn_micro",
                                        "btn_cancel", "progress", "status", "tabs",
                                        "table", "log", "io_row")))
    check("MainWindow：数据源菜单含 TI 回放/串口",
          win.combo.findData("ti_replay") >= 0 and win.combo.findData("ti_serial") >= 0)
    check("MainWindow：初始隐藏 TI 输入行", win.io_row.isHidden())

    win.combo.setCurrentIndex(win.combo.findData("ti_replay"))
    _pump(0.02)
    check("数据源切换：TI 回放显示文件选择",
          not win.io_row.isHidden() and win.btn_browse.isVisibleTo(win)
          and not win.cmb_port.isVisibleTo(win))
    win.edt_replay.setText("")
    key, source, kwargs = win._capture()
    check("_capture：TI 回放参数来自输入框",
          key == "ti_replay" and source == "ti_replay" and kwargs.get("replay_path") == "")
    check("_validate：回放路径为空时拒绝",
          win._validate(key, kwargs) is False and "录制文件" in win.status.text())
    check("_validate：回放文件不存在时拒绝",
          win._validate("ti_replay", {"replay_path": "不存在的文件.dat"}) is False)

    win.combo.setCurrentIndex(win.combo.findData("ti_serial"))
    _pump(0.02)
    check("数据源切换：TI 串口显示串口下拉",
          not win.io_row.isHidden() and win.cmb_port.isVisibleTo(win)
          and not win.btn_browse.isVisibleTo(win) and win.cmb_port.count() >= 1)
    win.cmb_port.setCurrentText("")
    check("_validate：串口为空时拒绝", win._validate("ti_serial", {"port": ""}) is False)
    win.cmb_port.setCurrentText("COM7")
    key, source, kwargs = win._capture()
    check("_capture：TI 串口参数来自下拉框", kwargs.get("port") == "COM7")

    win.combo.setCurrentIndex(win.combo.findData("sim"))
    _pump(0.02)
    check("数据源切换：普通数据源隐藏 TI 输入行", win.io_row.isHidden())

    gate = threading.Event()

    def slow_task(progress, cancel):
        progress(1, 3, "第一步")
        gate.wait(10.0)
        if cancel():
            raise P.PipelineCancelled("任务已取消")
        return {"ok": True}

    win._start(slow_task, "慢任务")
    _pump(0.2)
    state_ok = (win._busy() and not win.btn_run.isEnabled() and not win.btn_micro.isEnabled()
                and win.btn_cancel.isEnabled() and win.progress.value() == 1
                and "进行中" in win.status.text())
    win.run_all()
    win.run_micro()
    dup_ok = win._busy() and win.status.text().startswith("进行中")
    win.cancel_task()
    gate.set()
    done = _wait(win)
    check("运行中：按钮禁用、取消可用、进度更新", state_ok)
    check("运行中重复点击被忽略（任务不冲突）", dup_ok)
    check("取消：任务被取消且界面恢复",
          done and win.status.text() == "已取消" and win.btn_run.isEnabled()
          and not win.btn_cancel.isEnabled() and not win._busy(), win.status.text())

    def fail_task(progress, cancel):
        raise RuntimeError("模拟失败")

    win._start(fail_task, "失败任务")
    done = _wait(win)
    check("失败：状态栏与日志给出错误信息且界面恢复",
          done and win.status.text().startswith("运行失败") and "模拟失败" in win.log.toPlainText()
          and win.btn_run.isEnabled() and not win.btn_cancel.isEnabled())

    win.combo.setCurrentIndex(win.combo.findData("sim"))
    win.chk_micro.setChecked(True)
    win.run_all()
    done = _wait(win)
    check("异步全流程（仿真）：完成并恢复按钮",
          done and win.status.text().startswith("完成") and win.btn_run.isEnabled()
          and not win.btn_cancel.isEnabled(), win.status.text())
    check("异步全流程：日志、图片与分类表已更新",
          win.log.blockCount() > 10 and win.tab_rd._pix is not None
          and win.tab_stft._pix is not None and win.table.rowCount() > 0
          and win.progress.value() == win.progress.maximum())
    check("异步全流程：仿真基线 5000 点 / 10 异常",
          "5000点" in win.status.text() and "异常10" in win.status.text(), win.status.text())

    win.combo.setCurrentIndex(win.combo.findData("sim_vehicle"))
    win.run_micro()
    done = _wait(win)
    check("仅微多普勒（车辆仿真）：全部判为车",
          done and win.status.text().startswith("完成") and "车" in win.status.text()
          and win.table.rowCount() > 0, win.status.text())

    win.close()
    _pump(0.1)


if __name__ == "__main__":
    run()
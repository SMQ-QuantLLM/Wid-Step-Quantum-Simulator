"""Wid desktop circuit tester. Run with python -m Wid or python Wid/gui.py."""

import multiprocessing as mp
from pathlib import Path
import re
import sys

if __name__ in ("__main__", "__mp_main__") and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "Wid"

try:
    from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
    from ._runner import serve, vault_readout
    from .quantum import (WID_LEADERS, ClockUnitary, NetworkState, WidJumpUnavailable, WidResult, encode_run, phase_oracle,
                          read_integer, read_run, read_slots, read_vault, select_amplitudes)
    from .quantum.wid_precision import wide
    from .quantum.wid_step import Endpoint
except ImportError as exc:
    raise SystemExit(f"{exc}\nInstall the GUI dependencies with python -m pip install './Wid[gui]'") from exc


BELL = """OPENQASM 2.0;
include "qelib1.inc";

qreg q[2];
creg c[2];

// Prepare a Bell pair
h q[0];
cx q[0], q[1];

measure q -> c;
"""
EXAMPLES = {
    "Bell pair": BELL,
    "Three-qubit GHZ": """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];

h q[0];
cx q[0], q[1];
cx q[1], q[2];
""",
    "Phase interference": """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];

h q[0];
t q[0];
h q[0];
cx q[0], q[1];
""",
    "Repeated ladder (QASM 3)": """OPENQASM 3.0;
include "stdgates.inc";
qubit[9] q;

h q[0];
for int k in [1:1000000000001] {
    for int j in [0:7] {
        cx q[j], q[j+1];
    }
}
""",
}


STYLE = """
QWidget { color: #203342; font-size: 14px; }
QMainWindow, QWidget#body { background: #eff4f5; }
QFrame#card { background: #ffffff; border: 1px solid #dbe4e7; border-radius: 10px; }
QLabel#title { font-size: 26px; font-weight: bold; color: #006e63; }
QLabel#heading { font-size: 17px; font-weight: bold; }
QLabel#hint, QCheckBox { color: #526675; font-size: 13px; }
QLabel#error { color: #ad3428; padding: 8px; background: #fff1ed; border-radius: 5px; }
QPushButton, QLineEdit {
    background: white; border: 1px solid #cbd9dd; border-radius: 6px; padding: 7px 10px;
}
QPushButton:hover { border-color: #22877e; background: #e8f7f4; }
QPushButton:pressed { background: #d3ece8; }
QPushButton:disabled { color: #899aa3; background: #f5f8f9; }
QPushButton#run { color: white; background: #00786b; padding: 10px 22px; border: none; font-weight: bold; }
QPushButton#run:hover { background: #006357; }
QPushButton#run:checked { background: #a73b2f; }
QPushButton::menu-indicator { subcontrol-position: right center; right: 6px; }
QComboBox, QSpinBox { min-height: 32px; }
QLineEdit:focus { border-color: #00786b; }
QPlainTextEdit { color: #e2edf7; background: #132739; border: none; border-radius: 7px;
                 font-size: 15px; selection-background-color: #36576e; }
QTableView { border: none; background: #ffffff; alternate-background-color: #f6f9fa;
             selection-background-color: #d2f0ed; selection-color: #12333b; }
QHeaderView::section { padding: 9px 5px; background: #eef4f6; color: #435967;
                       border: none; font-weight: bold; font-size: 13px; }
QSplitter::handle { background: transparent; }
QMenu, QComboBox QAbstractItemView { background: white; selection-background-color: #d2f0ed;
                                    selection-color: #203342; }
QMenu::item { padding: 8px 20px; }
QMenu::item:selected { background: #d2f0ed; }
"""


class QasmColors(G.QSyntaxHighlighter):
    tokens = re.compile(r'(?P<comment>//.*)|(?P<string>"[^"]*")|'
                        r'(?P<keyword>\b(?:OPENQASM|include|qreg|creg|qubit|bit|gate|for|in|int|measure)\b)|'
                        r'(?P<number>\b(?:\d+(?:\.\d+)?|pi)\b)')
    colors = dict(comment="#93afc3", string="#ffe1a5", keyword="#66e0c7", number="#ffbe94")

    def highlightBlock(self, text):
        if self.document().blockCount() > 20000 or text[:2].lower() == "0x":
            return
        for match in self.tokens.finditer(text):
            self.setFormat(match.start(), len(match[0]), G.QColor(self.colors[match.lastgroup]))


def _number(value):
    return format(value, ".7g") if isinstance(value, (int, float)) else wide.nstr(value, 7)


def _quantity(count, noun):
    return f"{count:,} {noun}" + ("s" if count != 1 else "")


def _amplitude(value):
    if not value.imag or abs(value.imag) < abs(value.real) * 1e-14:
        return _number(value.real)
    if not value.real:
        return _number(value.imag) + "i"
    sign = " + " if value.imag > 0 else " − "
    return _number(value.real) + sign + _number(abs(value.imag)) + "i"


class Results(C.QAbstractTableModel):
    """Render only visible rows, retaining even sampled words outside the ranking."""

    columns = ("State", "Probability", "Amplitude", "Count")

    def __init__(self, result, parent):
        super().__init__(parent)
        self.y_bits = result.y_bits
        if self.y_bits is not None:
            self.columns = ("y", "Magnitude", "Amplitude")
        self.values = dict([result.overlap]) if result.overlap else result.amplitudes
        self.counts = result.counts
        self.words = list(self.values) + [w for w in self.counts if w not in self.values]

    def rowCount(self, parent=C.QModelIndex()):
        return len(self.words)

    def columnCount(self, parent=C.QModelIndex()):
        return 4 if self.counts else 3

    def headerData(self, section, orientation, role):
        if role == C.Qt.DisplayRole:
            return self.columns[section] if orientation == C.Qt.Horizontal else str(section)

    def data(self, index, role):
        if not index.isValid():
            return
        word = self.words[index.row()]
        amp = self.values.get(word)
        col = index.column()
        if role == C.Qt.TextAlignmentRole:
            return C.Qt.AlignCenter
        if role == C.Qt.ToolTipRole:
            if col == 0:
                return word
            if col in (1, 2):
                return str(amp) if amp is not None else "Outside the amplitude ranking"
        if role == C.Qt.UserRole and col == 1 and amp is not None:
            return float(abs(amp)**2)
        if role == C.Qt.DisplayRole:
            if col == 0:
                if self.y_bits is not None:
                    return str(int(word[:self.y_bits][::-1], 2))
                return word
            if col == 3:
                return f"{self.counts.get(word, 0):,}"
            if amp is None:
                return "—"
            if col == 1:
                if self.y_bits is not None:
                    return _number(abs(amp))
                percent = abs(amp)**2 * 100
                return (_number(percent) if 0 < percent < .01 else f"{float(percent):.2f}") + "%"
            return _amplitude(amp)


class ProbabilityBar(W.QStyledItemDelegate):
    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        probability = index.data(C.Qt.UserRole)
        if probability is not None:
            rect = option.rect.adjusted(12, 0, -12, -4)
            rect.setTop(rect.bottom() - 2)
            painter.fillRect(rect, G.QColor("#dcebe8"))
            rect.setWidth(round(rect.width() * min(1., probability)))
            painter.fillRect(rect, G.QColor("#008777"))


def label(text, style="hint"):
    widget = W.QLabel(text)
    widget.setObjectName(style)
    widget.setTextFormat(C.Qt.PlainText)
    return widget


def button(text, action, shortcut=None):
    widget = W.QPushButton(text)
    widget.clicked.connect(action)
    if shortcut:
        widget.setShortcut(shortcut)
        widget.setToolTip(shortcut)
    return widget


def panel():
    card = W.QFrame()
    card.setObjectName("card")
    layout = W.QVBoxLayout(card)
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(12)
    return card, layout


class CircuitWindow(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wid · Circuit tester")
        self.resize(1120, 700)
        self.setMinimumSize(860, 550)
        self.setStyleSheet(STYLE)
        self.job = None
        self.worker = None
        self.timer = C.QTimer(self, interval=10)
        self.timer.timeout.connect(self.poll)
        self.elapsed = C.QElapsedTimer()

        body = W.QWidget(objectName="body")
        self.setCentralWidget(body)
        layout = W.QVBoxLayout(body)
        layout.setContentsMargins(20, 16, 20, 14)
        layout.setSpacing(14)
        header = W.QHBoxLayout()
        header.setSpacing(10)
        header.addWidget(label("Wid", "title"))
        header.addWidget(label("Circuit tester", "heading"))
        header.addStretch()
        self.open_button = button("Open file…", self.open_file, "Ctrl+O")
        header.addWidget(self.open_button)
        header.addWidget(button("Save as…", self.save_file, "Ctrl+S"))
        self.step_button = button("Wid Step", lambda: self.toggle_run(clock_action="step"), "F10")
        self.step_button.setToolTip("Advance one OpenQASM operation and inspect its state (F10).")
        header.addWidget(self.step_button)
        self.vault_button = button("Wid vault", lambda: self.toggle_run(clock_action="vault"), "Shift+F10")
        self.vault_button.setToolTip("Advance the Wid clock to the final amplitude slots (Shift+F10).")
        header.addWidget(self.vault_button)
        self.run_button = button("Run circuit", self.toggle_run, "Ctrl+Return")
        self.run_button.setObjectName("run")
        self.run_button.setCheckable(True)
        W.QShortcut(G.QKeySequence("Ctrl+Enter"), self, self.run_button.click)
        header.addWidget(self.run_button)
        layout.addLayout(header)

        split = W.QSplitter()
        split.setHandleWidth(14)
        split.setChildrenCollapsible(False)
        split.addWidget(self.input_panel())
        split.addWidget(self.output_panel())
        split.setSizes([455, 610])
        layout.addWidget(split, 1)
        footer = W.QHBoxLayout()
        self.status = label("Ready")
        footer.addWidget(self.status)
        footer.addStretch()
        footer.addWidget(label("Shift + F10 for Wid vault     Ctrl + Enter to run"))
        layout.addLayout(footer)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.editor.textChanged.connect(self.reset)
        self.words.textChanged.connect(self.reset)
        for field in (self.shots, self.seed, self.top, self.y_bits):
            field.valueChanged.connect(self.reset)
        self.editor.setPlainText(BELL)

    def input_panel(self):
        card, layout = panel()
        row = W.QHBoxLayout()
        row.addWidget(label("OpenQASM", "heading"))
        row.addStretch()
        self.examples = W.QPushButton("Examples    ")
        menu = W.QMenu(self.examples)
        for title, code in EXAMPLES.items():
            menu.addAction(title, lambda checked=False, text=code: self.replace_source(text))
        menu.addSeparator()
        menu.addAction("Build phase oracle…", self.build_oracle)
        self.examples.setMenu(menu)
        row.addWidget(self.examples)
        layout.addLayout(row)
        self.editor = W.QPlainTextEdit()
        self.editor.setPlaceholderText("Paste OpenQASM or a saved 0x record")
        font = G.QFont("monospace")
        font.setStyleHint(G.QFont.Monospace)
        self.editor.setFont(font)
        self.editor.setLineWrapMode(W.QPlainTextEdit.NoWrap)
        self.editor.document().setDocumentMargin(14)
        self.colors = QasmColors(self.editor.document())
        layout.addWidget(self.editor, 1)

        self.settings = W.QWidget()
        grid = W.QGridLayout(self.settings)
        grid.setContentsMargins(0, 0, 0, 0)
        self.mode = W.QComboBox()
        self.mode.addItems(["Shots and amplitudes", "Top states only", "Selected amplitudes",
                            "Rank y by magnitude  ·  x = 1 (e = 0)"])
        grid.addWidget(self.mode, 0, 0, 1, 3)
        self.fields = W.QWidget()
        fields = W.QGridLayout(self.fields)
        fields.setContentsMargins(0, 6, 0, 0)
        self.shots, self.seed, self.top = W.QSpinBox(), W.QSpinBox(), W.QSpinBox()
        self.shots.setRange(1, 1_000_000)
        self.seed.setRange(-2**31, 2**31 - 1)
        self.top.setRange(1, WID_LEADERS)
        self.shots_label = label("Shots")
        self.seed_label = label("Seed")
        for i, (caption, widget, value) in enumerate([
                (self.shots_label, self.shots, 1024), (self.seed_label, self.seed, 42),
                (label("Amplitudes"), self.top, WID_LEADERS)]):
            widget.setValue(value)
            widget.setMinimumWidth(72)
            widget.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
            fields.setColumnStretch(i, 1)
            fields.addWidget(caption, 0, i)
            fields.addWidget(widget, 1, i)
        self.y_label = label("y bits  ·  q[0] is the low bit")
        self.y_bits = W.QSpinBox()
        self.y_bits.setRange(0, 2**31 - 1)
        self.y_bits.setSpecialValueText("Auto")
        self.y_bits.setToolTip("Auto assumes 2b y wires, b work wires and b + 2 scratch wires. "
                               "Set a width to fix the next wire to 1 and all later wires to 0.")
        fields.addWidget(self.y_label, 0, 0, 1, 2)
        fields.addWidget(self.y_bits, 1, 0, 1, 2)
        self.y_label.hide()
        self.y_bits.hide()
        self.clock_u = W.QCheckBox("Use clock U (×3) after input preparation")
        self.clock_u.setToolTip("Read the initial single-qubit gates and replace the rest with ×3.")
        self.clock_u.setChecked(True)
        self.clock_u.hide()
        grid.addWidget(self.clock_u, 1, 0, 1, 3)
        self.clock_u.toggled.connect(lambda: self.change_mode(self.mode.currentIndex()))
        self.words = W.QLineEdit()
        self.words.setPlaceholderText("Full bitstrings, e.g. 00, 11")
        self.words.hide()
        grid.addWidget(self.fields, 2, 0, 1, 3)
        grid.addWidget(self.words, 3, 0, 1, 3)
        layout.addWidget(self.settings)
        return card

    def output_panel(self):
        card, layout = panel()
        heading = W.QHBoxLayout()
        heading.addWidget(label("Results", "heading"))
        heading.addStretch()
        heading.addWidget(label("q[0] first"))
        self.copy_slots = button("Copy slots", lambda: self.copy(
            self.position if self.position is not None else self.live.register, "Oracle integer"))
        self.copy_slots.setToolTip("Copy the integer. Paste it and use Wid vault to read its amplitude slots.")
        heading.addWidget(self.copy_slots)
        layout.addLayout(heading)
        self.summary = label("")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.activity = label("")
        self.activity.setWordWrap(True)
        layout.addWidget(self.activity)
        self.workspace_note = label("")
        self.workspace_note.setWordWrap(True)
        self.workspace_note.setStyleSheet("color: #934800")
        layout.addWidget(self.workspace_note)
        self.error = label("", "error")
        self.error.setWordWrap(True)
        self.error.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        layout.addWidget(self.error)
        self.table = W.QTableView()
        self.table.setAlternatingRowColors(True)
        self.table.setTextElideMode(C.Qt.ElideMiddle)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(W.QTableView.SelectRows)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(43)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.setItemDelegateForColumn(1, ProbabilityBar(self.table))
        layout.addWidget(self.table, 1)
        self.address_label = label("")
        layout.addWidget(self.address_label)
        row = W.QHBoxLayout()
        self.copy_address = button("Copy address", lambda: self.copy(self.address, "Address"))
        self.copy_amps = button("Copy amplitudes", self.copy_amplitudes)
        self.copy_record = button("Copy record", lambda: self.copy(self.record or self.preview, "Record"))
        self.copy_record.setToolTip("Paste this hexadecimal record into the editor to replay it.")
        row.addWidget(self.copy_amps)
        row.addWidget(self.copy_record)
        row.addWidget(self.copy_address)
        row.addStretch()
        layout.addLayout(row)
        return card

    def replace_source(self, text):
        # Replace as one undoable edit so loading an example preserves drafts.
        self.editor.selectAll()
        self.editor.insertPlainText(text)
        self.editor.moveCursor(G.QTextCursor.Start)
        self.editor.setFocus()

    def build_oracle(self):
        text, ok = W.QInputDialog.getText(self, "Phase oracle", "Marked states, separated by commas", text="10")
        if ok:
            words = text.replace(",", " ").split()
            try:
                self.replace_source(phase_oracle(len(words[0]) if words else 0, words))
            except ValueError as exc:
                W.QMessageBox.warning(self, "Invalid marked states", str(exc))

    def open_file(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Open circuit", "", "OpenQASM (*.qasm *.qasm2 *.qasm3 *.txt);;All files (*)")
        if path:
            try:
                self.replace_source(Path(path).read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeError) as exc:
                W.QMessageBox.warning(self, "Could not open file", str(exc))

    def save_file(self):
        path, _ = W.QFileDialog.getSaveFileName(self, "Save circuit", "circuit.qasm", "OpenQASM (*.qasm);;All files (*)")
        if path:
            try:
                Path(path).write_text(self.editor.toPlainText(), encoding="utf-8")
                self.status.setText("Saved " + Path(path).name)
            except OSError as exc:
                W.QMessageBox.warning(self, "Could not save file", str(exc))

    def copy(self, value, name):
        W.QApplication.clipboard().setText(hex(value))
        self.status.setText(name + " copied")

    def copy_amplitudes(self):
        model = self.table.model()
        if model.y_bits is None:
            lines = (f"{word}\t{amp}" for word, amp in model.values.items())
        else:
            lines = (f"{int(word[:model.y_bits][::-1], 2)}\t{abs(amp)}\t{amp}\t{word}"
                     for word, amp in model.values.items())
        W.QApplication.clipboard().setText("\n".join(lines))
        self.status.setText("Amplitudes copied")

    def change_mode(self, mode):
        self.fields.setVisible(mode != 2)
        self.words.setVisible(mode == 2)
        for widget in (self.shots_label, self.shots, self.seed_label, self.seed):
            widget.setVisible(mode == 0)
        self.y_label.setVisible(mode == 3)
        self.y_bits.setVisible(mode == 3)
        self.clock_u.setVisible(mode == 1)
        self.reset()

    def using_clock_u(self):
        return self.mode.currentIndex() == 1 and self.clock_u.isChecked()

    def enable_clock(self):
        prefix = self.editor.document().firstBlock().text().lstrip()[:10].lower()
        self.step_button.setEnabled(not self.using_clock_u() and not prefix.startswith("0x"))
        self.vault_button.setEnabled(True)

    def reset(self):
        self.manual_step = 0
        self.enable_clock()
        self.address = self.record = self.live = self.position = self.preview = None
        self.activity.hide()
        self.workspace_note.hide()
        self.input_progress = ""
        self.copy_record.setText("Copy record")
        self.copy_slots.setText("Copy slots")
        self.copy_slots.setEnabled(False)
        self.copy_address.setEnabled(False)
        self.copy_record.setEnabled(False)
        self.copy_amps.setEnabled(False)
        self.address_label.setText("Wid clock address will appear here")
        self.summary.setText("Clock U uses the initial single-qubit gates and replaces the remaining gates."
                             if self.using_clock_u() else
                             "Wid vault returns final amplitudes. Run circuit uses the selected output mode.")
        self.error.hide()
        self.status.setText("Ready")
        self.show_results(None)

    def show_results(self, result, *, clock=False):
        old = self.table.model()
        model = Results(result, self.table) if result is not None else None
        self.table.setModel(model)
        self.table.verticalHeader().setVisible(clock and result is not None and not result.requested)
        if old is not None:
            old.deleteLater()
        if model is None:
            return
        if not model.words:
            self.summary.setText("No nonzero amplitudes with x = 1 and clean scratch wires")
            return
        width = len(model.words[0])
        details = [_quantity(width, "qubit")]
        if result.y_bits is not None:
            details.append(f"{result.y_bits} y bits  ·  x = 1")
        if result.overlap:
            details.append("Overlap only")
        elif result.shots:
            details.extend([_quantity(len(result.shots), "shot"),
                            _quantity(len(result.counts), "observed state")])
            if len(model.words) > len(model.values):
                details.append("— outside ranking")
        else:
            details.append(_quantity(len(model.values), "amplitude"))
        if result.projected:
            details.append("Estimated")
        if self.job and self.job[2] and not clock:
            if self.live is not None:
                derived = self.live.derived | (model.values.keys() - self.live.amplitudes.keys())
                count = len(derived.intersection(model.values))
                if count:
                    details.append(f"{count:,} derived from slots")
            if self.position is not None:
                state = read_integer(self.position)
                if isinstance(state, NetworkState) and not self.job[1]["bitstrings"]:
                    details.append(f"Fixed positions 0–{len(model.values)-1}")
                details.append(f"Integer step {state.step:,}")
        self.summary.setText("  ·  ".join(details))

    def start_worker(self):
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.worker = ctx.Process(target=serve, args=(child,), daemon=True)
        try:
            self.worker.start()
        finally:
            child.close()

    def stop_worker(self):
        if self.worker is None:
            return
        self.pipe.close()
        if self.worker.is_alive():
            self.worker.terminate()
        if self.worker.pid is not None:
            self.worker.join()
        self.worker.close()
        self.worker = None

    def toggle_run(self, *, jump=False, clock_action=None, trace=False):
        if self.job is not None:
            self.stop_worker()
            self.finish("Stopped")
            return
        previous = self.manual_step
        self.reset()
        mode = self.mode.currentIndex()
        if mode in (1, 3) and not clock_action and not jump:
            clock_action = "vault"
        options = dict(top=self.top.value(), top_only=jump or bool(clock_action),
                       bitstrings=self.words.text() if mode == 2 else None)
        if mode == 1 and clock_action:
            options["rank_only"] = True
        if self.using_clock_u():
            options["oracle"] = ClockUnitary()
        if mode == 3:
            options["y_bits"] = self.y_bits.value() or "auto"
        if not jump and not clock_action:
            options.update(shots=self.shots.value(), seed=self.seed.value())
        self.job = self.editor.toPlainText(), options, jump, jump and trace
        source = self.job[0]
        saved = source.lstrip()[:2].lower() == "0x"
        if saved and (clock_action == "vault" or jump):
            try:
                raw = int(source, 16)
                if clock_action == "vault":
                    # A submitted request uses the live clock. Only pasted
                    # output integers take the direct readout path.
                    from .quantum.wid_register import _START, _request, _tag
                    if _tag(raw) != _START:
                        state = read_vault(raw, limit=options["top"], words=options["bitstrings"],
                                           y_bits=options.get("y_bits"), rank_only=mode == 1)
                        self.show_clock(raw, state.register, True, state.amplitude_coordinate, state.step)
                        return
                    if mode == 1:
                        raw = encode_run(_request(raw)[0], top=options["top"], top_only=True)
                else:
                    stored = vault_readout(raw, options["top"], y_bits=options.get("y_bits"))
                    if stored is not None:
                        record, coordinate, tick = stored
                        if options["bitstrings"]:
                            record = select_amplitudes(raw, options["bitstrings"])
                        self.show_clock(raw, record, True, coordinate, tick)
                        return
            except (ValueError, WidJumpUnavailable) as exc:
                self.finish("Invalid integer", str(exc))
                return
        if clock_action:
            self.job += (clock_action, previous)
        self.elapsed.start()
        request = self.job
        if clock_action == "vault":
            # Issue the real Wid pulse before even starting a worker. The worker
            # receives its result, so it cannot issue a second pulse for Vault.
            try:
                if not saved:
                    raw = encode_run(source, top=options["top"], top_only=True,
                                     bitstrings=options["bitstrings"])
                endpoint = Endpoint.seek(raw)
            except (ArithmeticError, ValueError) as exc:
                self.finish("Could not advance the Wid clock", str(exc))
                return
            request = (endpoint, *self.job[1:])
            self.address = endpoint.register
            self.copy_address.setEnabled(True)
            self.address_label.setText(f"Wid endpoint  ·  low 64 bits  0x{self.address & ((1<<64)-1):016x}")
            self.seek_ms = self.elapsed.elapsed()
        try:
            if self.worker is None or not self.worker.is_alive():
                self.stop_worker()
                self.start_worker()
            self.pipe.send(request)
        except OSError as exc:
            self.stop_worker()
            self.finish("Could not start", str(exc))
            return
        self.editor.setReadOnly(True)
        self.settings.setEnabled(False)
        self.open_button.setEnabled(False)
        self.examples.setEnabled(False)
        self.step_button.setEnabled(False)
        self.vault_button.setEnabled(False)
        self.run_button.setChecked(True)
        self.run_button.setText("Stop")
        self.summary.setText(f"Wid vault  ·  Endpoint reached in {self.seek_ms} ms  ·  Resolving slots…"
                             if clock_action == "vault" else
                             "Advancing the circuit clock…" if clock_action else
                             "Reading oracle inputs…" if jump else "Evaluating circuit…")
        self.timer.start()

    def show_address(self, value):
        self.address = value
        self.copy_address.setEnabled(True)
        digits = hex(value)
        self.address_label.setText(f"Wid clock   {digits[:12]}…{digits[-10:]}")

    def show_clock(self, raw, record, finished, coordinate, tick):
        self.position = raw
        self.manual_step = 0 if finished else tick
        self.address = coordinate
        self.copy_address.setEnabled(coordinate is not None)
        if coordinate is None:
            self.address_label.setText("Replayed saved amplitudes")
        elif coordinate.bit_length() > 64:
            self.address_label.setText(f"Wid endpoint  ·  low 64 bits  0x{coordinate & ((1<<64)-1):016x}")
        else:
            self.address_label.setText(f"Wid clock   0x{coordinate:016x}")
        self.copy_slots.setEnabled(True)
        self.copy_slots.setText("Copy integer" if finished else "Copy step")
        result = read_run(record)
        self.copy_amps.setEnabled(bool(result.amplitudes))
        self.show_results(result, clock=True)
        if finished:
            self.record = record
            self.copy_record.setEnabled(True)
        label = "Final amplitudes" if finished else "Intermediate amplitudes"
        if self.job[1].get("oracle") is not None and coordinate is not None:
            label = "Clock U (×3)  ·  Initial single-qubit gates only  ·  q[0] is the low bit"
        if result.y_bits is not None:
            label += f"  ·  {result.y_bits} y bits  ·  x = 1"
            if not result.amplitudes:
                label += "  ·  No nonzero amplitudes"
        if finished and result.requested and not self.job[1]["bitstrings"]:
            if self.job[1].get("rank_only"):
                label += "  ·  Stored positions sorted by probability"
            elif all(int(word, 2) == i for i, word in enumerate(result.amplitudes)):
                label += f"  ·  Fixed positions 0–{len(result.amplitudes)-1}"
            else:
                label += "  ·  Selected positions"
        if tick is not None:
            label += f"  ·  After {_quantity(tick, 'gate')}"
        self.summary.setText(label)
        self.finish("Circuit complete  ·  Wid Step restarts" if finished else
                    "Paused  ·  Wid Step advances one gate")

    def poll(self):
        self.status.setText(f"Running  ·  {self.elapsed.elapsed()/1000:.1f} s")
        while self.pipe.poll():
            try:
                kind, value = self.pipe.recv()
            except (EOFError, OSError):
                self.stop_worker()
                self.finish("Run failed", "The worker exited before returning a record.")
                return
            if kind == "address":
                self.show_address(value)
            elif kind == "vault_tick":
                self.activity.setText(f"Wid vault  ·  Clock at gate {value:,}  ·  Resolving output slots…")
                self.activity.show()
            elif kind == "vault_stream":
                storage, rank, stage, done, total, work = value
                detail = f"  ·  {work:,} block operations" if work else ""
                self.activity.setText(f"{stage}  ·  {done:,} of {total:,}  ·  {storage}{detail}")
                self.activity.show()
                if storage == "on demand":
                    self.workspace_note.setText(
                        f"Recomputing blocks of a 2^{rank} coefficient table within the memory budget. "
                        "A full ranking can take a very long time.")
                    self.workspace_note.show()
                else:
                    self.workspace_note.hide()
            elif kind == "vault_result":
                record, coordinate, tick = value
                self.show_clock(record, record, True, coordinate, tick)
                self.status.setText(f"Wid vault  ·  Endpoint {self.seek_ms} ms  ·  Results {self.elapsed.elapsed()} ms")
                return
            elif kind == "manual":
                self.show_clock(*value)
                return
            elif kind == "gates":
                if self.table.model() is None:
                    self.summary.setText(f"Reading gates  ·  {value:,} processed")
            elif kind == "planning":
                inputs, count = value
                self.summary.setText(f"Checking {count:,} output positions  ·  "
                                     f"First position needs {_quantity(inputs, 'input')}")
            elif kind == "narrow":
                current, limit = value
                self.input_progress = f"Input {current:,} of {limit:,}  ·  "
            elif kind == "dependency_step":
                done, length, budget, coordinate = value
                self.activity.setText(f"{self.input_progress}Wid Step  ·  {done:,} of {length:,} gates"
                                      f"  ·  Clock 0x{coordinate:016x}"
                                      f"  ·  {budget / (1 << 20):,.1f} MiB available")
                self.activity.show()
            elif kind == "predecessors":
                done, length, inputs, budget = value
                if inputs > 1:
                    self.input_progress = ""
                self.activity.setText(f"{self.input_progress}Reading {_quantity(inputs, 'predecessor')}"
                                      f"  ·  {done:,} of {length:,} gates"
                                      f"  ·  {budget / (1 << 20):,.1f} MiB available")
                self.activity.show()
            elif kind == "inverse":
                current, limit, inputs, tick = value
                self.input_progress = ""
                self.activity.setText(f"Wid Step  ·  Output {current:,} of {limit:,}"
                                      f"  ·  {_quantity(inputs, 'input')}  ·  Gate {tick+1:,}")
                self.activity.show()
            elif kind == "workspace":
                self.workspace_note.setText(f"Early read exceeded its workspace. {value}")
                self.workspace_note.show()
            elif kind == "pending":
                filled, count, total = value
                self.activity.setText(f"Forward calculation  ·  {count-filled:,} unresolved outputs"
                                      f"  ·  {total:,} gates")
                self.activity.show()
            elif kind == "step":
                step, snapshot, total = value
                gates = f"{step:,} of {total:,}" if total else f"{step:,}"
                self.activity.setText(f"Forward calculation  ·  Oracle step {gates}")
                self.activity.show()
                if snapshot is not None:
                    self.position = snapshot
                    self.copy_slots.setEnabled(True)
                    self.copy_slots.setText("Copy step")
            elif kind == "preview":
                self.preview = value
                result = read_run(value)
                self.show_results(result)
                self.copy_amps.setEnabled(True)
                self.copy_record.setText("Copy preview")
                self.copy_record.setEnabled(True)
                count = len(result.amplitudes)
                label = "Selected outputs" if self.job[1]["bitstrings"] else "Fixed output positions"
                self.summary.setText(f"Early read  ·  {label}  ·  {_quantity(count, 'full-circuit amplitude')}")
                return
            elif kind == "position":
                self.position = value
                state = read_integer(value)
                self.copy_slots.setEnabled(True)
                self.copy_slots.setText("Copy integer")
                if self.table.model() is None:
                    self.summary.setText(f"Reading output positions  ·  {state.step:,} gates")
            elif kind in ("slots", "slot_source"):
                self.live = read_slots(value)
                self.copy_slots.setEnabled(True)
                if kind == "slot_source":
                    continue
                amps = self.live.amplitudes
                self.show_results(WidResult("", 0, self.live.capacity, (), {}, amps))
                self.copy_amps.setEnabled(True)
                self.summary.setText(f"Full-circuit amplitudes  ·  {len(amps):,} of {self.live.capacity:,} slots filled"
                                     f"  ·  {len(self.live.derived):,} derived")
            elif kind == "error":
                self.finish("Run failed", value)
                return
            elif kind == "done":
                self.record = value
                self.complete(f"Complete  ·  {self.elapsed.elapsed()/1000:.3f} s")
                return

    def complete(self, status):
        self.show_results(read_run(self.record))
        self.preview = None
        self.copy_record.setText("Copy record")
        self.copy_record.setEnabled(True)
        self.copy_amps.setEnabled(True)
        if self.address is None:
            self.address_label.setText("Replayed saved record")
        self.finish(status)

    def finish(self, status, error=None):
        self.timer.stop()
        self.activity.hide()
        if self.record is not None:
            self.workspace_note.hide()
        self.job = None
        self.editor.setReadOnly(False)
        self.settings.setEnabled(True)
        self.open_button.setEnabled(True)
        self.examples.setEnabled(True)
        self.enable_clock()
        self.run_button.setChecked(False)
        self.run_button.setText("Run circuit")
        self.status.setText(status)
        if self.table.model() is None:
            self.summary.setText("No completed record")
        elif self.live is not None and self.record is None:
            self.summary.setText(f"Partial readout  ·  {len(self.live.amplitudes):,} full-circuit amplitudes")
        if error:
            self.error.setText(error[:600])
            self.error.show()

    def closeEvent(self, event):
        self.stop_worker()
        if self.job is not None:
            self.finish("Stopped")
        super().closeEvent(event)


def main():
    mp.freeze_support()
    app = W.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    window = CircuitWindow()
    window.show()
    window.toggle_run()  # Populate the built-in Bell example with a real run.
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

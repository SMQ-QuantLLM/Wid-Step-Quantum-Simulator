License: Apache 2.0

# Note

I am NOT responsible if this is used for any unlawful thing, the user assumes ALL responsibility!!!

Ideal settings are as follows:

<img width="1101" height="693" alt="image" src="https://github.com/user-attachments/assets/958cabaf-bb61-4fb9-a002-8c015ceb9920" />

Wid can INSTANTLY evaluate the true top amps of ANY Quantum circuit that will fit in it.

Settings for this: "Top States only" combined with "Wid Vault"

# Wid Quantum Simulator

Wid is a classical simulator for OpenQASM circuits, a desktop circuit tester,
and a Python library for reversible integer clocks. Start with qubits in
the all-zero state, inspect the effect of a gate, look up a complex
amplitude, rank up to 16 outputs, or sample measurement outcomes. Wid can
save the resulting rows in one integer and read them back without running
the circuit again.

> **Which operator are you testing?** In the desktop app, **Top states only**
> starts with **Use clock U (×3) after input preparation** checked. This
> keeps the opening single-qubit gates and replaces the first multi-qubit
> gate and everything after it with multiplication by three. **Clear the
> checkbox to rank the full QASM circuit.** In Python, full-circuit ranking
> is the default for `vault(text, rank_only=True)`. Pass
> `oracle=ClockUnitary()` to reproduce the desktop clock experiment.

| I want to… | Start here |
| --- | --- |
| Run a circuit and interpret the output | [Installation](#installation) · [First circuit](#first-circuit) · [Desktop guide](#desktop-guide) |
| Select rows, rank probabilities or sample shots | [Python API](#python-api) · [OpenQASM support](#openqasm-support) |
| Save a result and find out what can be recovered | [Saving and reopening results](#saving-and-reopening-results) |
| Compare two operators on the same input | [Circuit and clock compared](#circuit-and-clock-compared) · [Programmable oracles](#programmable-oracles) |
| Understand the mathematics | [Amplitudes and interference](#amplitudes-and-interference) · [Clock coordinates](#two-clock-coordinates) · [Packed inverse](#the-six-band-inverse) · [Ranking](#when-top-k-is-exact) |
| Evaluate a wide circuit or diagnose a failure | [Large circuits and workspace](#large-circuits-and-workspace) · [Troubleshooting](#troubleshooting) |
| Check the implementation | [Tests and source map](#tests-and-source-map) |

## Installation

Use **Python 3.10 or newer**. Run the shell commands below from the directory
that contains the `Wid` folder. On systems where the interpreter is named
`python3`, substitute `python3` for `python`.

```sh
python -m pip install "./Wid[gui]"
python -m Wid
```

If your shell is already inside the `Wid` folder, install with
`python -m pip install ".[gui]"`. Run `python -m Wid` from its parent
directory to use the local source, or run `wid-gui` after installation.
For development, `python -m pip install -e ".[gui]"` keeps the installation
linked to your checkout. Restart the app after editing the code so the
window and its background worker load the same version.

The installed desktop command is `wid-gui`. From a source checkout you can
also run `python Wid/gui.py` once the GUI dependencies are available. To
check the Python API without opening a window, try a one-gate circuit.

```python
from Wid import jump

assert jump("qreg q[2]; x q[0];") == {"10": 1 + 0j}
```

### Choose an installation

| What you need | Install from the parent directory | Dependencies |
| --- | --- | --- |
| Desktop app and both OpenQASM readers | `python -m pip install "./Wid[gui]"` | PyQt5, NumPy, mpmath, OpenQASM 3 parser |
| Python API for OpenQASM 2 and static OpenQASM 3 | `python -m pip install "./Wid[qasm3]"` | NumPy, mpmath, `openqasm3[parser]` |
| Python API for OpenQASM 2 | `python -m pip install "./Wid[quantum]"` | NumPy and mpmath |
| Integer clock, positions and ordinary Python oracles | `python -m pip install ./Wid` | Python standard library at runtime |

The distribution name is `wid-jump`. Python imports use `Wid` with a capital
`W`. For a portable project, copy the entire `Wid/` directory beside your
script and install the dependencies for the features you use. The simulator
runs independently of the parent project, model files and PyTorch.

## First circuit

The desktop app opens with a Bell pair. Press **Wid Jump** to see `00` and `11`,
each with probability 50%. To see a change that probabilities alone can't
show, paste this circuit into the editor. The final `s` gate multiplies the
amplitude of `11` by the imaginary unit.

```qasm
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];

h q[0];
cx q[0], q[1];
s q[1];
```

Leave **Shots and amplitudes** selected and press **Wid Step** three times.
Each row below lists the nonzero amplitudes
after that step. Here `a = 1/√2 ≈ 0.70710678`.

| Step | Operation | Amplitudes | What changed |
| --- | --- | --- | --- |
| 0 | Input | `00 → 1` | Both qubits start at zero. |
| 1 | `h q[0]` | `00 → a`, `10 → a` | The first qubit is in superposition. |
| 2 | `cx q[0], q[1]` | `00 → a`, `11 → a` | The two bits now agree in every possible measurement. |
| 3 | `s q[1]` | `00 → a`, `11 → i·a` | The relative phase changes. The probabilities stay at 50% each. |

To try the same experiment in Python, save this as `bell.py` beside
`Wid/` and run `python bell.py`.

```python
from Wid import jump

circuit = "qreg q[2]; h q[0]; cx q[0],q[1]; s q[1];"
amps = jump(circuit, bitstrings="00, 01, 10, 11")
for word, amp in amps.items():
    print(f"{word}  {amp.real:+.6f}{amp.imag:+.6f}j  {abs(amp)**2:.1%}")
```

```text
00  +0.707107+0.000000j  50.0%
01  +0.000000+0.000000j  0.0%
10  +0.000000+0.000000j  0.0%
11  +0.000000+0.707107j  50.0%
```

### Reading a result

- **Bit order** follows register declaration order, with index zero first.
  In a two-qubit register, `x q[0];` produces `10`. Keep leading zeros.
- **Amplitude** is a complex coefficient. The GUI uses `i` and Python uses
  `j` for the imaginary unit. Its phase can affect later interference.
- **Probability** is `abs(amp)**2`. A selection or ranking can cover only
  part of the state, so its probabilities can sum to less than one.
- **Count** is the number of times a word appeared in the sampled shots.
  A word can have positive probability and zero observed occurrences.
- **Missing and zero are different**. An explicit `0j` is a resolved
  coefficient. A dash in the GUI means a sampled word has no amplitude in
  the displayed ranking. An empty live slot is `None`.

### Amplitudes and interference

For $n$ qubits, let $G_1$ be the first gate in the source and $G_m$ the
last. Each gate acts on its specified wires and leaves the others alone.
The circuit operator and the amplitude of an output word $w$ are

$$
U_{\mathrm{circuit}}=G_m\cdots G_2G_1,\qquad
\psi(w)=\langle w|U_{\mathrm{circuit}}|0^n\rangle
       =U_{\mathrm{circuit}}[w,0].
$$

The zero in the last expression selects the input column. This is why
Wid can answer a question about a circuit without constructing every
column of its $2^n\times 2^n$ matrix. How much of the first column it
needs depends on the gates and the rows requested.

If $\psi(w)=a+ib$, the Born probability is $p(w)=a^2+b^2$. For a normalized
state, $\sum_w p(w)=1$. In the example above the final state is

$$
|\psi\rangle=\frac{|00\rangle+i|11\rangle}{\sqrt{2}}.
$$

Both words have probability $1/2$. Their relative phase matters when
later gates mix them. For a one-wire example, apply a Hadamard twice.
The first gives $(|0\rangle+|1\rangle)/\sqrt{2}$. The second adds the
two contributions to `0` and subtracts them for `1`.

$$
H=\frac{1}{\sqrt{2}}
\begin{pmatrix}1&1\\1&-1\end{pmatrix},\qquad
H^2|0\rangle=\tfrac12(1+1)|0\rangle+\tfrac12(1-1)|1\rangle=|0\rangle.
$$

This cancellation explains why Wid must combine contributions to each
word **before** ranking that word. Keeping only the largest individual
contributions could change the answer.

### Circuit and clock compared

This example makes the operator choice visible in both the labels and
the phases. The QASM circuit entangles wires 0 and 2, then applies `s`.
The clock experiment uses the opening Hadamard and maps numeric labels
$0,1$ to $0,3$. Wire 0 is the low bit for this multiplication, so Wid
prints the number 3 as `110` on three wires.

```python
from math import sqrt
from Wid.quantum import ClockUnitary, vault

text = "qreg q[3]; h q[0]; cx q[0],q[2]; s q[2];"
circuit = vault(text, rank_only=True).read()
clock = vault(text, rank_only=True, oracle=ClockUnitary()).read()

assert set(circuit) == {"000", "101"}
assert set(clock) == {"000", "110"}
assert abs(circuit["101"] - 1j/sqrt(2)) < 1e-14
assert abs(clock["110"] - 1/sqrt(2)) < 1e-14
```

| Experiment | Output with probability ½ | Other output with probability ½ |
| --- | --- | --- |
| Full QASM circuit | `000` with amplitude $1/\sqrt{2}$ | `101` with amplitude $i/\sqrt{2}$ |
| Clock U after preparation | `000` with amplitude $1/\sqrt{2}$ | `110` with amplitude $1/\sqrt{2}$ |

Both results are normalized. Checking the probabilities alone would
miss the difference between the two experiments.

## Desktop guide

Use **Open file…** to load a UTF-8 `.qasm`, `.qasm2`, `.qasm3` or `.txt`
file. **Examples** includes a Bell pair, a three-qubit GHZ state, phase
interference and a repeated OpenQASM 3 ladder. **Save as…** writes the
current editor contents. To save a computed result, use the copy controls.

| Action | Shortcut | What it does |
| --- | --- | --- |
| Open file | `Ctrl+O` | Load circuit text into the editor. |
| Save as | `Ctrl+S` | Save the editor contents. |
| Wid Step | `F10` | Advance one emitted operation and show the resulting state. |
| Wid vault | `Shift+F10` | Seek to the endpoint and save up to 16 automatic outputs or all the words you selected. |
| Wid Jump | `F9` | Request amplitudes without sampling. Can publish early reads. |
| Run circuit | `Ctrl+Enter` | Use the selected run mode, including shots when requested. |
| Stop | Click the active run button | Terminate the worker. Any completed preview remains available. |

### Choose the output

- **Shots and amplitudes** uses the shot count and seed with **Run circuit**.
  The count column includes sampled words outside the amplitude list.
- **Top states only** ranks outputs by decreasing probability with either
  **Run circuit** or **Wid vault**. **Use clock U (×3) after input preparation**
  starts checked. It reads the initial single-qubit operations up to the first
  multi-qubit gate, then replaces the rest of the program with the clock
  permutation. Clear the checkbox to evaluate all the QASM gates. A pasted
  result can only rank the rows that it contains.
- **Selected amplitudes** accepts full words separated by commas or whitespace.
  Try `11, 00, 01` on the first circuit. The result follows that order and
  includes the zero at `01`. Vault and Jump accept longer lists subject to
  available workspace. Explicit words take precedence over **Amplitudes**.
- **Rank y by magnitude · x = 1 (e = 0)** fixes the work register to one
  and the scratch wires to zero before ranking. **Wid Step** shows the
  matching rows at the current gate. Use **Wid vault** or **Run circuit**
  to get the final [y ranking](#rank-y-with-x--1).

The **Amplitudes** control ranges from 1 to 16. Automatic output on wide
circuits can return **Fixed positions** when Wid can evaluate selected
rows through a wire network. These are the first `k` binary labels, starting
with the all-zero word. Their global probability ranks are unknown. Use
**Top states only** with **Run circuit** or **Wid vault** to request a ranking.

### Pausing, tracing and replay

**Wid Step** displays *intermediate* amplitudes until the last operation.
The numbered rows show the strongest nonzero amplitudes at this step.
Position 0 is the strongest. Each row keeps its original basis word.
Explicit selections keep their requested order.
While paused, use **Wid vault** to go to the end. Editing the source or
changing settings resets the paused clock. Stepping again after completion
starts a fresh circuit.

**Trace positions during Jump** requests snapshots as Wid works. A trace
can continue after an early read and can cost much more than an
amplitude-only request. For a programmatic trace, use
`jump(text, on_position=callback)`.

An **Early read** contains resolved final coefficients. The final ranking
may contain different words. **Copy preview** saves the current early read.
**Copy step** saves the state at the displayed gate. **Copy slots** saves
the live output fields and any rules that let Wid infer other words.
The desktop app can reuse a completed result for matching source and
settings. A saved record can supply fewer rows than it holds. To request
more rows than a record contains, evaluate the original source.

## Python API

Each example below is independent. Pass OpenQASM **text** to the circuit
functions. For a file, use `Path("circuit.qasm").read_text(encoding="utf-8-sig")`.

| Goal | Entry point | Return value |
| --- | --- | --- |
| Get automatic amplitudes | `Wid.jump(text, top=16)` | Dictionary of ranked or fixed output words |
| Rank the full QASM output | `vault(text, rank_only=True).read()` | Dictionary of up to 16 nonzero amplitudes, strongest first |
| Rank the prepared input after clock multiplication | `vault(text, rank_only=True, oracle=ClockUnitary()).read()` | Dictionary of clock outputs in probability order |
| Rank y with x fixed to one | `Wid.rank_y(text, y_bits=3)` | Dictionary from integer y to complex amplitude in magnitude order |
| Read specific words | `Wid.jump(text, bitstrings=["11", "01"])` | Dictionary in first-requested order |
| Get a live clock | `WidOracle.submit(encode_run(text)).circuit_clock()` | `CircuitClock` |
| Jump from a live clock to the end | `clock.vault()` | `VaultState` with a result-only integer |
| Get shots, counts and amplitudes | `run(text, shots=1024, seed=42)` | `WidResult` |
| Save amplitude results from Jump | `jump_record(encode_run(text))` | Integer record |
| Save a run with ordered shots | `read_position(encode_run(text))` | Pair of integer record and `WidResult` |
| Inspect a completed result | `read_run(record)` | `WidResult` with amplitudes, available shots and result flags |
| Inspect a raw state | `read_integer(job.positions())` | `IntegerState` or `NetworkState` |

Import circuit helpers from `Wid.quantum`. The top-level `Wid.jump`,
`Wid.vault` and `Wid.rank_y` load the quantum engine on demand.
The lowercase `wid_jump` function in `Wid.clock` moves an integer clock.
The circuit function `jump` evaluates or reads amplitudes.

### Requesting amplitudes

```python
from Wid import jump
from Wid.quantum import run

text = "qreg q[3]; h q[0]; cx q[0],q[2];"
leaders = jump(text, top=2)
chosen = jump(text, bitstrings=["101", "001", "000", "101"])

assert set(leaders) == {"000", "101"}
assert list(chosen) == ["101", "001", "000"]
assert chosen["001"] == 0j

result = run(text, jump_only=True)
assert result.shots == () and result.counts == {}
print(result.amplitudes)
```

`bitstrings` accepts a string or an iterable of strings. Wid removes
duplicates while preserving the first occurrence. A request with explicit
words takes priority over the ranking size. For a fresh circuit request,
`top` must be positive when ranking, and the ranking is capped at
`WID_LEADERS`, currently 16. Ties at the cutoff can yield different
equally strong words across evaluation paths.

### Stepping and vaulting

```python
from Wid import advance
from Wid.quantum import WidOracle, encode_run, read_top

text = "qreg q[2]; h q[0]; cx q[0],q[1]; s q[1];"
job = WidOracle.submit(encode_run(text, top=2))
clock = job.circuit_clock(workspace_mib=256)

start = clock.coordinate
first = clock.step()
assert first.step == 1 and set(first.read()) == {"00", "10"}
assert clock.coordinate == advance(64, start, -1)

end = clock.vault(progress=lambda tick: print("Endpoint reached at gate", tick))
assert clock.finished and end.step == 3
assert end.amplitude_coordinate == advance(64, start, -3)
assert end.register == end.vault_record
assert read_top(end.register) == end.read()
print(end.read())
```

- `clock.state` exposes the current snapshot. `clock.step(0)` holds it.
  `clock.step(n)` advances up to `n` operations. Advancing past the end
  raises `StopIteration` and leaves the last completed state available.
- Each step stores ranks 0–15 even when the GUI displays fewer rows.
  `first.rank(0)` returns the strongest `(word, amplitude)` pair.
  `first.rank(15)` returns the sixteenth pair or `None` if that slot is empty.
  Use `read_top(first.register)` for the occupied slots or
  `read_slots(first.register).entries` for all 16 positions.
- `clock.vault()` calls `clock.step(None)` to seek the request endpoint before opening the
  circuit. The optional `on_address` callback receives that address immediately.
  With gates remaining, `progress` reports the final gate number once the
  operation count is known. The amplitudes are ready when `vault()` returns.
  The GUI reports the time to reach the endpoint and the total time to
  display results separately. For a fresh circuit in Python, use
  `Wid.vault(text).read()`. For a saved result, use `Wid.vault(raw).read()`.
- Vault rankings use magnitude, which gives the same ordering as probability.
  Check `read_run(end.register).requested` to distinguish fixed or selected
  positions (`True`) from a ranking (`False`). With `encode_run(text, bitstrings=...)`
  Vault saves every distinct requested word in order. A second `vault()`
  on that clock returns the same `VaultState`.
- `end.step` and `end.amplitude_coordinate` belong to the live result.
  Save those separately if an experiment needs them. The saved Vault
  integer contains only the result fields and their format information.

### Rank y with x = 1

For a width of $t$, the first $t$ bits encode

$$
y=\sum_{j=0}^{t-1}2^j w_j,\qquad
A_y=\langle w_0\ldots w_{t-1}\,1\,0^{n-t-1}|U_{\mathrm{circuit}}|0^n\rangle.
$$

Wid accepts a word if `q[t]` is one and every later wire is zero. The
generator's `e = 0` describes this work value. It takes no additional wire.
For example, `101100` has `y = 5` and matches the condition when `t = 3`.

**Auto** assumes the layout `y[2b], x[b], scratch[b+1], ancilla[1]`.
That gives 22 y bits on 46 wires and 32 y bits on 66 wires. Set **y bits**
explicitly for other layouts. The first wire is always the low bit of y.

```python
from Wid import rank_y
from Wid.quantum import WidOracle, encode_run, read_top

text = "qreg q[6]; x q[3]; h q[0]; x q[2];"
for y, amplitude in rank_y(text, y_bits=3).items():
    print(y, abs(amplitude), amplitude)

clock = WidOracle.submit(encode_run(text)).circuit_clock(y_bits=3)
first = clock.step()
print(rank_y(first))                 # y = 0
end = clock.vault()
print(rank_y(end.register))          # y = 4 and 5
print(read_top(end.register))        # full words 001100 and 101100
```

The coefficients are joint amplitudes on the original scale. The total
probability of the work condition is $\sum_y |A_y|^2$ over **all** matching
words. A truncated list gives only a lower bound on that probability. Equal
magnitudes are ordered by increasing y. An empty ranking means the
specified work and scratch values have no nonzero amplitude at that step.
The condition only affects readout, so later gates can move amplitude
back into these positions. Hover over y in the table to see the full word.
**Copy amplitudes** includes y, magnitude, complex amplitude and full word.

A full branching step can be ranked again with a different width. A Vault
record only has the saved rows. Use the source or a full step to change
the condition. A work value can have a different set of leaders from the
unrestricted circuit, so the work-specific ranking can take longer.

### Sampling and streaming

```python
from Wid.quantum import encode_run, iter_shots, read_position, read_run, run

text = "qreg q[2]; h q[0]; cx q[0],q[1];"
result = run(text, shots=8, seed=3)
assert sum(result.counts.values()) == 8
print(result.counts)

request = encode_run(text, shots=8, seed=3)
archive, decoded = read_position(request)
assert read_run(archive).shots == decoded.shots
assert tuple(word for word, amp in iter_shots(text, 8, 3)) == decoded.shots
```

`WidResult.amplitudes` maps words to coefficients. `shots` is an ordered
tuple and `counts` is its histogram. For $N$ independent draws, the
expected count of a word is $Np(w)$ and the standard deviation is
$\sqrt{Np(w)(1-p(w))}$. The observed count can vary across seeds even
when the coefficients stay the same.

| Field on `WidResult` | Interpretation |
| --- | --- |
| `top_only` | True when the result has no shots. Explicit selections also have this property. |
| `requested` | True for selected rows, including automatic fixed positions. Check this before treating a list as a ranking. |
| `projected` | Marks an estimated result. |
| `y_bits` | Width of a stored y ranking, or `None` for other results. |
| `overlap` | When present, the ket label and complex overlap. |

Use `run(text, top_only=True)` or `vault(text, rank_only=True)` to rank
the original QASM circuit in Python. With `oracle=fn`, the callback receives
the QASM text and supplies a mapping or stream of `(word, amplitude)`
pairs. Wid ranks only the supplied rows. A global ranking requires all
candidates or a verified set of leaders. The default
`allow_estimates=False` keeps estimated evaluation disabled. For a
reproducible run, save the source, chosen operator, seed, shot count,
output settings and package version alongside the archive.

`iter_shots(text, shots, seed)` yields `(word, amplitude)` pairs without
assembling an archive. `iter_amplitudes(text)` yields nonzero coefficients
in component order. Consuming that entire iterator can visit exponentially
many words. Vault keeps a compact record of the final outputs.

### Early reads and callbacks

A selected word can be resolved before the full forward state exists.
In this example the final controlled Hadamard leaves `00` and `01` alone.
Wid can resolve them before `10` even though `10` is first in the request.

```python
from Wid import jump
from Wid.quantum import read_slots

def observe(raw):
    slots = read_slots(raw)
    print("Slots", slots.entries, "Derived", sorted(slots.derived))

def preview(record, result):
    print("Resolved final amplitudes", result.amplitudes)

text = "qreg q[2]; h q[0]; h q[1]; ch q[0],q[1];"
answer = jump(text, bitstrings="10 00 11 01", on_update=observe, on_preview=preview)
assert list(answer) == ["10", "00", "11", "01"]
assert answer["11"] == 0j
```

| Callback on `jump` | Meaning |
| --- | --- |
| `on_address(address)` | The submitted request reached its reversible endpoint. |
| `on_position(raw)` | A state snapshot is available through `read_integer(raw)`. This requests a trace from the input through the final emitted operation. |
| `on_update(raw)` | A live result slot was written. Inspect it with `read_slots(raw)`. |
| `on_preview(record, result)` | A replayable group of final coefficients became available. A fast direct result may skip previews. |
| `progress(stage, current, limit, step, count)` | Stage-specific progress. The last arguments can carry a budget or coordinate. |

For fixed requests, `slots.entries` follows request order even when writes
arrive out of order. `slots.amplitudes` contains filled positions and
`slots.derived` identifies words inferred from other slots. A ranked stream
can replace a weaker candidate. For large traces, process each callback
and keep only the snapshots you need.

## Saving and reopening results

A Python integer can represent several different things in Wid. Choose
what to save according to the questions you will ask later.

| Saved value | How to read it | What survives |
| --- | --- | --- |
| `encode_run(text, ...)` | `WidOracle.submit(raw)` or `jump(raw)` | Circuit and request options. Evaluation is still needed. |
| `clock.step().register` or `job.positions()` | `read_integer(raw)`, `jump(raw, bitstrings=...)` | A circuit snapshot with state data, step and request. Other words can be queried. |
| `on_update` integer | `read_slots(raw)` | Written fields, request address and any stored rules for deriving other words. |
| `clock.vault().register` | `read_top(raw)`, `jump(raw)`, `read_run(raw)` | Up to 16 ranked or fixed rows, or the complete explicit selection. No circuit or step history. |
| `jump_record(request)` or a preview record | `read_run(raw)`, `read_top(raw)` | The stored ranking or selection. A preview may cover only part of a request. |
| Shot archive from `read_position` | `read_run(raw)` | Ordered shots, counts reconstructed from them, coefficients and recoverable request data. |
| Clock address | `advance(width, address, steps)` | A position on a particular clock. It carries no result table by itself. |

### Save a Vault integer as text

```python
from pathlib import Path
from Wid import jump
from Wid.quantum import WidOracle, encode_run, read_integer, read_top

text = "qreg q[2]; h q[0]; cx q[0],q[1];"
end = WidOracle.submit(encode_run(text)).circuit_clock().vault()
path = Path("bell.wid")
path.write_text(hex(end.register) + "\n", encoding="ascii")

saved = int(path.read_text(encoding="ascii"), 16)
assert read_top(saved) == end.read()
assert jump(saved, bitstrings="11") == {"11": end.read()["11"]}
assert read_integer(saved).step is None
print("Stored bytes", (saved.bit_length() + 7) // 8)
```

In the GUI, **Copy integer** and **Copy record** save the same result
after a new Vault run. Paste the hexadecimal text back into the editor
and use **Jump** or **Wid vault** to reopen it. **Copy amplitudes** gives
tab-separated values for use in another tool. **Copy address** copies
the displayed clock coordinate.

The saved Bell ranking above contains `00` and `11`. Asking that record
for `01` raises `ValueError` because the word is absent. To obtain the
zero explicitly, request it from the original circuit or a full snapshot.
`select_amplitudes(saved, ["11"])` returns a new integer containing just
the selected stored row.

For a selection longer than 16 words, `end.read()`, `jump(saved)` and
`read_top(saved, limit=None)` return every saved amplitude. The default
`read_top(saved)` reads the first 16 rows in stored order.

**Keep the original source and operator settings when you need more outputs.**
A compact ranked record does not store the identity of the oracle. Record
whether the clock option was enabled, along with any custom parameters.
Raw snapshots,
live integers and shot archives can contain the source or a reversible
representation of it. Treat them as copies of the input when sharing.
A completed record's checksum helps detect accidental corruption.

### Inspect a full state or reuse a matching archive

```python
from Wid.quantum import WidOracle, WidSnapshot, encode_run, read_integer, read_position

request = encode_run("qreg q[2]; h q[0]; cx q[0],q[1];", shots=32, seed=7)
job = WidOracle.submit(request)
state = read_integer(job.positions())
print(state.step, state.read(words=["00", "01", "11"]))

real, imag, denominator = state.coefficient("11")
print(complex(real / denominator, imag / denominator))

archive, result = read_position(request)
saved = WidSnapshot.capture(request, archive)
assert read_position(request, evaluate=False, saved=saved) == (archive, result)
```

`job.positions()` produces a raw integer without requesting any amplitude
readout. `coefficient(word)` is specific to the branching `IntegerState`. It returns
signed real and imaginary numerators with a common denominator. A
`NetworkState` uses wire fields and supports `read(words=...)`. A reopened
`VaultState` reads only the rows in its record. `WidSnapshot.capture`
associates a completed record with a request by its digest. For a fresh
request without a saved result, `read_position(request, evaluate=False)`
returns the endpoint address and `None`.

## OpenQASM support

Wid accepts OpenQASM 2 and a static subset of OpenQASM 3. Declare at least
one qubit. Use radians for angles. States and returned words cover **all
declared qubits**, including ancillas, in declaration order. With
`qreg a[2]; qreg b[1];`, the word `101` means `a[0]=1`, `a[1]=0`, `b[0]=1`.

Terminal measurements are optional. Wid reports the quantum wire order
even when the source maps qubits to different classical bits. Put all
measurements after the last gate. Mid-circuit measurement, reset and
measurement-dependent control flow are outside this simulator's static model.

### Gates

| Wires | Parameters | Built-in gates |
| --- | --- | --- |
| 1 | None | `id`, `h`, `x`, `y`, `z`, `s`, `sdg`, `t`, `tdg`, `sx`, `sxdg` |
| 1 | One angle | `rx`, `ry`, `rz`, `p` |
| 1 | Three angles | `u(theta, phi, lambda)` |
| 2 | None | `cx`, `cy`, `cz`, `ch`, `swap`, `iswap` |
| 2 | One angle | `cp`, `crx`, `cry`, `crz`, `rxx`, `ryy`, `rzz` |
| 3 | None | `ccx`, `cswap` |

The reader recognizes aliases including `cnot`, `toffoli`, `fredkin`,
`phase` and `cphase`. It also translates `u1`, `u2`, `u3` and `cu1`.
Operands of a single multi-qubit operation must refer to distinct wires.

OpenQASM 2 supports named registers, whole-register calls such as `h q;`,
barriers and user-defined gates. Put custom gate definitions in the source.
The OpenQASM 2 reader skips `include` statements and uses its built-in gate
catalogue.

### Static OpenQASM 3

Install the `qasm3` or `gui` extra. Supported features include numeric
constants, aliases, gate definitions, fixed `for` loops and selected
`ctrl`, `negctrl`, `inv` and integer `pow` modifiers on built-ins. The
reader accepts `stdgates.inc` and `qelib1.inc`. This three-wire ladder
prepares the two states `000` and `111` with equal probability.

```python
from Wid import jump

text = """
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
h q[0];
for int j in [0:1] {
    cx q[j], q[j+1];
}
"""
assert set(jump(text)) == {"000", "111"}
```

A **step** counts an operation emitted by the reader. Register calls and
custom gates can expand into several operations. Some repeated blocks can
be combined into a single operator. Source line numbers, loop counts and
the circuit clock can therefore differ.

## Programmable oracles

Three interfaces serve different purposes. Choose the one that matches
what you want to supply.

### Generate a phase-marking circuit

`phase_oracle` generates editable OpenQASM 2 for marked words and repeated
reflections. In the GUI, choose **Examples → Build phase oracle…** and
enter equal-width binary words.

```python
from Wid.quantum import phase_oracle, run

program = phase_oracle(2, ["10"], rounds=1)
result = run(program, shots=32, seed=42)
assert result.counts == {"100": 32}
```

The first `width` bits hold the data. One phase bit and
`max(0, width - 2)` work bits follow and finish at zero. Here `100` means
data `10` and phase bit `0`. You can supply a predicate such as
`lambda word: word == "10"`. It runs once for each of the `2**width` words
during generation. Pass a list of marked words when you already know them.

### Use the clock as U

The desktop clock option and `oracle=ClockUnitary()` in Python use
`U|x⟩ = |3x mod 2ⁿ⟩`. Wid reads the register width and the initial
single-qubit gates from the source. It keeps their complex phases and
stops at the first multi-qubit gate. The clock replaces that gate and
all subsequent operations. A circuit with only single-qubit gates gets
the clock permutation after those gates.

```python
from Wid.quantum import ClockUnitary, vault

text = "qreg q[64]; x q[0]; h q[2]; s q[2];"
rows = vault(text, rank_only=True, oracle=ClockUnitary()).read()
print({int(word[::-1], 2): amp for word, amp in rows.items()})
# Input labels 1 and 5 become 3 and 15. The latter retains its phase i.
```

Here `q[0]` is the low bit and appears on the left. The multiplier
`65535**side * 3**step` defaults to `side=0` and `step=1`. It is odd,
so it permutes the low bits of every width. Higher input bits cannot
change a completed output prefix. Wid keeps up to 16 strongest prefixes
with ties in displayed word order. Every independent continuation of a
discarded prefix is available to all the retained prefixes.

To test a specific column, pass `ClockUnitary(x=1)`. The optional
`h` argument prepares the lowest `h` wires with Hadamards. Supplying
either argument replaces the QASM preparation. For example,
`ClockUnitary(x=0, h=4)` gives 16 equally strong outputs, while
`ClockUnitary(x=0)` has just one occupied row at zero.

### Supply the circuit amplitudes yourself

`jump(text, oracle=...)` calls your function with the circuit text. It
accepts a mapping, an iterable of `(word, amplitude)` pairs, or a compatible
Wid state integer. Return a fresh iterable of unique words in `q[0]`-first
order on each call. Ranking skips zero amplitudes and requires at least
one nonzero row. An integer needs stored global ranks for automatic output.
Use explicit bitstrings for an unranked snapshot. This example encodes the known phase relation
for the first circuit and rejects other inputs.

```python
from Wid import jump
from Wid.quantum import FromSlot, read_slots

circuit = "qreg q[2]; h q[0]; cx q[0],q[1]; s q[1];"

def phased_pair(text):
    if text != circuit:
        raise ValueError("This oracle handles only the example circuit")
    yield "00", 2**-0.5
    yield "11", FromSlot(0, 1j)

updates = []
amps = jump(circuit, bitstrings=["00", "11"], oracle=phased_pair,
            on_update=updates.append)
assert amps["11"] == 1j * amps["00"]
assert read_slots(updates[-1]).derived == {"11"}
```

`FromSlot(i, factor)` multiplies a previously filled slot by a known
factor. With selected words, `i` is the zero-based request index. Write
the source slot first and supply every requested word, including known
zeros. Ranked streams can replace their weakest candidate. Use fixed
requests when a relation depends on a particular slot retaining its value.

### Wrap an ordinary Python function

For a non-circuit program, `Wid` uses the standard library. Give the
function a stable, versioned name. Inputs and outputs must round-trip as
JSON values with finite numbers, lists and string-keyed dictionaries.

```python
from Wid import Wid, read_record

total = Wid(oracle=sum, name="sum/v1")
request = total.submit([4, 7, 9])
assert request.jump() == request.at_tick(-1)

record = request.run()
assert record.result == 20
assert read_record(record.register).payload == [4, 7, 9]

series = Wid(
    name="triangular/v1",
    oracle=lambda n: sum(range(n + 1)),
    shortcut=lambda n: n * (n + 1) // 2 if n >= 0 else NotImplemented,
)
answer = series.run(1_000_000, jump_only=True)
assert answer.used_shortcut and answer.result == 500_000_500_000
```

`submit` freezes a copy of the input. `request.jump()` returns the address
without calling the function. `request.run()` evaluates it and returns a
`Record`. A shortcut may return `NotImplemented` to delegate an input to the
ordinary function. In this API, `jump_only=True` requires a shortcut and
raises `JumpUnavailable` (imported from `Wid`) if none applies. For quantum circuits,
`run(text, jump_only=True)` requests amplitudes without sampling.

## How Wid works

### Two clock coordinates

The base operation is `advance(width, position, steps)`. For a fixed
width of `w` bits, a signed step count `t` sends a position `p` to

```text
p(t) = p × 3^t mod 2^w
```

A negative step uses the modular inverse of three. Keep the width fixed
when reversing a move.

- The **request clock** spans the byte-aligned submitted integer.
  `job.at_tick(-1).address` and `wid_jump(request)` give the request's
  endpoint. `on_address` reports this coordinate.
- The **circuit clock** uses a 64-bit coordinate seeded from the odd part
  of the request. An emitted operation advances it by one negative tick.
  `clock.coordinate` is the current value. `clock.state.step` is the
  human-readable number of completed operations.

Two circuits can have the same clock coordinate or the same opening
state. Gate weights and incoming branch values determine the amplitudes.
The coordinate alone cannot recover them.

### Fixed positions and gate arithmetic

`Positions` provides an immutable view of fixed-width fields in a Python
integer. Slot `j` begins at bit `offset + j * stride`, counted from the
least significant end. `write` returns a new view. A ticked read acts on
the updated integer through the requested field, allowing lower fields
to affect higher fields.

```python
from Wid import Positions, advance

initial = Positions(3, stride=8, offset=4)
updated = initial.write(2, 255).write(0, 91)
assert initial.read(2) == 0 and updated.read(2) == 255
assert updated.read(3) == 0 and updated.read(3, tick=1) == 2

p = advance(64, 123, -1000)
assert advance(64, p, 1000) == 123
```

A published branching step stores the request in its low bits, followed
by 16 fixed-width rank slots and the 224-bit node table. Each occupied
rank slot carries a presence bit, the original basis label and two offsets
into the signed integer weight pool. `state.rank_positions` exposes the
rank fields. `state.node_positions` exposes the separate branch table,
where node zero references the root, clock and scale. Older snapshots
without rank slots remain readable.

After interference has combined contributions to the same word, a branch
multiplier `a + ib` scales each child's squared magnitude by the same
factor. For a child coefficient `x + iy` the ranking equation is

```text
weight = (a² + b²) × (x² + y²)
```

The common scale cancels when comparing weights. Step merges the two
ordered child lists as it writes each changed node, retaining at most
16 entries. Equal weights use ascending binary labels. Unchanged nodes
reuse their lists. The full branch table remains available for later gates
and explicit word queries. Rank positions are separate from the fixed
binary positions used by the wide network readout.

For a gate update, the oracle groups contributions with the same output
and child slot. It packs the gate coefficients `A` and incoming values
`V` in opposite orders. With a sufficiently large power-of-two radix `R`,
the arithmetic for each row is

```text
P      = A R² + V R³
F      = P × 3⁻¹ mod R⁶
digits = 1 + P + 3 P F mod R⁶
       = 1 + P + P² mod R⁶
```

The `R⁵` band contains the cross term `2 A V`. The oracle unpacks the
signed real and imaginary sums and carries the common scale separately.
`step_fields` advances the coordinate and active row fields together.
Two guard bits per field isolate their carries.

### How early outputs are resolved

The dependency reader works backward from a requested output toward a
saved state. A gate row with a single contributing input gives a new source
word and a multiplier. Multiple outputs that reach the same source at the
same step can share a read. Their multipliers determine their relative
amplitudes.

The reader prioritizes the shortest remaining prefix, then fewer inputs,
fewer changes and more shared uses. For a ranking preview it considers the
first `k` fixed labels and tries up to four of the least dependent ones.
The final ranking is computed separately. When a group is too large for
the dependency buffer, Wid can retry a single source and leave unresolved
positions for forward evaluation.

Live slot integers can also carry parity, phase, decision diagram or
independent-product relations. `read_slots(raw).select(words)` uses those
relations where possible. It raises an error when the stored information
cannot determine a requested word.

### How Vault chooses its outputs

Vault jumps to tick `-1` on the submitted integer first. It reads the operations
from that endpoint and uses their count to derive and verify the final gate
coordinate. OpenQASM 3 instructions are read in sequence without building a
syntax tree for the entire program. Expressions and blocks are decoded in
their declaration scope. Reading a saved result requires only its fields.

For circuits with fixed controls, Wid tracks each independent wire as a
bit or an equal-weight pair with a relative phase. A phase must round-trip
as an integer number of `2⁻⁴⁸` turns. A Hadamard turns an equal-weight
pair back into a bit when its phase is exactly zero or half a turn.
If every wire resolves this way, a single word and its global phase give
the complete nonzero output. This takes linear work in the gate count
and one value per active wire, in addition to the source and gate storage.

For example, use ordinary **Wid vault** or **Jump** on
`det_mult_n16.qasm`. Its 64 wires hold two fixed 16-bit inputs and a
32-bit result. The expected automatic readout contains one word. Read
each of the three fields with its lowest-index wire as its low bit.

For other unrestricted automatic output on 24 or more qubits, Vault passes the operation list
to Jump's `source_leaders` routine at the final clock coordinate. If that
routine returns a ranking, Vault saves the same ranked slots. Otherwise,
when the controlled-wire network fits, Vault contracts the same fixed
positions as Jump. This skips building the full operator and preserves the
selection flag in the saved integer.

For a full QASM ranking, the [radix readout](quantum/wid_radix.py) packs
the rows in [the example](example.py) into a shared inverse. For a small
circuit, it packs the local matrix entries directly. Matching internal
labels add to all ones in the low index bits. The higher bits identify
the output.

```text
P = A R² + V R³,  R = 2^band
Digits = (3(1 − P))⁻¹ S mod R⁶
```

Here `S` is the submitted request integer. The low bits of `Digits`
give the preceding request clock. Band five of `3 Digits mod R⁶` contains
`2SAV`. Vault removes the shared factor exactly, even for an even request.
It compares the signed coefficients by squared magnitude and writes the
winners into 16 fixed slots above the clock.

When internal labels make the packed integer too large, Vault can fuse
local operators in `complex128` and pack the final rows. It uses an
outward-rounded norm bound to discard groups that cannot reach the cutoff.
The final integer calculation preserves the precision of the fused inputs.
Operator fusion can change the last few bits of an amplitude.

Wide circuits can supply leaders through phase rules and independent
wire groups. In the Clifford frame Wid applies signed permutations
directly to the first column. For rank `r`, the column contains `2**r`
complex coefficients. The last interfering pairs share a packed inverse.
The column can still exceed memory for a deeply mixed circuit. Vault
also checks whether magnitude bounds can establish the global winners.
The 16-slot limit bounds the result size.

For other circuits, Vault can use the following methods.

1. **Independent wire groups** can rank local products separately. Keeping
   the strongest `k` prefixes is sufficient because every continuation of
   a discarded prefix also exists for the `k` retained alternatives.
2. **Shared dependencies** can merge when their remaining wire values agree.
   For a control prepared and read with Hadamards, each alternative contributes
   a factor of one half. With `m` such controls and `c` contributions to a
   remaining configuration, the triangle inequality gives an upper bound
   of `c / 2**m` on its output magnitude. Aligned phases attain that bound.
   Wid accepts this ranking only if enough outputs attain the global bound.
   This calculation uses phase angles that round-trip as integer multiples
   of a `2⁻⁴⁸` turn.
3. **Pauli coefficients** represent the remaining dependencies in a
   Clifford frame. A Walsh transform combines terms that contribute to
   the same output. Each resulting coefficient can describe several words
   of equal magnitude. Vault applies any fixed work bits before ranking
   these groups and expands only the labels needed for the result.
   For explicit words it solves the label equations directly.

For unrestricted rankings the frame applies each signed XOR permutation
to the active column at binary64 precision. The final readout compares
Gaussian integer scores before scaling the amplitudes.

For selected words, a partial Walsh sum uses the coset containing the
requested bin `b`. Its starting address is `b xor S_K(b)`, where
`S_K(b)` combines the full kernel vectors whose pivots are set in `b`.
Selected words and fixed work-register queries can use block arithmetic.

### Result layout and precision

For an unrestricted or selected Vault record with `n` qubits, `k` stored labels and `b` bytes
per complex coefficient, the size in bytes is

```text
24 + k × (ceil(n / 8) + b)
```

The first 24 bytes hold the four-byte type tag, CRC32 checksum, qubit
count and a count field that also identifies the coefficient format.
The labels follow in record order, then the coefficients in the same
order. Each label is packed most significant bit first with padding on
the right. `read_top(record, limit=4)` reads the first four stored rows.
For a selected record this preserves selection order.
The y-ranking record adds an eight-byte y width before the labels. It can
also represent an empty selection with zero stored rows.

| Record | Ordinary complex coefficients | Bytes |
| --- | --- | --- |
| Bell pair, 2 qubits | 2 | 58 |
| 46 qubits | 16 | 376 |
| 50 qubits | 16 | 392 |

To inspect the fields of a record made from a known request, use
`job.raw_fields(record)`. It returns the label bytes and coefficient bytes
as separate views. In an ordinary record, row `i` has its first label
byte at `i * ceil(n / 8)` in the label view and its real component at
`16 * i` in the coefficient view. The row index is its rank or selection
slot. The label bytes identify the corresponding basis state.

```python
from struct import unpack_from
from Wid.quantum import WidOracle, encode_run, read_top

text = "qreg q[2]; h q[0]; cx q[0],q[1]; s q[1];"
job = WidOracle.submit(encode_run(text, bitstrings=["11", "00"]))
raw = job.circuit_clock().vault().register
labels, coefficients = job.raw_fields(raw, slots=2)

assert len(coefficients) == 2 * 16  # This example uses ordinary precision.
i = 0
stride = (job.qubits + 7) // 8
packed = int.from_bytes(labels[i*stride:(i+1)*stride], "big")
word = format(packed >> (8*stride - job.qubits), f"0{job.qubits}b")
amp = complex(*unpack_from(">dd", coefficients, 16*i))
assert word == "11" and amp == read_top(raw)[word]
```

The usual format uses two binary64 components, or 16 bytes per coefficient.
For very small amplitudes Wid can use a private 256-bit mpmath context and
74-byte complex fields. Use `read_top` to handle both formats automatically.
The integer arithmetic preserves the coefficients
supplied to it, including any rounding already present in the gate matrices.
Compare numerical results with a tolerance. Casting an extended-range
amplitude to a Python `complex` can underflow.

## Large circuits and workspace

Qubit count alone is a poor predictor of cost. A 50-qubit GHZ circuit has
only two nonzero outputs. A circuit with many interacting, independently
varying wires can require exponentially more intermediate storage. Pending
dependencies, open wire connections and the requested ranking all matter.

### Two reproducible experiments

The first example asks for a global ranking. The two winning words differ
in every bit. This also checks that the all-ones word is found even though
its binary position is far beyond 15.

```python
from Wid.quantum import WidOracle, encode_run

gates = " ".join(f"cx q[{q}],q[{q+1}];" for q in range(49))
text = "qreg q[50]; h q[0]; " + gates
end = WidOracle.submit(encode_run(text)).circuit_clock().vault()
assert set(end.read()) == {"0" * 50, "1" * 50}
```

The second example runs the supplied [50-qubit grid](quantum_advantage_50q.qasm)
with automatic output. Both Jump and Vault return **fixed positions 0–15**
on this circuit. Each coefficient belongs to the named word. The 392-byte
integer preserves those 16 rows in order.

Run this example from the source directory containing `Wid/`. The timer
separates the first request, including input parsing and evaluation, from
repeated reads of the saved integer.

```python
from pathlib import Path
from time import perf_counter
from timeit import timeit
from Wid.quantum import WidOracle, encode_run, read_run, read_top

text = Path("Wid/quantum_advantage_50q.qasm").read_text(encoding="utf-8-sig")

start = perf_counter()
job = WidOracle.submit(encode_run(text, top=16))
end = job.circuit_clock(workspace_mib=512).vault()
elapsed = perf_counter() - start

raw = end.register
assert read_run(raw).requested
assert list(read_top(raw)) == [format(i, "050b") for i in range(16)]
print("Final gate", end.step)
print("Record bytes", (raw.bit_length() + 7) // 8)
print("First result in seconds", elapsed)
print("Mean replay in microseconds", timeit(lambda: read_top(raw), number=1000) * 1000)
```

If the parent project also contains `beil.qasm`, you can benchmark a
46-qubit ranking by replacing the file path with `"beil.qasm"` and checking
`len(read_top(raw)) == 16` and `not read_run(raw).requested` in place of
the grid assertions. Keep the same workspace and record the
machine, Python version and circuit revision when comparing timings.

### Memory settings

| Setting | Scope |
| --- | --- |
| `workspace_mib=512` | Per-call budget on `jump`, `jump_record`, `job.circuit_clock`, `job.positions` and the streaming iterators. |
| `SMQ_WID_MB` | Default workspace in MiB. Set it before launching the GUI or your script. |
| `SMQ_TENSOR_MB` | Fallback when `SMQ_WID_MB` is unset. The circuit engine otherwise defaults to 10,240 MiB. |
| `SMQ_WID_STREAM_MB` | Optional cap on a dependency buffer. The usual allowance is one eighth of the workspace. Zero leaves that allowance unchanged. |

Vault reserves space for the gate descriptions and makes the remaining
workspace available to each calculation. Asking for more ranked outputs
does not reduce that allowance. The budget guides storage estimates.
Python objects, parsing, numerical libraries and GUI processes can
consume additional memory.

For example, start the desktop app with a 1 GiB workspace from a POSIX shell.

```sh
SMQ_WID_MB=1024 python -m Wid
```

In PowerShell, set the environment variable before starting Python.

```powershell
$env:SMQ_WID_MB = "1024"
python -m Wid
```

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `No module named Wid` | Run from the directory containing `Wid/`, or install the package in the interpreter running the script. Check capitalization. |
| Missing Qt or OpenQASM 3 parser | Install `"./Wid[gui]"` for the desktop app or `"./Wid[qasm3]"` for Python only. |
| A result appears reversed | Read the string from `q[0]` on the left. Include all registers, work wires and leading zeros. |
| Two circuits show the same first step | Compare their opening gates. Use Vault or Jump to compare their final outputs. |
| The clock reached the final gate but no result is visible | The endpoint callback precedes output resolution. The first request may still be combining dependencies. |
| The GUI shows **Forward calculation** | Some early outputs remain unresolved. Wid is advancing the forward state to supply them. |
| A saved integer says a word is absent | Reopen the source or a full snapshot and request the word. A stored ranking cannot determine an omitted coefficient. |
| Vault reports a workspace estimate above the current budget | If memory permits, raise `SMQ_WID_MB` before launching the GUI or set `workspace_mib` when opening the circuit clock. |
| A selected query exceeds workspace | Try fewer words in one request. Even a single amplitude can have many dependencies. |
| A circuit reports a terminal measurement error | Move measurements to the end. Remove reset or feedback operations that require a dynamic simulator. |


"""Keep one circuit engine warm between GUI actions. Stop terminates the worker."""

from time import monotonic

from .quantum import (NetworkState, WidOracle, encode_run, jump_record, read_integer, read_position,
                      read_run, read_slots, read_vault, select_amplitudes)
from .quantum.wid_register import _SELECTED, _VAULT_RECORDS, _ranked_fields, _tag, _word_record
from .quantum.wid_integer import INTEGER, vault_fields
from .quantum.wid_network import fixed_words
from .quantum.wid_step import Endpoint, y_width


def _clock_readout(state, options):
    if options["bitstrings"]:
        return select_amplitudes(state.register, options["bitstrings"])
    if options.get("rank_only"):
        return read_vault(state.register, limit=options["top"], rank_only=True).register
    width = options.get("y_bits", state.y_bits)
    if width == "auto" and state.y_bits is not None:
        width = state.y_bits
    width = y_width(state.qubits, width)
    if state.vault_record is not None and width == state.y_bits:
        return state.vault_record
    rows = list(state.iter_amplitudes(limit=options["top"], y_bits=width))
    return _word_record(state.qubits, rows, requested=False, y_bits=width)


def vault_readout(register, limit, *, automatic=False, y_bits=None):
    """Result records contain just the rows. Legacy integers also saved the clock."""
    tag = _tag(register)
    if tag in _VAULT_RECORDS:
        record, coordinate, step = register, None, None
    elif y_bits is not None:
        if tag == INTEGER:
            return None  # The worker can rank the full branch table.
        raise ValueError("Use the original circuit, a full step or a saved y ranking.")
    else:
        fields = vault_fields(register)
        if fields is None:
            return None
        record, coordinate, step = fields
    n, count, _, _, width = _ranked_fields(record, with_y=True)
    if y_bits is not None and (width is None or (y_bits != "auto" and width != y_width(n, y_bits))):
        raise ValueError("This record lacks the requested y ranking. Use the circuit or a full step.")
    if count > limit and (automatic or _tag(record) != _SELECTED):
        from .quantum import read_top
        rows = read_top(record, limit=limit)
        record = _word_record(n, list(rows.items()), requested=_tag(record) == _SELECTED, y_bits=width)
    return record, coordinate, step


def evaluate(pipe, source, options, jump_only, trace=False):
    def address(value):
        pipe.send(("address", value))

    def evaluate_jump(request):
        # A gate trace can run beyond the first full-circuit output. Keep
        # the trace separate so Copy integer always gets the final position.
        latest_position = last_slots = sent_slots = None
        preview_size = updated = 0
        next_step = monotonic() + .12
        next_read = 0
        next_slots = 0
        total = 0

        def progress(stage, current, limit, step, count):
            nonlocal next_step, next_read, total
            if stage == "dependencies":
                pipe.send(("planning", (step, count)))
            elif stage in ("predecessors", "dependency_step"):
                now = monotonic()
                if not current or now >= next_read or (current == limit and limit > 1):
                    pipe.send((stage, (current, limit, step, count)))
                    next_read = now + .25
            elif stage == "narrow":
                pipe.send(("narrow", (current, limit)))
            elif stage == "inverse":
                now = monotonic()
                if not current or now >= next_read:
                    pipe.send(("inverse", (current+1, limit, step, count)))
                    next_read = now + .25
            elif stage == "workspace":
                pipe.send(("workspace", step))
            elif stage == "unresolved":
                total = count
                pipe.send(("pending", (current, limit, count)))
            elif stage == "gates" or (stage == "positions" and not trace):
                now = monotonic()
                if now >= next_step:
                    if stage == "gates":
                        pipe.send(("gates", current))
                    else:
                        pipe.send(("step", (current, None, total)))
                    next_step = now + .25

        def position(value):
            nonlocal latest_position, next_step
            latest_position = value
            now = monotonic()
            if now >= next_step:
                step = read_integer(value).step
                pipe.send(("step", (step, value if trace else None, total)))
                next_step = now + .25

        def preview(value, result):
            nonlocal preview_size
            preview_size = len(result.amplitudes)
            pipe.send(("preview", value))

        def update(value):
            nonlocal last_slots, sent_slots, next_slots, updated
            last_slots = value
            updated += 1
            now = monotonic()
            if updated <= preview_size:
                return
            if sent_slots is None or now >= next_slots:
                pipe.send(("slots", value))
                sent_slots = value
                next_slots = now + .12

        # Selected outputs can finish at the cut if a trace was not requested.
        keep_integer = trace or not options["bitstrings"]
        result = jump_record(request, on_address=address, on_update=update, on_preview=preview,
                             progress=progress, on_position=position if keep_integer else None, trace=trace)
        if latest_position is not None:
            pipe.send(("position", latest_position))
        if last_slots is not sent_slots:
            pipe.send(("slots", last_slots))
        return result

    if source.lstrip().lower().startswith("0x"):
        value = int(source, 16)
        if jump_only and not options["bitstrings"]:
            stored = vault_readout(value, options["top"], y_bits=options.get("y_bits"))
            if stored is not None:
                record, coordinate, _ = stored
                if coordinate is not None:
                    address(coordinate)
                    pipe.send(("position", value))
                return record
        try:
            result = read_run(value)
        except ValueError:
            if not jump_only:
                raise
            if _tag(value) == INTEGER:
                state = read_integer(value)
                address(state.address)
                pipe.send(("position", value))
                return _clock_readout(state, options)
            try:
                live = read_slots(value)
            except ValueError:
                try:
                    state = read_integer(value)
                except ValueError:
                    return evaluate_jump(value)
                address(state.address)
                pipe.send(("position", value))
                words = options["bitstrings"]
                if not words:
                    if isinstance(state, NetworkState):
                        words = fixed_words(state.qubits, options["top"])
                    else:
                        words = [word for word, _ in state.leaders(options["top"])]
                return select_amplitudes(value, words)
            result = select_amplitudes(value, options["bitstrings"] or list(live.amplitudes))
            address(live.address)
            # The source snapshot can contain different words from this query.
            pipe.send(("slot_source", value))
            return result
        if jump_only:
            return select_amplitudes(value, options["bitstrings"] or list(result.amplitudes))
        return value
    request = encode_run(source, **options)
    if jump_only:
        return evaluate_jump(request)
    value, _ = read_position(request, on_address=address)
    return value


def serve(pipe):
    live = None
    live_key = None

    try:
        while True:
            request = pipe.recv()
            try:
                if len(request) == 6:
                    source, options, _, _, action, previous = request
                    settings = options.copy()
                    width = settings.pop("y_bits", None)
                    rank_only = settings.pop("rank_only", False)
                    oracle = settings.pop("oracle", None)
                    endpoint = source if isinstance(source, Endpoint) else None
                    raw = endpoint.source if endpoint is not None else encode_run(source, **settings)
                    if oracle is not None:
                        live = live_key = None
                        if endpoint is None:
                            endpoint = Endpoint.seek(raw)
                        record = WidOracle.submit(raw).amplitude_record(
                            oracle=oracle, rank_only=rank_only, address=endpoint.register)
                        pipe.send(("vault_result", (record, endpoint.register, None)))
                        continue
                    if not previous or live_key != (raw, width):
                        live = WidOracle.submit(raw).circuit_clock(y_bits=width)
                        live_key = raw, width
                        previous = 0
                    if live is None or (previous and live.state.step != previous):
                        raise ValueError("The circuit clock was reset. Start from the input again.")
                    if action == "vault":
                        next_report = 0

                        def stream(storage, rank, stage, done, total, work):
                            nonlocal next_report
                            now = monotonic()
                            if now >= next_report:
                                pipe.send(("vault_stream", (storage, rank, stage, done, total, work)))
                                next_report = now + .25

                        state = live.vault(endpoint=endpoint, rank_only=rank_only, on_stream=stream,
                                           progress=lambda tick: pipe.send(("vault_tick", tick)))
                        pipe.send(("vault_result", (state.register, state.amplitude_coordinate, state.step)))
                        live = live_key = None
                        continue
                    if action != "step":
                        raise ValueError("Unknown circuit clock action")
                    try:
                        state = live.step()
                    except StopIteration:
                        state = live.state
                    record = _clock_readout(state, options)
                    pipe.send(("manual", (state.register, record, live.finished,
                                          state.amplitude_coordinate, state.step)))
                    if live.finished:
                        live = live_key = None
                    continue
                live = live_key = None
                value = evaluate(pipe, *request)
            except Exception as exc:
                live = live_key = None
                pipe.send(("error", str(exc) or type(exc).__name__))
            else:
                pipe.send(("done", value))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    finally:
        pipe.close()

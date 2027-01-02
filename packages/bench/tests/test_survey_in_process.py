"""One worker reads the row groups in this process: no pool, no spawn, the pool's bytes, and the process left as found.

The six outputs under tests/data/survey were written under the pool; a read of the same hand-written
source in this process writes the same bytes, settings.workers apart, with no worker pool made. The
in-process executor keeps the standard executors' contract: a call's failure rides its future and a
submit after shutdown is refused. A survey in this process puts every registered hold back as it
found it, the companion listings and tables, the hub's trees, folder listings, clients,
configuration and cost counters, so two surveys in one process read nothing of each other's and a caller's hub
configuration survives the call, a stop while the holds start still puts them back, and one
hold's failing restore stops no other's; and a stop signal is no exception a reader's broad catch
can swallow.
"""

import shutil
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from helpers.survey import DATA, PINNED

from thirdviewbench.contracts.survey.companion import OpenerFromRepository
from thirdviewbench.data.audit.call.retry import Retry
from thirdviewbench.data.survey import run
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources import holds
from thirdviewbench.data.survey.sources.companion import LISTINGS
from thirdviewbench.data.survey.sources.formats.hub import (
    HUB,
    TREES,
    client_with,
    configure_hub,
    hub_cost,
)
from thirdviewbench.data.survey.worker.pool import InProcess
from thirdviewbench.stopping import StoppedError
from thirdviewbench.testing import OUTPUTS, options_of, pinnable, written

# A source declaring a companion on disk, whose read fills the per-process listings, and one declaring none.
WITH_COMPANION = "posttrainbench"
WITHOUT_COMPANION = "example-issues"


class Planted:
    """A value planted in a hold's mapping by the census: it answers close(), since a hold of clients closes what it drops."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.closed = False

    def close(self) -> None:
        """What a hold of clients does to a value it drops."""

        self.closed = True


def mapping_of(held: holds.Hold) -> dict[object, object]:
    """The hold's state as the mapping it is, for the holds whose state is one."""

    state = held.read()
    assert isinstance(state, dict)

    return state


def mapping_holds() -> dict[str, holds.Hold]:
    """Every registered hold whose state is a mapping, the ones the census plants a key in through the hold's own read and write."""

    return {
        name: held
        for name, held in holds.HOLDS.items()
        if isinstance(held.read(), dict)
    }


def divide(numerator: int, denominator: int) -> float:
    """A call that fails on a zero denominator."""

    return numerator / denominator


def no_pool(*args: object, **kwargs: object) -> None:
    """Stands in for worker_pool under one worker: a call is the failure."""

    del args, kwargs
    raise AssertionError("a worker pool was made for one worker")


def hub_configuration() -> tuple[object, ...]:
    """The hub's four configured values as one tuple."""

    return (HUB.retry, HUB.cache, HUB.token, HUB.user_agent)


def test_one_worker_reads_in_process_to_the_pools_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same hand-written source under two workers and under one: every output byte-identical but for the workers setting, which says 2 and 1, and no pool made for the one; the two surveys' hub configuration goes at the test's end."""

    with holds.kept():
        pooled = options_of(PINNED, WITHOUT_COMPANION, tmp_path / "pool", workers=2)
        survey(pooled)

        monkeypatch.setattr(run, "worker_pool", no_pool)
        alone = options_of(PINNED, WITHOUT_COMPANION, tmp_path / "alone", workers=1)
        funnel = survey(alone)

        assert funnel.settings.workers == 1
        assert '"workers": 2' in (pooled.out / "funnel.json").read_text(
            encoding="utf-8"
        )
        assert '"workers": 1' in (alone.out / "funnel.json").read_text(encoding="utf-8")
        for name in OUTPUTS:
            assert written(alone.out, name) == written(pooled.out, name), name


def test_a_survey_in_this_process_leaves_the_holds_and_the_callers_hub_as_found(
    tmp_path: Path,
) -> None:
    """A caller's hub configuration, then three one-worker surveys over two declarations in one process: after each the holds and the hub's four values are the caller's and the outputs match their pins; the test's configuration goes at its end."""

    with holds.kept():
        configure_hub(
            Retry(),
            cache=tmp_path / "callers-cache",
            token=None,
            user_agent="example-caller",
        )
        before = holds.state()
        callers = hub_configuration()
        callers_cost = hub_cost()

        for source in (WITH_COMPANION, WITHOUT_COMPANION, WITH_COMPANION):
            options = options_of(
                PINNED, source, tmp_path / f"{source}-{len(list(tmp_path.iterdir()))}"
            )

            survey(options)

            assert holds.state() == before, source
            assert hub_configuration() == callers, source
            assert hub_cost() == callers_cost, source
            for name in OUTPUTS:
                assert written(options.out, name) == written(DATA / source, name), (
                    source,
                    name,
                )


def test_a_callers_populated_state_never_reaches_a_survey_in_this_process(
    tmp_path: Path,
) -> None:
    """A caller whose listings hold the companion refused while its folder was missing: a one-worker survey of the same source and path with the folder back matches its pins, and the caller's entries are still there after."""

    with holds.kept():
        poisoned = options_of(PINNED, WITH_COMPANION, tmp_path / "poisoned")
        assert poisoned.source.companion is not None
        opener = poisoned.source.companion.opener
        assert isinstance(opener, OpenerFromRepository)
        repository = Path(opener.repository)
        shutil.rmtree(repository)
        run.surveyed(poisoned)
        held = dict(LISTINGS.by_key)
        assert held
        assert all(isinstance(entry, Exception) for entry in held.values())

        shutil.copytree(DATA / WITH_COMPANION / "companion", repository)
        whole = replace(poisoned, out=tmp_path / "whole")
        survey(whole)

        assert LISTINGS.by_key == held
        for name in OUTPUTS:
            assert written(whole.out, name) == written(DATA / WITH_COMPANION, name), (
                name
            )


def test_every_registered_hold_goes_back_as_found_when_the_block_ends() -> None:
    """The census over every registered hold, by a return and by an exception leaving the block.

    A key planted outside in each mapping hold is unseen inside kept() and back after, one planted
    inside is gone after, and a configuration set inside is the caller's again.
    """

    planted = mapping_holds()
    assert planted
    callers = hub_configuration()
    unplanted = {name: mapping_of(held) for name, held in planted.items()}
    try:
        for name, held in planted.items():
            held.write({**unplanted[name], ("planted", "outside"): Planted(name)})
        before = holds.state()

        with holds.kept():
            for name, held in planted.items():
                assert ("planted", "outside") not in mapping_of(held), name
                held.write({**mapping_of(held), ("planted", "inside"): Planted(name)})
            configure_hub(
                Retry(), cache=None, token="example-token", user_agent="inside"
            )
            assert all(
                ("planted", "inside") in mapping_of(held) for held in planted.values()
            )
            assert HUB.user_agent == "inside"

        assert holds.state() == before
        assert hub_configuration() == callers
        for name, held in planted.items():
            state = mapping_of(held)
            assert ("planted", "outside") in state, name
            assert ("planted", "inside") not in state, name
    finally:
        for name, held in planted.items():
            held.write(unplanted[name])

    with pytest.raises(RuntimeError, match="inside"), holds.kept():
        TREES[("planted", "raising")] = None
        raise RuntimeError("inside")
    assert ("planted", "raising") not in TREES


def test_a_failure_while_the_holds_start_fresh_still_puts_them_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hold whose fresh fails after the earlier holds were cleared, as a stop signal during the start would: kept() raises it and every hold is back as found."""

    def failing() -> None:
        raise RuntimeError("fresh failed")

    monkeypatch.setitem(TREES, ("planted", "outside"), None)
    monkeypatch.setitem(
        holds.HOLDS,
        "planted failing",
        holds.Hold("planted failing", lambda: None, lambda _state: None, failing),
    )
    before = holds.state()

    with pytest.raises(RuntimeError, match="fresh failed"), holds.kept():
        pytest.fail("the block ran")

    assert ("planted", "outside") in TREES
    assert holds.state() == before


def test_a_failing_restore_still_puts_the_other_holds_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hold whose write fails, registered first so every other hold comes after it: leaving kept() raises the failure as a group once the others are back as found."""

    def failing(_state: object) -> None:
        raise RuntimeError("write failed")

    monkeypatch.setitem(TREES, ("planted", "outside"), None)
    monkeypatch.setattr(
        holds,
        "HOLDS",
        {
            "planted failing": holds.Hold(
                "planted failing", lambda: None, failing, lambda: None
            ),
            **holds.HOLDS,
        },
    )
    before = holds.state()

    with pytest.raises(ExceptionGroup) as raised, holds.kept():
        assert ("planted", "outside") not in TREES

    assert [str(failure) for failure in raised.value.exceptions] == ["write failed"]
    assert ("planted", "outside") in TREES
    assert holds.state() == before


def test_a_stop_during_restore_still_puts_the_other_holds_back_and_is_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hold whose write raises the stop signal's own exception, registered first: every other hold goes back, and kept() raises the stop itself, never wrapped, so a command's stop arm still catches it."""

    def stopping(_state: object) -> None:
        raise StoppedError(15)

    monkeypatch.setitem(TREES, ("planted", "outside"), None)
    monkeypatch.setattr(
        holds,
        "HOLDS",
        {
            "planted stopping": holds.Hold(
                "planted stopping", lambda: None, stopping, lambda: None
            ),
            **holds.HOLDS,
        },
    )
    before = holds.state()

    with pytest.raises(StoppedError), holds.kept():
        assert ("planted", "outside") not in TREES

    assert ("planted", "outside") in TREES
    assert holds.state() == before


def test_the_pin_blanking_takes_the_settings_workers_alone() -> None:
    """A funnel text with a workers count under settings and under three other objects at the same indent: pinnable() blanks the settings' one and leaves the others, so a drift in any other count still fails a pin."""

    text = (
        "{\n"
        '  "settings": {\n'
        '    "limit": 0,\n'
        '    "workers": 2,\n'
        '    "seed": 0\n'
        "  },\n"
        '  "facts": {\n'
        '    "workers": 7\n'
        "  },\n"
        '  "problems": {\n'
        '    "workers": 8\n'
        "  },\n"
        '  "excluded": {\n'
        '    "workers": 9\n'
        "  }\n"
        "}\n"
    )

    blanked = pinnable(text)

    assert '"workers": null' in blanked
    assert blanked.count('"workers"') == 4
    assert all(f'"workers": {count}' in blanked for count in (7, 8, 9))
    assert '"workers": 2' not in blanked


def test_shutdown_with_wait_returns_once_a_task_on_another_thread_ends() -> None:
    """A call running on another thread when shutdown(wait=True) is called: shutdown returns only after that call ends, as the standard executors' does, and a submit after it is refused."""

    executor = InProcess()
    started = threading.Event()
    release = threading.Event()

    def slow() -> int:
        started.set()
        release.wait(timeout=10)

        return 1

    runner = threading.Thread(target=executor.submit, args=(slow,))
    stopper = threading.Thread(target=executor.shutdown)
    runner.start()
    assert started.wait(timeout=10)
    stopper.start()
    stopper.join(timeout=0.5)

    assert stopper.is_alive()
    release.set()
    stopper.join(timeout=10)
    runner.join(timeout=10)
    assert not stopper.is_alive()
    with pytest.raises(RuntimeError, match="after shutdown"):
        executor.submit(slow)


def test_a_surveys_own_hub_clients_are_closed_and_the_callers_kept() -> None:
    """A client the caller made before the block is the same open client after it; one made inside is closed when the block ends."""

    with holds.kept():
        callers = client_with(None, "example-caller")
        with holds.kept():
            inside = client_with(None, "example-inside")
            assert inside is not callers
            assert client_with(None, "example-caller") is not callers

        assert inside.is_closed
        assert not callers.is_closed
        assert client_with(None, "example-caller") is callers
    assert callers.is_closed


def test_the_in_process_executor_keeps_the_executors_contract() -> None:
    """A call's failure rides its future and map yields the results before it; a stop raised in a call reaches the caller from the future; a submit after shutdown is refused in the standard executors' words."""

    executor = InProcess()
    assert isinstance(executor.submit(divide, 1, 0).exception(), ZeroDivisionError)
    results = executor.map(divide, [4, 2, 1], [2, 1, 0])
    assert [next(results), next(results)] == [2, 2]
    with pytest.raises(ZeroDivisionError):
        next(results)
    stopped = executor.submit(raise_stopped)
    with pytest.raises(StoppedError):
        stopped.result()
    executor.shutdown()
    with pytest.raises(RuntimeError, match="after shutdown"):
        executor.submit(divide, 1, 1)


def raise_stopped() -> None:
    """What the signal handler does mid-read: the stop raised in the main thread."""

    raise StoppedError(15)


def test_a_stop_is_no_exception_a_readers_broad_catch_can_swallow() -> None:
    """StoppedError stands under KeyboardInterrupt, outside Exception, so a reader's `except Exception` around a read in this process lets it through; the in-process executor hands it over from the future, as a worker's would."""

    assert issubclass(StoppedError, BaseException)
    assert not issubclass(StoppedError, Exception)
    with pytest.raises(StoppedError):
        try:
            raise_stopped()
        except Exception:  # noqa: BLE001
            pytest.fail("a broad catch swallowed the stop")

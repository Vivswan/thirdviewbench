"""The scrub over one run's text: the class and shape tables, the seeded identities, the Windows and POSIX home rules, the credential pass, the property matrix and the keys."""

import json
import re
import unicodedata
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
from helpers.cells import checked_cells
from helpers.survey import DATA, PINNED

from thirdviewbench.contracts.refusal import RefusalError
from thirdviewbench.contracts.survey.declared import FileEntry
from thirdviewbench.contracts.survey.run import ToolCall
from thirdviewbench.contracts.survey.summary import RunSummary
from thirdviewbench.data.survey.run import survey
from thirdviewbench.data.survey.sources.records import rendered_call
from thirdviewbench.data.survey.worker.scrub import (
    ACCOUNT_ENDERS,
    OWN_LOGINS,
    PRIVATE_HOSTNAME,
    PRIVATE_SUFFIX_HOST,
    ROLES,
    SENTENCE_PUNCTUATION,
    ZONE_ALTERNATION,
    ZONES,
    Identities,
    Ledger,
    read_replacements,
    scrubbed,
    scrubbed_call,
    seed_of,
)
from thirdviewbench.testing import (
    SCAFFOLD,
    options_of,
    rows_file,
    rows_of,
    summaries_in,
)


@pytest.mark.parametrize(
    ("text", "scrubbed_text", "counts"),
    [
        (
            "mail person7@example.com or dev@example.org or ops@mail.invalid",
            "mail person7@example.com or dev@example.org or ops@mail.invalid",
            (0, 0, 0, 0, 0),
        ),
        (
            "git@orchard.test:org/repo.git and noreply@example.net",
            "git@orchard.test:org/repo.git and noreply@example.net",
            (0, 0, 0, 0, 0),
        ),
        (
            "send it to pat@orchard.test, then pat@orchard.test again, then kim@orchard.test",
            (
                "send it to rbarrera49@kelpcombe.internal, then rbarrera49@kelpcombe.internal again, then "
                "tkey97@kelpcombe.internal"
            ),
            (3, 0, 0, 0, 0),
        ),
        (
            "import pytest\\n@pytest.fixture\\ndef f(): pass",
            "import pytest\\n@pytest.fixture\\ndef f(): pass",
            (0, 0, 0, 0, 0),
        ),
        (
            "line one\\npat@orchard.test wrote\\tkim@orchard.test",
            "line one\\rbarrera49@kelpcombe.internal wrote\\tkey97@kelpcombe.internal",
            (2, 0, 0, 0, 0),
        ),
        (
            "/home/runner/work and /Users/pat/code and C:\\Users\\Pat\\x and C:\\\\Users\\\\Pat\\\\y",
            (
                "/home/runner/work and /Users/rbarrera49/code and C:\\Users\\rbarrera49\\x and "
                "C:\\\\Users\\\\rbarrera49\\\\y"
            ),
            (0, 3, 0, 0, 0),
        ),
        (
            (
                "bind 0.0.0.0 then 127.0.0.1, 10.1.2.3, 172.20.0.1, 192.168.1.1, 169.254.169.254, "
                "203.0.113.9, 198.18.0.1, 100.64.0.1, 240.0.0.1"
            ),
            (
                "bind 0.0.0.0 then 127.0.0.1, 10.1.2.3, 172.20.0.1, 192.168.1.1, 169.254.169.254, "
                "203.0.113.9, 198.18.0.1, 100.64.0.1, 240.0.0.1"
            ),
            (0, 0, 0, 0, 0),
        ),
        (
            "peer 233.252.0.1 and version 1.2.3.4.5 and 233.252.0.2 and 233.252.0.1",
            "peer 10.215.20.67 and version 1.2.3.4.5 and 10.207.155.248 and 10.215.20.67",
            (0, 0, 3, 0, 0),
        ),
        (
            "C:\\Users\\Demo Account\\repo and C:\\\\Users\\\\Demo Account\\\\repo",
            "C:\\Users\\rbarrera49\\repo and C:\\\\Users\\\\rbarrera49\\\\repo",
            (0, 2, 0, 0, 0),
        ),
        (
            "C:\\users\\Demo Account\\repo and C:/Users/Demo Account/repo and D:/users/pat/x",
            "C:\\users\\rbarrera49\\repo and C:/Users/rbarrera49/repo and D:/users/tkey97/x",
            (0, 3, 0, 0, 0),
        ),
        (
            "C:\\USERS\\Demo Account\\repo and C:/USERS/pat/x",
            "C:\\USERS\\rbarrera49\\repo and C:/USERS/tkey97/x",
            (0, 2, 0, 0, 0),
        ),
        (
            "cd \"C:\\Users\\Demo Account\" and 'C:\\Users\\Demo Account'",
            "cd \"C:\\Users\\rbarrera49\" and 'C:\\Users\\rbarrera49'",
            (0, 2, 0, 0, 0),
        ),
        (
            "https://example.com?email=demo@orchard.test and https://example.com/#demo@orchard.test",
            (
                "https://example.com?email=rbarrera49@kelpcombe.internal and "
                "https://example.com/#rbarrera49@kelpcombe.internal"
            ),
            (2, 0, 0, 0, 0),
        ),
        (
            (
                "Use C:\\Users\\Demo Account. Reply in JSON only. Open C:\\Users\\Pat and "
                "C:\\Users\\Pat/project/file.py too"
            ),
            (
                "Use C:\\Users\\rbarrera49. Reply in JSON only. Open C:\\Users\\tkey97 and "
                "C:\\Users\\tkey97/project/file.py too"
            ),
            (0, 3, 0, 0, 0),
        ),
        (
            "open C:\\Users\\user and then fix the bug",
            "open C:\\Users\\user and then fix the bug",
            (0, 0, 0, 0, 0),
        ),
        (
            "ping 233.252.0.1. Then line\\n233.252.0.2\\nnas.local and\\nnas.local.",
            (
                "ping 10.215.20.67. Then line\\n10.207.155.248\\backup-01.kelpcombe.internal "
                "and\\backup-01.kelpcombe.internal."
            ),
            (0, 0, 2, 2, 0),
        ),
        (
            (
                "ssh pat@123node and postgres://alice:pw@localhost:5432/app ssh://alice:pw@buildbox/repo "
                "redis://:example-value@127.0.0.1:6379/0"
            ),
            (
                "ssh lwright53@node-01.kelpcombe.internal and postgres://rbarrera49@localhost:5432/app "
                "ssh://rbarrera49@buildbox/repo redis://tkey97@127.0.0.1:6379/0"
            ),
            (0, 0, 0, 0, 1),
        ),
        (
            "octets 300.1.1.1 are no address",
            "octets 300.1.1.1 are no address",
            (0, 0, 0, 0, 0),
        ),
        (
            "ssh nas.local and http://build-7.corp/x but settings.local.py stays",
            (
                "ssh node-01.kelpcombe.internal and http://dev-box-01.kelpcombe.internal/x but "
                "settings.local.py stays"
            ),
            (0, 0, 0, 2, 0),
        ),
        (
            (
                "scp it to pat@buildbox:/tmp and git@gitbox:repo, then ssh pat@buildbox. Or _pat@box, "
                "2026-pat@box"
            ),
            (
                "scp it to rbarrera49@node-01.kelpcombe.internal:/tmp and git@gitbox:repo, then ssh "
                "rbarrera49@node-01.kelpcombe.internal. Or tkey97@dev-box-01.kelpcombe.internal, "
                "2026-pat@box"
            ),
            (0, 0, 0, 0, 3),
        ),
    ],
)
def test_the_scrub_replaces_each_class_and_counts_what_it_cannot_place(
    text: str, scrubbed_text: str, counts: tuple[int, int, int, int, int]
) -> None:
    """Each class must go to its placeholder by first appearance, a prompt or login target replaced as a login at a host of the run's, and nothing left as a leftover, a sentence's final period kept.

    The two rows spelled as pasted JSON show the stated limit: a backslash is a boundary and the
    escape's letter goes with the account or the host it leads, while an address after one is still
    found. A doubled backslash reads as a Windows home, and a placeholder domain, a generic account,
    a digit-led account, an address the internet does not route and a file extension stay as they are. The counts are addresses, home folders, addresses by
    number, host names and targets, the last once the leftovers, which are none now.
    """

    ledger = Ledger()

    result = scrubbed(text, ledger, (), ())

    assert result == scrubbed_text
    assert (
        ledger.email_count,
        ledger.home_path_count,
        ledger.host_count,
        ledger.hostname_count,
        ledger.target_count,
    ) == counts
    assert ledger.leftovers == 0


@pytest.mark.parametrize(
    ("text", "scrubbed_text", "counts"),
    [
        (
            (
                "1root@c3f1-0042:/app# ls\nOKroot@c3f1-0042:/app# "
                "pwd\n0.5root@c3f1-0042:/app#\noutputroot@c3f1-0042:/app# and root@c3f1-0042:/app#"
            ),
            (
                "1root@c3f1-0042:/app# ls\nrbarrera49@node-01.kelpcombe.internal:/app# "
                "pwd\n0.5root@c3f1-0042:/app#\ntkey97@node-01.kelpcombe.internal:/app# and "
                "root@c3f1-0042:/app#"
            ),
            (0, 0, 2),
        ),
        (
            "pat@buildbox:~/work$ make\n[kim@db01 ~]$ ls\npat@buildbox ~ $ echo\npat@buildbox:/srv/app",
            (
                "rbarrera49@node-01.kelpcombe.internal:~/work$ make\n[tkey97@dev-box-01.kelpcombe.internal "
                "~]$ ls\nrbarrera49@node-01.kelpcombe.internal ~ $ "
                "echo\nrbarrera49@node-01.kelpcombe.internal:/srv/app"
            ),
            (0, 0, 4),
        ),
        (
            (
                "ssh pat@buildbox and scp kim@box:/tmp/x . and rsync -a src/ pat@buildbox:~ and git clone "
                "pat@gitbox:org/repo.git, connect as kim@box then login pat@buildbox"
            ),
            (
                "ssh rbarrera49@node-01.kelpcombe.internal and scp "
                "tkey97@dev-box-01.kelpcombe.internal:/tmp/x . and rsync -a src/ "
                "rbarrera49@node-01.kelpcombe.internal:~ and git clone "
                "rbarrera49@web-01.kelpcombe.internal:org/repo.git, connect as "
                "tkey97@dev-box-01.kelpcombe.internal then login rbarrera49@node-01.kelpcombe.internal"
            ),
            (0, 0, 6),
        ),
        (
            "write to pat@mail.orchard then kim@box.corp and ssh kim@nas.local",
            (
                "write to rbarrera49@kelpcombe.internal then tkey97@node-01.kelpcombe.internal and ssh "
                "tkey97@dev-box-01.kelpcombe.internal"
            ),
            (1, 0, 2),
        ),
        (
            (
                "image@sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 and "
                "0x7f@deadbeef0 and Foo@3e25a5 and Bar@1b6d3586 and fn@http://x and systemctl restart "
                "app@one.service and a@b and x=y@z and name@1.2.3 and react@latest and @scope/pkg@next "
                "and cdn.example/lodash@4.17"
            ),
            (
                "image@sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 and "
                "0x7f@deadbeef0 and rbarrera49@node-01.kelpcombe.internal and Bar@1b6d3586 and "
                "fn@http://x and systemctl restart app@one.service and a@b and x=y@z and name@1.2.3 and "
                "react@latest and @scope/pkg@next and cdn.example/lodash@4.17"
            ),
            (0, 0, 1),
        ),
        (
            (
                "Brand@Word and Word@Brand and 2026@box and 10.0.0.1@box and pat@example and kim@localhost "
                "and pat@test and pat@server"
            ),
            (
                "rbarrera49@node-01.kelpcombe.internal and tkey97@dev-box-01.kelpcombe.internal and "
                "2026@box and 10.0.0.1@box and lwright53@web-01.kelpcombe.internal and kim@localhost and "
                "lwright53@vpn-01.kelpcombe.internal and lwright53@monitor-01.kelpcombe.internal"
            ),
            (0, 0, 5),
        ),
        (
            "the account pat@orchard works, so does kim@cluster.",
            (
                "the account rbarrera49@node-01.kelpcombe.internal works, so does "
                "tkey97@dev-box-01.kelpcombe.internal."
            ),
            (0, 0, 2),
        ),
    ],
    ids=[
        "glued-prompt",
        "prompt",
        "login-target",
        "mail-like",
        "technical",
        "word-at-word",
        "remaining",
    ],
)
def test_the_token_pass_reads_each_shape_of_account_at_host(
    text: str, scrubbed_text: str, counts: tuple[int, int, int]
) -> None:
    """Each shape of account@host goes its own way by the token and its host alone.

    A prompt, a login target and a word at a bare word become the person's login at a role host, a
    mail-shaped public host an address, a glued prompt after a digit, code, a generic account and a
    reserved domain are left, and what remains a target. A glued prompt after letters and a hex id
    under seven characters are persons' tokens to the pass, the stated noise.
    """

    ledger = Ledger()

    result = scrubbed(text, ledger, (), ())

    assert result == scrubbed_text
    assert (ledger.email_count, ledger.hostname_count, ledger.target_count) == counts
    assert ledger.leftovers == 0
    assert scrubbed(result, Ledger(), (), ()) == result


# Texts with one value of every class the scrub replaces, for the pins on its placeholders.
SCRUB_TEXTS = (
    "mail pat@orchard.test and Kim@Orchard.test, home /home/pat and C:\\Users\\Demo Account\\repo",
    "curl https://alice:s3cret@internal.corp/api from 233.252.0.1 and nas.local, then 233.252.0.2",
    "then /Users/kim/code and C:/Users/pat/x",
)

# The values a scrub of SCRUB_TEXTS must leave no trace of.
SCRUB_ORIGINALS = (
    "pat",
    "kim",
    "alice",
    "s3cret",
    "orchard.test",
    "demo account",
    "233.252.0.",
    "nas.local",
    "internal.corp",
)


@pytest.mark.parametrize("source_id", ["run-0001", "q-0001", "a-long-id-0042"])
def test_the_same_seed_reruns_byte_identical_and_a_second_pass_changes_nothing(
    source_id: str,
) -> None:
    """Under one seed, two scrubs of the same text are the same bytes, and a scrub of the scrubbed text is a no-op: every detector skips what the scrub writes, the zone-carrying addresses and hosts, the private addresses and the run's own logins."""

    seed = seed_of(source_id)
    text = "\n".join(SCRUB_TEXTS)

    first = scrubbed(text, Ledger(seed), (), ())
    rerun = scrubbed(text, Ledger(seed), (), ())
    second = scrubbed(first, Ledger(seed), (), ())

    assert first == rerun == second
    assert seed_of(source_id) == seed != seed_of(source_id + "x")


def test_a_content_seeded_second_pass_leaks_nothing_and_keeps_the_zone_placeholders() -> (
    None
):
    """A run seeded from its own bytes gets a new seed once scrubbed, so a second pass may re-map a home-path login, and must still leave no original value and keep every zone address, zone host and private address as the first pass wrote them."""

    text = "\n".join(SCRUB_TEXTS)

    first = scrubbed(text, Ledger(seed_of(text)), (), ())
    second = scrubbed(first, Ledger(seed_of(first)), (), ())

    for original in SCRUB_ORIGINALS:
        assert original not in first.lower()
        assert original not in second.lower()
    kept = re.compile(
        r"[a-z]+\d\d@(?:[a-z-]+-\d+\.)?[a-z]+\.(?:internal|lan)|[a-z-]+-\d+\.[a-z]+\.(?:internal|lan)|\b(?:10|172)\.\d+\.\d+\.\d+\b"
    )
    assert kept.findall(second) == kept.findall(first)
    assert len(kept.findall(first)) >= 3


def test_what_the_scrub_wrote_under_a_zone_survives_another_seed_byte_for_byte() -> (
    None
):
    """A scrubbed prompt, prose target and address, each at a host under a zone, pass a second scrub under another seed unchanged: every exclusion keys on the zone as a whole name part with any prefix, so a role host under a zone is the scrub's own."""

    first = scrubbed(
        "pat@buildbox:~/work$ ls\nthe account kim@cluster works\nmail pat@orchard.test",
        Ledger(seed_of("one")),
        (),
        (),
    )

    second = scrubbed(first, Ledger(seed_of("two")), (), ())

    assert second == first
    assert re.search(
        r"[a-z]+\d\d@[a-z-]+-\d+\.[a-z]+\.(?:internal|lan):~/work\$", first
    )
    assert re.search(r"mail [a-z]+\d\d@[a-z]+\.(?:internal|lan)$", first)


def test_a_real_login_is_scrubbed_and_the_run_own_logins_are_skipped() -> None:
    """A login outside the run's own set is replaced on the first pass by one of that set, which the second pass then leaves alone, and the stated limit holds: a login equal to one of the run's own 1,024 passes the first pass unscrubbed."""

    ledger = Ledger(seed_of("run-0001"))
    own = sorted(ledger.own_logins)

    first = scrubbed("/home/pat and /Users/pat/code", ledger, (), ())
    login = first.removeprefix("/home/").split(" ", 1)[0]
    second = scrubbed(first, Ledger(seed_of("run-0001")), (), ())
    passed = scrubbed(f"/home/{own[0]}", Ledger(seed_of("run-0001")), (), ())

    assert "pat" not in first and login in ledger.own_logins
    assert first == f"/home/{login} and /Users/{login}/code" == second
    assert len(own) == OWN_LOGINS
    assert passed == f"/home/{own[0]}"


def test_every_identity_is_one_login_in_the_stated_form() -> None:
    """Over many seeds every identity is one login, first initial, surname and two digits, lower-case ASCII with no dot, unique within its run: the form the generator gives, and no first.last anywhere.

    A login's stem may equal a first name, as surnames do.
    """

    for seed in range(40):
        pool = Identities(seed)
        identities = [pool.next() for _ in range(OWN_LOGINS)]
        assert all(
            re.fullmatch(r"[a-z]+\d\d", identity.login) for identity in identities
        )
        assert len({identity.login for identity in identities}) == OWN_LOGINS


@pytest.mark.parametrize(
    ("text", "kept", "gone"),
    [
        ("scp ember@tile:/home/ember/file .", (), ("ember",)),
        (
            "systemctl restart task@one.service && mail ember@relay.test",
            ("task@one.service",),
            ("ember@relay",),
        ),
        (
            "systemctl status app@one.service\nssh ember@tile",
            ("app@one.service",),
            ("ember@tile",),
        ),
        (
            "ssh ember@10.2.3.4 and ssh devuser@tile and ssh pat@123node",
            ("@10.2.3.4",),
            ("ember", "devuser", "pat@"),
        ),
        ("pat@10.0.0.5:~/work$ ls", ("@10.0.0.5:~/work$",), ("pat@",)),
        (
            "https://relay.test/?email=ember@tile.local and ember+tag@tile.local and pat@NAS.LOCAL",
            (),
            ("ember", "pat@"),
        ),
        (
            "`ssh pat@buildbox` and `pat@buildbox:~/work$` and `ssh pat@nas.local`",
            ("`ssh ", ":~/work$`"),
            ("pat@",),
        ),
        (
            "mail ops@mail.invalid or dev@example.org or x@localhost and ops@sub.example.com",
            (
                "ops@mail.invalid",
                "dev@example.org",
                "x@localhost",
                "ops@sub.example.com",
            ),
            (),
        ),
        ("line\\rpat@buildbox and rpat@buildbox", ("line\\",), ("pat@", "rpat")),
        ("tile:/home/ember and C:/Users/pat/x", ("tile:/home/",), ("ember", "pat")),
        ("scp ember@node-a:/home/ember/file .", (":/home/",), ("ember",)),
        ("ssh ember@server.local", (), ("ember", "server.local")),
        (
            "ssh -V && mail ember+tag@tile.local",
            ("ssh -V && mail ",),
            ("ember", "+tag"),
        ),
        ("ssh ember+tag@tile.local", ("ssh ",), ("ember", "+tag")),
        (
            "systemctl list-units --type=service; mail ember@relay.test",
            ("--type=service; mail ",),
            ("ember",),
        ),
        (
            "Run systemctl status then mail ember@relay.test",
            ("Run systemctl status then mail ",),
            ("ember",),
        ),
        (
            "https://relay.test/users/ember@orchard.test/profile and /var/mail/ember@orchard.test",
            ("https://relay.test/users/", "/profile and /var/mail/"),
            ("ember", "orchard"),
        ),
        (
            "Contact devuser@relay.test and john.user@relay.test and dev_test@relay.test and cjenkins@relay.test",
            ("Contact ",),
            ("devuser", "john", "dev_test", "cjenkins", "relay.test"),
        ),
        (
            "devuser@tile.local:~/work$ git status",
            (":~/work$ git status",),
            ("devuser", "tile"),
        ),
        (
            "mail user+ember@relay.test and support+ember@tile.local",
            ("mail ",),
            ("ember", "+", "user@", "support"),
        ),
        (
            "mail ember@httpbox.test and ssh ember@http-proxy.local and git config user.email ember@123-mail.test",
            ("mail ", "ssh ", "git config user.email "),
            ("ember", "httpbox", "http-proxy", "123-mail"),
        ),
        (
            "ssh pat@buildbox\\nnpm install react@latest and echo ok\\nssh pat@server",
            ("\\nnpm install react@latest and echo ok\\nssh ",),
            ("pat@",),
        ),
        (
            'ssh -o "ProxyCommand=echo x | cat" ember@server and (ssh ember@server) and ssh -V # ember@server',
            ('ssh -o "ProxyCommand=echo x | cat" ', "(ssh ", "ssh -V # "),
            ("ember",),
        ),
        (
            'execute_bash({"command": "ssh ember@server"}) and bash -c "ssh ember@server" and $(ssh ember@server)',
            ('execute_bash({"command": "ssh ', 'bash -c "ssh ', "$(ssh "),
            ("ember",),
        ),
        (
            "ssh -V \\\nember@server and root@c3f1-0042:/app# ssh ember@server",
            ("ssh -V \\\n", "root@c3f1-0042:/app# ssh "),
            ("ember",),
        ),
        (
            "Mail me at pat@orchard.test and SSH into pat@tile",
            ("Mail me at ", "SSH into "),
            ("pat", "orchard", "tile"),
        ),
        (
            "a@b and x=y@z and Bar@1b6d3586 and s@relay.test and ember@a",
            ("a@b and x=y@z and Bar@1b6d3586 and s@relay.test and ember@a",),
            (),
        ),
        (
            "https://alice:pw@ci-01.kelpcombe.internal/ and https://kim@ci-01.kelpcombe.internal/",
            ("@ci-01.kelpcombe.internal/ and https://kim@ci-01.kelpcombe.internal/",),
            ("alice", "pw"),
        ),
        (
            (
                "ssh ember+tag@tile and scp ember@tile:/x/image@sha256:"
                "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 ."
            ),
            (
                "ssh ",
                ":/x/image@sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 .",
            ),
            ("ember", "+tag"),
        ),
        (
            "1root@c3f1-0042:/app# ls and 0.5root@c3f1-0042:/app# and 2026-pat@box",
            ("1root@c3f1-0042:/app# ls and 0.5root@c3f1-0042:/app# and 2026-pat@box",),
            (),
        ),
        (
            (
                "pkg@npm:other and git+https://relay.test/org/repo.git@main and "
                "pkg@git+https://relay.test/x and react@18 and pkg@v2-rc1"
            ),
            (
                (
                    "pkg@npm:other and git+https://relay.test/org/repo.git@main and "
                    "pkg@git+https://relay.test/x and react@18 and pkg@v2-rc1"
                ),
            ),
            (),
        ),
        (
            "systemctl status getty@tty1 and Foo@3e25a5",
            ("systemctl status ",),
            ("getty", "Foo@"),
        ),
        (
            "mail ember@v2.orchard.test and ember@1.2.orchard.test and ssh ember@v2.local and ssh ember@10.0.0.1.wild.test",
            ("mail ", "ssh "),
            ("ember", "orchard", "v2.local", "wild.test"),
        ),
        (
            "name@1.2.3 and react@latest and pkg@v2-rc1 and pkg@1.0.0-beta.1 and pkg@1.2.3-SNAPSHOT and react@18",
            (
                "name@1.2.3 and react@latest and pkg@v2-rc1 and pkg@1.0.0-beta.1 and pkg@1.2.3-SNAPSHOT and react@18",
            ),
            (),
        ),
        (
            "scp ember@git:/home/ember/file . and git clone ember@git:org/repo.git and ember@http:~/work$ ls",
            ("/file .", ":org/repo.git", ":~/work$ ls"),
            ("ember", "@git", "@http"),
        ),
        (
            (
                "fn@http://x and pkg@git+https://relay.test/x and image@sha256:"
                "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 and pkg@npm:other"
            ),
            (
                (
                    "fn@http://x and pkg@git+https://relay.test/x and image@sha256:"
                    "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 and pkg@npm:other"
                ),
            ),
            (),
        ),
        (
            "C:\\mail\\ember@relay.test\\inbox and C:\\temp\\robert@relay.test and C:\\\\temp\\\\nancy@relay.test",
            ("C:\\mail\\", "\\inbox", "C:\\temp\\", "C:\\\\temp\\\\"),
            ("ember", "robert", "obert", "nancy", "ancy", "relay.test"),
        ),
        (
            (
                "line one\\nrobert@relay.test and cd /app\\nnas.local and C:\\new\\nas.local and "
                "echo ok\\nroot@c3f1-0042:/app# ls"
            ),
            ("line one\\", "cd /app\\", "C:\\new\\", "echo ok\\"),
            ("robert", "nas.local", "root@c3f1"),
        ),
        (
            "execute_bash(command=next\nC:\\Users\\Ember\\work) and\nC:\\Users\\pat\\x",
            ("execute_bash(command=next\nC:\\Users\\", "\nC:\\Users\\"),
            ("Ember", "pat"),
        ),
        (
            (
                '{"command": "next\\nC:\\\\Users\\\\Ember\\\\work"} and '
                '{"command": "dir C:\\\\work\\\\src\\nember@relay.test"}'
            ),
            (
                '{"command": "next\\nC:\\\\Users\\\\Ember\\\\work"}',
                '"dir C:\\\\work\\\\src\\',
            ),
            ("ember@", "relay.test"),
        ),
        (
            "scp -r ember@a:/Users/ember backup/",
            ("scp -r ember@a:/Users/", " backup/"),
            ("/Users/ember",),
        ),
        (
            "copy \\\\233.252.0.1\\share\\file and copy //233.252.0.2/share/file",
            ("copy \\\\", "\\share\\file and copy //", "/share/file"),
            ("233.252.0.",),
        ),
        (
            "C:\\Program Files\\nuser@relay.test and C:\\mail\\nuser@relay.test",
            ("C:\\Program Files\\", "C:\\mail\\"),
            ("nuser", "user@", "relay.test"),
        ),
        (
            "C:\\x\\ns@relay.test and \\nab@tile and s@relay.test",
            ("C:\\x\\", "s@relay.test"),
            ("ns@", "ab@", "tile"),
        ),
        (
            "tool.test(command=C:\\Users\\Demo Account.) and tool.test(command=C:\\Users\\Demo Account, timeout=30)",
            ("tool.test(command=C:\\Users\\", ".) and ", ", timeout=30)"),
            ("Demo", "Account"),
        ),
        (
            '{"url":"https://relay.test","email":"ember@relay.test"} and <https://alice:pw@relay.test/x>',
            (
                '{"url":"https://relay.test","email":',
                '"} and <https://',
                "@relay.test/x>",
            ),
            ("ember", "alice", "pw"),
        ),
        (
            "https://demo:abc'123@relay.test/path and https://demo:a%27b@relay.test/path",
            ("https://", "@relay.test/path and https://"),
            ("demo", "abc'123", "a%27b"),
        ),
        (
            "copy C:\\Users\\Demo D:\\Users\\Other Account\\docs",
            ("copy C:\\Users\\", " D:\\Users\\", "\\docs"),
            ("Demo", "Other", "Account"),
        ),
        (
            (
                "C:\\Users\\Demo@ C:\\Users\\Demo.@ C:\\Users\\Demo.+tag@ C:\\Users\\Demo.+a@b "
                "C:\\Users\\Demo@b. C:\\Users\\Demo@b- C:\\Users\\Demo%2Btag@b. and /home/Demo+1"
            ),
            (
                "@ C:\\Users\\",
                ".@ C:\\Users\\",
                ".+tag@ C:\\Users\\",
                ".+a@b C:",
                "@b. C:",
                "@b- C:",
                "%2Btag@b. and /home/",
                "+1",
            ),
            ("Demo",),
        ),
        (
            (
                "C:/Users/Demo@ C:/Users/Demo.@ C:/Users/Demo.+tag@ C:/Users/Demo.+a@b "
                "C:/Users/Demo@b. C:/Users/Demo@b- C:/Users/Demo%2Btag@b."
            ),
            (
                "@ C:/Users/",
                ".@ C:/Users/",
                ".+tag@ C:/Users/",
                ".+a@b C:",
                "@b. C:",
                "@b- C:",
                "%2Btag@b.",
            ),
            ("Demo",),
        ),
        (
            (
                "/home/Demo@ /home/Demo.@ /home/Demo.+tag@ /home/Demo.+a@b "
                "/home/Demo@b. /home/Demo@b- /home/Demo%2Btag@b. and /home/Demo@ab"
            ),
            (
                "@ /home/",
                ".@ /home/",
                ".+tag@ /home/",
                ".+a@b /home/",
                "@b. /home/",
                "@b- /home/",
                "%2Btag@b. and /home/",
            ),
            ("Demo", "@ab"),
        ),
    ],
    ids=[
        "remote-home",
        "unit-then-mail",
        "unit-then-ssh",
        "ssh-wins",
        "prompt-at-address",
        "query-and-plus",
        "backticks",
        "placeholder-domains",
        "pasted-return-limit",
        "drive-letter",
        "hyphen-drive",
        "placeholder-first-word",
        "plus-after-a-command",
        "plus-after-ssh",
        "unit-then-mail-semicolon",
        "unit-word-in-prose",
        "url-path",
        "generic-tails",
        "generic-tail-prompt",
        "plus-generic-base",
        "http-hosts",
        "json-newline",
        "quoted-and-comment",
        "wrapper-and-subshell",
        "continuation-and-prompt",
        "prose-verbs",
        "one-character-sides",
        "credential-at-zone",
        "plus-login-and-digest",
        "digit-led",
        "pins-and-aliases",
        "stated-noise",
        "version-like-hosts",
        "version-tokens",
        "bare-alias-hosts",
        "schemes-and-digests",
        "windows-paths",
        "pasted-json-limit",
        "home-after-a-rendered-newline",
        "pasted-json-home-limit",
        "one-letter-host",
        "unc-address",
        "raw-steps-before-accounts",
        "short-accounts-after-a-path-step",
        "two-word-account-in-a-rendered-call",
        "compact-json-in-a-decoded-string",
        "apostrophe-credential",
        "second-drive",
        "hostless-backslash",
        "hostless-slash",
        "hostless-home",
    ],
)
def test_the_passes_place_what_the_reviews_found_and_leave_what_is_no_person(
    text: str, kept: tuple[str, ...], gone: tuple[str, ...]
) -> None:
    """Each case a review found, placed or left by the token's shape and its host alone, with every character around the token kept: the ids name the cases."""

    ledger = Ledger()

    first = scrubbed(text, ledger, (), ())
    second = scrubbed(first, Ledger(), (), ())

    assert first == second
    assert all(piece in first for piece in kept), first
    assert all(piece not in first for piece in gone), first


def by_originals(text: str, ledger: Ledger) -> str:
    """The text with every placeholder the ledger handed out replaced by the original it stands for, in angle brackets.

    So two scrubs compare on what they replaced and with what identity, not on which login, role
    word or address the seed gave each.
    """

    for host, role_host in ledger.hostnames.items():
        text = text.replace(role_host, f"<host {host}>")
    for address, private in ledger.hosts.items():
        text = text.replace(private, f"<address {address}>")
    for key, identity in ledger.people.items():
        text = text.replace(identity.login, f"<person {key}>")

    return text.replace(ledger.zone, "<zone>")


def test_the_scrub_of_a_rendered_call_is_the_rendering_of_its_scrubbed_arguments() -> (
    None
):
    """For a tool call's arguments, the scrub of the rendered call is the call rendered after scrubbed_call walked its arguments in place, each placeholder read back to the original it stands for through its own ledger.

    The placeholders' numbering follows the pass order and may differ, the originals and their
    identities may not, and the rendering's own syntax, name, parentheses, key=value and commas, is
    no part of any token.
    """

    arguments = {
        "command": "ssh ember@tile && cat /home/ember/notes\nmail ember@relay.test",
        "path": "C:\\Users\\Demo Account\\x",
        "hosts": ["nas.local", "233.252.0.1", "ember@nas.local"],
        "timeout": 30,
        "sudo": False,
    }
    seed = seed_of("call")
    call = ToolCall(name="execute_bash", arguments=arguments)

    whole_ledger = Ledger(seed)
    whole = scrubbed(rendered_call(call), whole_ledger, (), ())
    ledger = Ledger(seed)
    document = scrubbed_call(call, ledger, (), (), ("messages", 0, "tool_calls", 0))
    piecewise = rendered_call(ToolCall.model_validate(document))

    assert by_originals(whole, whole_ledger) == by_originals(piecewise, ledger)
    assert "<person ember>" in by_originals(whole, whole_ledger)
    assert "ember@" not in whole and "Demo" not in whole and "Account" not in whole
    assert "nas.local" not in whole and "233.252.0.1" not in whole
    assert whole.startswith("execute_bash(command=")
    assert whole.endswith(", timeout=30, sudo=false)")


def follow_name(character: str) -> str:
    """The character's Unicode name as a row id, lower-case and hyphenated; its code point where it has none, as a control character has not."""

    name = unicodedata.name(character, f"u+{ord(character):04x}")

    return name.lower().replace(" ", "-")


def account_follows() -> dict[str, tuple[str, bool]]:
    """One row per follow after a two-word Windows account, each with whether the account ends whole there, the enders and the marks the module's own.

    Every ender, the forbidden characters but the colon, the line boundaries and the closers,
    each sentence mark before each ender, a space and the end, a run of marks before a space and
    the end, a CRLF, the end itself, and the two non-follows, a space with more prose and the
    colon of a drive.
    """

    enders = {
        f"ender-{follow_name(character)}": character for character in ACCOUNT_ENDERS
    }
    rows: dict[str, tuple[str, bool]] = {
        name: (f"{ender}next", True) for name, ender in enders.items()
    }
    rows["ender-crlf"] = ("\r\nnext", True)
    for mark in SENTENCE_PUNCTUATION:
        name = follow_name(mark)
        for ender_name, ender in enders.items():
            rows[f"{name}-before-{ender_name}"] = (f"{mark}{ender}next", True)
        rows[f"{name}-space"] = (f"{mark} Next", True)
        rows[f"{name}-end"] = (mark, True)
    for name, run in (
        ("ellipsis", "..."),
        ("double-bang", "!!"),
        ("question-bang", "?!"),
    ):
        rows[f"{name}-space"] = (f"{run} Next", True)
        rows[f"{name}-end"] = (run, True)
    rows["end"] = ("", True)
    rows["space-word"] = (" backup", False)
    rows["colon-drive"] = (" D:\\Users\\Other\\docs", False)

    return rows


ACCOUNT_FOLLOWS = account_follows()


def ends_where_the_follow_says(follow: str) -> None:
    """One cell of the follow table: the two-word account before the follow is one login whole, or one word where the table says so.

    The one-word account before the same follow is the control.
    """

    text, whole = ACCOUNT_FOLLOWS[follow]
    login = r"[a-z]+\d\d"
    tail = re.escape(text).replace("Other", login)

    two_words = scrubbed(f"copy C:\\Users\\Demo Account{text}", Ledger(), (), ())
    one_word = scrubbed(f"copy C:\\Users\\Demo{text}", Ledger(), (), ())

    expected = rf"copy C:\\Users\\{login}{'' if whole else ' Account'}{tail}"
    assert re.fullmatch(expected, two_words), two_words
    controls = [rf"copy C:\\Users\\{login}{tail}"]
    if follow == "space-word":
        controls.append(rf"copy C:\\Users\\{login}")
    assert any(re.fullmatch(control, one_word) for control in controls), one_word
    assert "Demo" not in two_words and "Demo" not in one_word


def test_a_two_word_windows_account_ends_where_the_follow_set_says() -> None:
    """A two-word Windows account is one login whole before each follow in the generated table, and one word before a space with more prose or a colon, where the drive letter after is a new path.

    Every follow is a cell of this one item, so a failure names its follow; the one-word account
    before the same follow is the control.
    """

    checked_cells(
        (follow, partial(ends_where_the_follow_says, follow))
        for follow in sorted(ACCOUNT_FOLLOWS)
    )


def test_a_pasted_escape_letter_joins_the_account_it_leads() -> None:
    """Under the raw-text limit, a backslash, r and pat@buildbox name the account rpat, one person with a bare rpat@buildbox, the letter gone with it under any seed."""

    for seed in range(3):
        first = scrubbed("line\\rpat@buildbox and rpat@buildbox", Ledger(seed), (), ())

        logins = re.findall(r"[a-z]+\d\d", first)
        assert len(logins) == 2 and len(set(logins)) == 1
        assert first.startswith("line\\" + logins[0] + "@")


def test_a_credential_whose_name_is_a_login_of_the_run_loses_its_password() -> None:
    """The own-login exemption holds without a password alone: a user info of the run's first login and a password is replaced like any other, the password gone, where the bare login at a URL stays."""

    ledger = Ledger(0)
    own = min(ledger.own_logins)

    first = scrubbed(
        f"https://{own}:12345@relay.test/path and https://{own}@relay.test/path",
        ledger,
        (),
        (),
    )

    assert "12345" not in first
    assert first.endswith(f"@relay.test/path and https://{own}@relay.test/path")
    assert ledger.credential_count == 1


def test_the_address_lookahead_agrees_with_the_address_pass_on_every_short_host() -> (
    None
):
    """Over every one- and two-character continuation after an at sign, the printable ASCII characters and the empty string, the shared lookahead says an address begins exactly when the address pass reads a host of two characters or more there.

    So a home detector never defers to a pass that then leaves the token.
    """

    from thirdviewbench.data.survey.worker import scrub

    lookahead = re.compile(scrub.NO_ADDRESS_AHEAD)
    characters = [chr(code) for code in range(32, 127)]
    continuations = [""] + characters + [a + b for a in characters for b in characters]

    for continuation in continuations:
        begins = lookahead.match("@" + continuation) is None
        found = scrub.ACCOUNT_AT_HOST.match("x@" + continuation)
        taken = found is not None and len(found.group("host")) >= 2

        assert begins == taken, (continuation, begins, taken)


@pytest.mark.parametrize("seed", [0, 87654])
def test_a_user_name_that_is_a_plus_tag_alone_keys_whole(seed: int) -> None:
    """A URL user name that is a plus tag alone, +tag1, keys as itself, since an empty key is no person: +tag1 and +tag2 are two logins and +tag1 again the first, under two seeds."""

    ledger = Ledger(seed)

    first = scrubbed(
        "https://+tag1@relay.test/a https://+tag2@relay.test/b https://+tag1@relay.test/c",
        ledger,
        (),
        (),
    )

    logins = re.findall(r"[a-z]+\d\d", first)
    assert len(logins) == 3 and logins[0] == logins[2] != logins[1]
    assert (ledger.credential_count, len(ledger.people)) == (3, 2)
    assert "tag" not in first


@pytest.mark.parametrize("seed", [0, 87654])
def test_a_user_info_with_neither_name_nor_password_is_nobody(seed: int) -> None:
    """A URL whose user info is an empty name and an empty password, :@, names nobody, so no login is made for it and the text stands, as @ alone does, while demo:@, ::@ and :pw+one@ are credentials and replaced, under two seeds."""

    ledger = Ledger(seed)

    first = scrubbed(
        "redis://:@127.0.0.1:6379/0 redis://@127.0.0.1:6379/1 redis://demo:@127.0.0.1:6379/2 "
        "redis://::@127.0.0.1:6379/3 redis://:pw+one@127.0.0.1:6379/4",
        ledger,
        (),
        (),
    )

    assert first.startswith(
        "redis://:@127.0.0.1:6379/0 redis://@127.0.0.1:6379/1 redis://"
    )
    assert len(re.findall(r"[a-z]+\d\d@", first)) == 3
    assert (ledger.credential_count, len(ledger.people)) == (3, 3)
    assert "demo" not in first and "pw" not in first


@pytest.mark.parametrize("seed", [0, 87654])
def test_two_password_only_credentials_differing_after_a_plus_are_two_persons(
    seed: int,
) -> None:
    """A user info that is a password alone is its own person, keyed by the whole password: two that differ after a plus are two logins, the same one twice is one, under two seeds, since a plus in a password is user info under RFC 3986 and no tag."""

    ledger = Ledger(seed)

    first = scrubbed(
        "redis://:pw+a@127.0.0.1:6379/0 redis://:pw+b@127.0.0.1:6379/0 redis://:pw+a@127.0.0.1:6379/0",
        ledger,
        (),
        (),
    )

    logins = re.findall(r"[a-z]+\d\d", first)
    assert len(logins) == 3 and logins[0] == logins[2] != logins[1]
    assert ledger.credential_count == 3 and "pw" not in first


@pytest.mark.parametrize("seed", [0, 87654])
@pytest.mark.parametrize("account", ["ember+tag", "ember"])
def test_one_account_is_one_person_as_an_address_a_credential_and_a_target(
    account: str, seed: int
) -> None:
    """The same account as an address, as a URL credential with and without a password, as a login target and as a home folder is one login under two seeds.

    The plus tag is off and the case folded by the one key every pass uses, the untagged account the
    control and the same person. The home is spelled here on its own, capitalised and bare, so a key
    that kept the tag or the case would show.
    """

    ledger = Ledger(seed)

    first = scrubbed(
        f"mail {account}@relay.test and https://{account}@relay.test/x and "
        f"https://{account}:pw@relay.test/x and ssh {account}@tile and "
        f"{account.title()}@relay.test and /home/Ember",
        ledger,
        (),
        (),
    )

    logins = re.findall(r"[a-z]+\d\d", first)
    assert len(logins) == 6 and len(set(logins)) == 1
    assert "ember" not in first and "pw" not in first
    assert (ledger.email_count, ledger.credential_count, ledger.target_count) == (
        2,
        2,
        1,
    )
    assert ledger.home_path_count == 1 and len(ledger.people) == 1


def test_a_two_word_home_in_a_code_span_or_typographic_quotes_is_the_person_it_is_bare() -> (
    None
):
    """A two-word Windows home inside a Markdown code span, inside typographic quotes and in its bare path form are one login, the whole account each time, since the backtick and the closing quotes end the second word as a bracket does."""

    ledger = Ledger()

    first = scrubbed(
        "`C:\\Users\\Demo Account` and \u201cC:\\Users\\Demo Account\u201d and "
        "\u2018C:\\Users\\Demo Account\u2019 and C:\\Users\\Demo Account\\x",
        ledger,
        (),
        (),
    )

    logins = re.findall(r"[a-z]+\d\d", first)
    assert len(logins) == 4 and len(set(logins)) == 1
    assert ledger.home_path_count == 4
    assert "Demo" not in first and "Account" not in first


@pytest.mark.parametrize("seed", [0, 87654])
@pytest.mark.parametrize("address", ["Demo.+tag@relay.test", "Demo%2Btag@relay.test"])
def test_an_address_inside_a_home_is_the_person_it_is_outside_in_every_spelling(
    address: str, seed: int
) -> None:
    """A dotted plus-address and a percent-encoded one, valid local parts, inside a home folder in each spelling are the address pass's whole: one person with the same address outside, four addresses counted and no home, under two seeds.

    The spellings: a drive and backslashes, a drive and slashes, and /home/.

    The same account before ".+next", no address, is a one-word home, and before ".+notes@" with no
    host it is a home too, the hostless at sign no address.
    """

    ledger = Ledger(seed)

    first = scrubbed(
        f"{address} C:\\Users\\{address} C:/Users/{address} /home/{address} "
        "and C:\\Users\\Demo.+next and /home/Demo.+notes@",
        ledger,
        (),
        (),
    )

    logins = re.findall(r"[a-z]+\d\d", first)
    assert len(logins) == 6 and len(set(logins[:4])) == 1
    assert (ledger.email_count, ledger.home_path_count) == (4, 2)
    assert "Demo" not in first
    assert first.endswith(f"C:\\Users\\{logins[4]}.+next and /home/{logins[5]}.+notes@")


def test_a_home_whose_account_is_an_address_is_the_token_pass_whole_and_one_person() -> (
    None
):
    """/home/<name>@<public host>, its plus-tagged form, the same under /Users/ in a URL path and under a Windows Users folder are addresses, the host rule applied, and one person with the bare address and the home folder."""

    first = scrubbed(
        "/home/ember@relay.test and ember@relay.test and /home/ember+tag@relay.test and "
        "https://relay.test/Users/ember@relay.test/x and C:\\Users\\ember@relay.test and /home/ember/x",
        Ledger(),
        (),
        (),
    )

    assert len(set(re.findall(r"[a-z]+\d\d", first))) == 1
    assert "ember" not in first
    assert "relay.test" not in first.replace("https://relay.test/", "")
    assert first.count("@kelpcombe.internal") == 5


def test_a_remote_home_behind_a_hyphenated_host_is_one_person_and_keeps_the_next_operand() -> (
    None
):
    """The a of node-a: is no drive letter, so the home folder behind it is the POSIX rule's and its account the target's person: one login twice, and the operand after the path kept."""

    first = scrubbed("scp -r ember@node-a:/Users/ember backup/", Ledger(), (), ())

    logins = re.findall(r"[a-z]+\d\d", first)
    assert len(logins) == 2 and len(set(logins)) == 1
    assert first.endswith(f":/Users/{logins[0]} backup/")
    assert "ember" not in first and "node-a" not in first


def test_host_names_are_unbounded_and_distinct() -> None:
    """A run naming more private hosts than twenty roles times ninety-nine numbers must still get a distinct name for each, by a counter per role: the bounded form hung the worker once every name was taken."""

    ledger = Ledger()

    names = [ledger.host_name() for _ in range(2500)]

    assert len(set(names)) == 2500
    assert all(
        re.fullmatch(r"[a-z-]+-\d{2,}\.[a-z]+\.(?:internal|lan)", name)
        for name in names
    )


class UnawareLedger(Ledger):
    """The control: a ledger whose credential pass does not know the scrub's own hosts, as the defect had it."""

    def credential(self, found: re.Match[str]) -> str:
        if found.group(1) in self.own_logins:
            return found.group(0)

        self.credential_count += 1
        return f"{self.person(found.group(1) or found.group(0)).login}@"


def test_own_logins_grow_and_a_credential_at_an_own_host_is_the_scrub_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every login the run generates joins the skip set past the bound, pinned with the bound at two, and a URL credential the scrub wrote at a role host under a zone survives a second pass under another seed, where a zone-blind control rewrites it."""

    from thirdviewbench.data.survey.worker import scrub

    monkeypatch.setattr(scrub, "OWN_LOGINS", 2)
    ledger = Ledger()
    scrubbed("ann@x.test bea@x.test cal@x.test", ledger, (), ())
    first = scrubbed(
        "curl https://alice:pw@internal.corp/api", Ledger(seed_of("one")), (), ()
    )

    second = scrubbed(first, Ledger(seed_of("two")), (), ())
    control = scrubbed(first, UnawareLedger(seed_of("two")), (), ())

    assert len(ledger.own_logins) == 3
    assert all(
        identity.login in ledger.own_logins for identity in ledger.people.values()
    )
    assert second == first
    assert control != first and "@" in control


def test_grouping_keys_come_from_the_raw_values_whatever_the_placeholders(
    tmp_path: Path,
) -> None:
    """Two rows with the identical task naming an address are one task to the deduplication, and two rows in the identical repository naming a host are one repository to the same-repo counts, whatever placeholders each run's seed gave the stored strings.

    The keys hash the raw values and never store them.
    """

    source = "example-issues"
    rows = rows_of(PINNED, source)
    first = {
        **rows[0],
        "instance_id": "check ember@relay.test",
        "repo": "tile.local/team",
        "resolved": 1,
    }
    second = {
        **rows[1],
        "instance_id": "check ember@relay.test",
        "repo": "tile.local/team",
        "resolved": 1,
        "trajectory_id": "run-second",
    }
    third = {
        **rows[2],
        "instance_id": "other task",
        "repo": "tile.local/team",
        "resolved": 1,
        "trajectory_id": "run-third",
    }
    options = options_of(PINNED, source, tmp_path)
    options = replace(
        options,
        source=replace(
            options.source,
            entries=(
                FileEntry(
                    path=str(
                        rows_file(PINNED, source, tmp_path, [first, second, third])
                    )
                ),
            ),
        ),
    )

    funnel = survey(options)

    summaries = {s.source_id: s for s in summaries_in(options.out / "summaries.jsonl")}
    first_id = first["trajectory_id"]
    assert isinstance(first_id, str)
    assert summaries[first_id].task != summaries["run-second"].task
    assert summaries[first_id].task_sha256 == summaries["run-second"].task_sha256
    assert len({s.repo_sha256 for s in summaries.values()}) == 1
    assert len({s.repository for s in summaries.values()}) > 1
    assert funnel.after["deduplicated"] == funnel.after["resolved"] - 1
    assert summaries["run-third"].same_repo_sessions >= 1
    assert "ember" not in json.dumps([s.model_dump() for s in summaries.values()])
    assert "tile.local" not in json.dumps([s.model_dump() for s in summaries.values()])


def test_a_summary_with_a_blank_text_field_is_refused() -> None:
    """A saved summary with a one-space task, kind or language is refused by the contract, so --refilter's settlement never passes one the input boundary would have refused."""

    record = summaries_in(DATA / "example-issues" / "summaries.jsonl")[0].model_dump(
        mode="json"
    )
    for field in ("task", "task_kind", "language"):
        with pytest.raises(ValueError, match=field):
            RunSummary.model_validate({**record, field: " "})


def test_the_zones_and_role_words_are_plain_and_never_matched() -> None:
    """The dozen zones are lower-case compounds under the two reserved suffixes, the role words plain, and an address, a target or a host the scrub writes under a zone, a role host included, is left by every pass, so a second pass is a no-op."""

    assert len(ZONES) == len(set(ZONES)) == 12
    assert all(re.fullmatch(r"[a-z]+\.(?:internal|lan)", zone) for zone in ZONES)
    assert all(re.fullmatch(r"[a-z]+(?:-[a-z]+)?", role) for role in ROLES)
    for zone in ZONES:
        written = (
            f"mail aberg01@{zone} then ssh aberg01@db-02.{zone} and ping db-02.{zone}"
        )
        assert scrubbed(written, Ledger(), (), ()) == written
        assert PRIVATE_HOSTNAME.search(f"ssh db-02.{zone} now") is None
    assert PRIVATE_HOSTNAME.search("ssh db-02.other.internal now") is not None
    assert (
        scrubbed("ssh pat@fakekelpcombe.internal", Ledger(), (), ())
        != "ssh pat@fakekelpcombe.internal"
    )


# Hand-written accounts and hosts for the property test over every template the target shapes name.
PROPERTY_ACCOUNTS = (
    "ember9",
    "kimlee2",
    "pat_07",
    "devq4",
    "devuser",
    "alice.support",
    "robert3",
    "nadia_5",
)

# The hosts, each with the shape its placeholder takes by the host alone: a bare word or a private-suffix host a role host, an address itself, a mail-shaped public host the zone.
PROPERTY_HOSTS = {
    "tile": "role",
    "node-a": "role",
    "123node": "role",
    "server.local": "role",
    "build-7.corp": "role",
    "10.2.3.4": "kept",
    "relay.test": "zone",
    "v2.relay.test": "zone",
    "1.2.relay.test": "zone",
    "v1.local": "role",
}

# The templates, each with the account in its place: prompts, commands, prose, a URL query and path, a plus-address, fenced code, a glued prompt, a home folder whose account is an address, and a home folder alone, two-word Windows accounts among them.
PROPERTY_TEMPLATES = {
    "prompt-path": "{a}@{h}:~/work$ ls",
    "prompt-bracket": "[{a}@{h} ~]$ ls",
    "prompt-space": "{a}@{h} ~ $ echo",
    "ssh": "ssh {a}@{h}",
    "scp": "scp {a}@{h}:/home/{a}/file .",
    "rsync": "rsync -a src/ {a}@{h}:~",
    "mail": "mail {a}@{h}",
    "prose-connect": "connect as {a}@{h} then",
    "prose-account": "the account {a}@{h} works.",
    "prose-contact": "Contact {a}@{h} today",
    "query": "https://relay.test/?email={a}@{h}",
    "url-path": "https://relay.test/users/{a}@{h}/profile",
    "plus": "{a}+tag@{h}",
    "fenced": "```\nssh {a}@{h}\n```",
    "generic-prompt": "1root@{h}:/app# ls",
    "home-address": "/home/{a}@{h}",
    "home-plus": "/home/{a}+tag@{h}",
    "users-url": "https://relay.test/Users/{a}@{h}/x",
    "windows-home-address": "C:\\Users\\{a}@{h}",
    "windows-home": "C:\\Users\\{a}\\work",
    "windows-home-two-words": "C:\\Users\\{a} Account\\work",
    "windows-home-two-words-period": "(see C:\\Users\\{a} Account).",
    "windows-home-two-words-newline": "C:\\Users\\{a} Account\nnext",
    "posix-home": "/home/{a}/work",
}

# How each template is framed: alone, a command before or after, two to a line, the adapter's tool call as it renders one, a quoted pipe or command, a continuation, a subshell, a full prompt, a comment, and a Windows path, single or doubled.
PROPERTY_FRAMES = {
    "alone": "{t}",
    "command-before": "ssh -V && {t}",
    "command-after": "{t} && ls -la",
    "two-on-a-line": "{t} and {t2}",
    "tool-argument": "execute_bash(command={t})",
    "quoted-pipe": 'sh -c "echo x | cat" && {t}',
    "quoted-command": 'bash -c "{t}"',
    "continuation": "ssh -V \\\n{t}",
    "subshell": "$({t})",
    "after-prompt": "root@c3f1-0042:/app# {t}",
    "comment": "ls # {t}",
    "backslash-path": "C:\\mail\\{t}\\inbox",
    "doubled-backslash-path": "C:\\\\mail\\\\{t}\\\\inbox",
}

# A role host under a zone, and a zone, as the scrub writes them.
ROLE_HOST = rf"[a-z-]+-\d\d\.(?:{ZONE_ALTERNATION})"

ZONE_HOST = rf"(?:{ZONE_ALTERNATION})"


def expected_form(template: str, frame: str, host: str, shape: str) -> str:
    """The pattern the scrubbed text must match whole: the template in its frame with the account a login, the same login at every place, the host in the shape the host alone picks, and every other character as written.

    The glued prompt's host is placed by the hostname pass alone, so a private-suffix host becomes a
    role host and any other stays. A plus tag goes with its account.
    """

    if template == "generic-prompt":
        placed = ROLE_HOST if PRIVATE_SUFFIX_HOST.search(host) else re.escape(host)
    else:
        placed = {"role": ROLE_HOST, "kept": re.escape(host), "zone": ZONE_HOST}[shape]

    token = (
        PROPERTY_TEMPLATES[template]
        .replace("{a}+tag", "{a}")
        .replace("{a} Account", "{a}")
    )
    other = PROPERTY_TEMPLATES["prose-account"].format(a="QQOTHER", h="QQBOX")
    text = PROPERTY_FRAMES[frame].format(
        t=token.format(a="QQACCOUNT", h="QQHOST"), t2=other
    )

    return (
        re.escape(text)
        .replace("QQACCOUNT", r"(?P<login>[a-z]+\d\d)", 1)
        .replace("QQACCOUNT", "(?P=login)")
        .replace("QQHOST", placed)
        .replace("QQOTHER", r"[a-z]+\d\d")
        .replace("QQBOX", ROLE_HOST)
    )


def one_host_per_shape() -> list[tuple[str, str]]:
    """The first host of each placeholder shape in PROPERTY_HOSTS, for a frame whose characters reach no host."""

    first: dict[str, str] = {}
    for host, shape in PROPERTY_HOSTS.items():
        first.setdefault(shape, host)

    return [(host, shape) for shape, host in first.items()]


def hosts_met(template: str, frame: str) -> list[tuple[str, str]]:
    """The hosts a template's token takes in a frame, each with its shape, by what the frame's characters read of the host.

    The empty host, kept, where the template has no host. Every host in the frame alone, where
    the template's own rule reads each host's spelling: placed's shape tests and the glued
    prompt's PRIVATE_HOSTNAME. One host per shape in every other frame: the frame's characters
    meet the token's ends, and of the host they read its placeholder's shape on the second pass
    and its last character, alphanumeric under HOST for every host, never its spelling.
    """

    if "{h}" not in PROPERTY_TEMPLATES[template]:
        return [("", "kept")]

    if frame == "alone":
        return list(PROPERTY_HOSTS.items())

    return one_host_per_shape()


def placed_whole(
    template: str, frame: str, account: str, host: str, shape: str
) -> None:
    """The property on one cell: the scrubbed text matches its expected form whole, a second pass under the same seed changes nothing, and neither the account nor the other line's is left."""

    token = PROPERTY_TEMPLATES[template].format(a=account, h=host)
    other = PROPERTY_TEMPLATES["prose-account"].format(a="zorv3", h="box")
    text = PROPERTY_FRAMES[frame].format(t=token, t2=other)
    ledger = Ledger(seed_of(text))

    first = scrubbed(text, ledger, (), ())
    second = scrubbed(first, Ledger(seed_of(text)), (), ())

    assert second == first
    assert re.fullmatch(expected_form(template, frame, host, shape), first)
    assert account.lower() not in first.lower() or template == "generic-prompt"
    assert "zorv3" not in first


@pytest.mark.parametrize("template", sorted(PROPERTY_TEMPLATES))
def test_a_template_in_every_frame_takes_the_hosts_the_frame_meets_with_the_rest_kept(
    template: str,
) -> None:
    """One account through the template in every frame, with the hosts the frame meets: each cell's scrubbed text matches its expected form whole and a second pass changes nothing.

    The frame crosses the template whole, since every token rule reads the frame's characters
    beside the template's: the lookbehinds START, START_HOST and ACCOUNT_AT_HOST's, and the
    lookaheads END, ACCOUNT_END and ACCOUNT_FOLLOW. The host crosses the frame by its shape alone,
    as hosts_met says; the account crosses the template alone, in the next test.
    """

    checked_cells(
        (
            f"{frame}-{host or 'no-host'}",
            partial(placed_whole, template, frame, PROPERTY_ACCOUNTS[0], host, shape),
        )
        for frame in sorted(PROPERTY_FRAMES)
        for host, shape in hosts_met(template, frame)
    )


@pytest.mark.parametrize("template", sorted(PROPERTY_TEMPLATES))
def test_a_template_reads_every_account_by_the_rule_its_token_takes(
    template: str,
) -> None:
    """Every account through the template alone, at the first host: each cell's scrubbed text matches its expected form whole and a second pass changes nothing.

    The account crosses the template and nothing else: the rule the template's token takes reads
    the account's characters, LOCAL_CHARACTER under ACCOUNT_AT_HOST, ACCOUNT_WORD and the two-word
    form under the home rules, the plus tag and the case under person_key, while the template's
    own text, never the frame's, follows the account, and is_code reads an account beside a host
    in its version clause alone, pinned on the version rows of the hand-written table.
    """

    host, shape = hosts_met(template, "alone")[0]

    checked_cells(
        (account, partial(placed_whole, template, "alone", account, host, shape))
        for account in PROPERTY_ACCOUNTS
    )


def test_a_repository_and_its_key_come_together() -> None:
    """A summary with a repository and no key, or a key and no repository, is refused: the two are read together by the deduplication and the same-repo counts."""

    record = summaries_in(DATA / "example-issues" / "summaries.jsonl")[0].model_dump(
        mode="json"
    )
    assert record["repository"] is not None and record["repo_sha256"] is not None

    with pytest.raises(RefusalError) as refused:
        RunSummary.model_validate({**record, "repo_sha256": None})
    assert "repository" in refused.value.error.errors()[0]["msg"]
    with pytest.raises(RefusalError) as refused:
        RunSummary.model_validate({**record, "repository": None})
    assert "repository" in refused.value.error.errors()[0]["msg"]


def test_a_summary_shares_the_run_and_source_constraints() -> None:
    """A saved summary is refused where Run and the tier's Source would refuse it: a session model on a chat run, the chat pillar under an agentic family, an agentic pillar under the chat family."""

    agentic = summaries_in(DATA / "example-issues" / "summaries.jsonl")[0].model_dump(
        mode="json"
    )
    chat = summaries_in(DATA / "example-chats" / "summaries.jsonl")[0].model_dump(
        mode="json"
    )
    assert agentic["pillar"] == "coding" and chat["pillar"] == "chat"
    assert chat["session_model"] is None

    with pytest.raises(RefusalError) as refused:
        RunSummary.model_validate({**chat, "session_model": "demo-model"})
    assert "session model" in refused.value.error.errors()[0]["msg"]
    with pytest.raises(RefusalError) as refused:
        RunSummary.model_validate({**chat, "family": "swe"})
    assert "family" in refused.value.error.errors()[0]["msg"]
    with pytest.raises(RefusalError) as refused:
        RunSummary.model_validate({**agentic, "family": "chat"})
    assert "family" in refused.value.error.errors()[0]["msg"]


def test_the_private_list_runs_first_then_the_scaffold_then_the_classes() -> None:
    """A listed address must take its own replacement, not a generated one, the scaffold's address its placeholder, and a name in the list must go wherever it stands: the order drifts silently otherwise."""

    ledger = Ledger()

    result = scrubbed(
        "scaffold@scaffold.test wrote to pat@orchard.test and kim@orchard.test about Pat Orchard",
        ledger,
        SCAFFOLD,
        (("pat@orchard.test", "<pat>"), ("Pat Orchard", "<name>")),
    )

    assert (
        result
        == "<scaffold-email> wrote to <pat> and rbarrera49@kelpcombe.internal about <name>"
    )
    assert (ledger.listed_count, ledger.scaffold_count, ledger.email_count) == (2, 1, 1)


def test_the_private_list_wins_over_the_scaffold_on_the_same_text() -> None:
    """A scaffold string the list also names takes the list's replacement: the named one wins, the scaffold's pass then finds nothing."""

    ledger = Ledger()

    result = scrubbed(
        "scaffold@scaffold.test",
        ledger,
        SCAFFOLD,
        (("scaffold@scaffold.test", "<listed>"),),
    )

    assert result == "<listed>"
    assert (ledger.listed_count, ledger.scaffold_count) == (1, 0)


def test_a_url_credential_goes_whole_and_case_is_one_rule() -> None:
    """A user name and password before a host must go together, and an address and its capitalised twin must be one person, as a home account in capitals is still the generic one."""

    ledger = Ledger()

    result = scrubbed(
        "curl https://alice:s3cret@internal.corp/api as Alice@Orchard.test or alice@orchard.test from /home/RUNNER/x",
        ledger,
        (),
        (),
    )

    assert result == (
        "curl https://rbarrera49@node-01.kelpcombe.internal/api as rbarrera49@kelpcombe.internal or rbarrera49@kelpcombe.internal from /home/RUNNER/x"
    )
    assert (ledger.credential_count, ledger.email_count, ledger.home_path_count) == (
        1,
        2,
        0,
    )


@pytest.mark.parametrize(
    ("text", "pairs"),
    [
        ("# names\n\nPat Orchard\t<name>\n", (("Pat Orchard", "<name>"),)),
        ("a\tb\nc\t\n", (("a", "b"), ("c", ""))),
    ],
    ids=["remark-and-blank", "empty-replacement"],
)
def test_the_replacement_list_reads_as_tab_separated_pairs(
    text: str, pairs: tuple[tuple[str, str], ...], tmp_path: Path
) -> None:
    """A remark line and a blank line are skipped, and an empty replacement is a deletion: the list's format drifts silently otherwise."""

    path = tmp_path / "names.tsv"
    path.write_text(text, encoding="utf-8")

    assert read_replacements(path) == pairs


@pytest.mark.parametrize(
    "text", ["Pat Orchard\n", "\t<name>\n"], ids=["no-tab", "no-text"]
)
def test_the_replacement_list_refuses_a_line_without_text_and_tab(
    text: str, tmp_path: Path
) -> None:
    """A line with no tab, or nothing before it, names its line in the refusal instead of passing as a pair."""

    path = tmp_path / "names.tsv"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=r"names\.tsv:1"):
        read_replacements(path)

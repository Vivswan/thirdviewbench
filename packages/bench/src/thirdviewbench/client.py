"""The provider client: the one module under src that calls a provider client's constructor, which the survey's census names.

An openai client for an endpoint group, from its three flags, with every implicit source the SDK
has closed: the key and the base URL are the flags', the headers the named variable's alone, the
SDK's own environment variables and its logger kept off the wire and off every line. The chat
calls of the audit and the runner post through it; a test's client answers through its own
transport.
"""

import logging
import threading
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass

import httpx2
from openai import NOT_GIVEN, AsyncOpenAI, DefaultAsyncHttpxClient, NotGiven, Timeout

from thirdviewbench.arguments import (
    CREDENTIAL_HEADERS,
    NO_VARIABLE_NAME,
    VARIABLE_NAME,
    base_fault,
    reserved_header,
)
from thirdviewbench.readers.json_text import json_value
from thirdviewbench.workers import Endpoint

# The logger the SDK writes a response's headers to under OPENAI_LOG.
SDK_LOGGER = "openai"

# The flags an endpoint group's three values came in by, as a refusal names them.
BASE_URL_FLAG = "--base-url"
API_KEY_ENV_FLAG = "--api-key-env"
HEADERS_ENV_FLAG = "--headers-env"

# The halt of the window a call runs under, set in the call's context by the window before its handler runs: the client sends nothing while it is set.
WINDOW_HALT: ContextVar[threading.Event | None] = ContextVar(
    "WINDOW_HALT", default=None
)


class HaltedError(Exception):
    """A request the client did not send: the window its call runs under halted on a refusal before the request left; it comes through the SDK as it is, which wraps the HTTP library's own errors alone."""


async def unless_halted(_request: httpx2.Request) -> None:
    """The client's request hook, run before each send: the send refused once the window's halt in the call's context is set, so nothing leaves after a refusal, whatever the SDK did before the send.

    Raises:
        HaltedError: the window halted; the request has not left.
    """

    halt = WINDOW_HALT.get()
    if halt is not None and halt.is_set():
        raise HaltedError


def variable(flag: str, name: str, env: Mapping[str, str]) -> str:
    """The value of the variable `name` in `env`.

    Raises:
        ValueError: the name is no variable name, said by the flag alone with the text unprinted, since a value pasted where a name belongs must not land on a line; or the variable is unset or empty, said by the flag and the name.
    """

    if VARIABLE_NAME.fullmatch(name) is None:
        raise ValueError(f"{flag} {NO_VARIABLE_NAME}")

    value = env.get(name, "")
    if value == "":
        raise ValueError(f"{flag} names {name}, which is not set")

    return value


def headers_of_variable(flag: str, text: str) -> dict[str, str]:
    """The extra request headers the variable `flag` names holds: a JSON object of strings under no name the client sets itself.

    Raises:
        ValueError: the text is no JSON object of strings, said by the flag; or a header is one the client sets itself, said by the flag and the header's name.
    """

    try:
        parsed = json_value(text)
    except ValueError:
        parsed = None

    strings = isinstance(parsed, dict) and all(
        isinstance(value, str) for value in parsed.values()
    )
    if not strings:
        raise ValueError(
            f"{flag} names a variable that holds no JSON object of strings"
        )

    reserved = reserved_header(parsed)
    if reserved is not None:
        raise ValueError(
            f"{flag} names a variable holding the header {reserved}, which the client sets itself"
        )

    return parsed


def credentials_of(
    endpoints: Iterable[Endpoint], env: Mapping[str, str]
) -> frozenset[str]:
    """Every configured credential the clients of `endpoints` send, by value and by the variable's name, so a text the route wrote can be held against them; never logged and never in a record.

    Each group's key value and the names of its two variables, which a gateway's message can
    spell as readily as a value, are credentials whatever their shape. A header VALUE is a
    credential by its header's NAME alone: the whole value, as given, of each header in
    CREDENTIAL_HEADERS, where a provider's own name for its key is listed beside the reserved
    names; every other header's value is configuration and is never withheld, so a product
    header's constant stays text wherever a session carries it. The rule is fail-open on a name
    outside the set by design, the cost of reading no value by its shape, and the headers
    variable's form, a JSON object sent as it is, carries no mark of the operator's for one. An
    empty value under a listed header adds nothing, since an empty needle meets every text. All
    are read through the readers client_of() reads them with.

    Raises:
        ValueError: as client_of() raises for a variable that is unset or empty or a headers variable outside its shape, naming the flag and the variable, never a value.
    """

    values: set[str] = set()
    for endpoint in endpoints:
        values.add(endpoint.api_key_env)
        values.add(variable(API_KEY_ENV_FLAG, endpoint.api_key_env, env))
        if endpoint.headers_env is not None:
            values.add(endpoint.headers_env)
            text = variable(HEADERS_ENV_FLAG, endpoint.headers_env, env)
            headers = headers_of_variable(HEADERS_ENV_FLAG, text)
            values.update(
                value
                for name, value in headers.items()
                if name.lower() in CREDENTIAL_HEADERS and value != ""
            )

    return frozenset(values)


@dataclass(frozen=True)
class Opened:
    """A client about to post and the credentials its group sends, read together at the one moment a post needs them.

    Attributes:
        client: the SDK client for the group, as client_of() builds it.
        credentials: the group's key value, its two variables' names and its credential headers' values, as credentials_of() reads them, what no text kept of the route's may carry.
    """

    client: AsyncOpenAI
    credentials: frozenset[str]


def opened(
    endpoint: Endpoint,
    env: Mapping[str, str],
    http_client: httpx2.AsyncClient | None = None,
) -> Opened:
    """The client for `endpoint` and the credentials it sends, read from the flags and `env` here, where a post is about to happen, and nowhere earlier: a mode that posts nothing reads no variable.

    Raises:
        ValueError: as client_of() raises, naming the flag and the variable, never a value.
    """

    return Opened(
        client_of(endpoint, env, http_client), credentials_of([endpoint], env)
    )


def client_of(
    endpoint: Endpoint,
    env: Mapping[str, str],
    http_client: httpx2.AsyncClient | None = None,
    timeout: float | Timeout | NotGiven | None = NOT_GIVEN,
) -> AsyncOpenAI:
    """The client for `endpoint`, every implicit source the SDK has closed, the process environment unedited.

    The key and the base URL are the flags'; the organization, the project, the admin key and
    the webhook secret, which the SDK fills from its OPENAI_* variables, are none; the headers
    the SDK merges from OPENAI_CUSTOM_HEADERS, an Authorization over the bearer among them, are
    taken off the client it built, since its constructor reads the process environment itself
    and has no switch, and a run edits no variable of the process, which the audit's threads
    and a later run naming that variable through a flag share; and the SDK's logger, which
    writes a route's headers under OPENAI_LOG, is silenced in code.

    The SDK's own retries are off, so a caller's loop is the one policy; its timeout is the SDK's
    default unless `timeout` is given, None for none, as a caller with a deadline of its own asks.
    A test's `http_client` answers through its own transport without a network. The HTTP client,
    the SDK's default or the one given, gets unless_halted() among its request hooks, after any
    it has: a call whose window has halted sends nothing from that moment on.

    Raises:
        ValueError: the base URL has a fault, a variable's name is none, a variable is unset or empty, or the headers variable holds no JSON object of strings or a header the client sets itself.
            The fault names the flag and, for a variable or a header, its name, never a value.
    """

    fault = base_fault(endpoint.base_url)
    if fault is not None:
        raise ValueError(f"{BASE_URL_FLAG} {fault}")

    api_key = variable(API_KEY_ENV_FLAG, endpoint.api_key_env, env)
    headers: dict[str, str] = {}
    if endpoint.headers_env is not None:
        headers = headers_of_variable(
            HEADERS_ENV_FLAG, variable(HEADERS_ENV_FLAG, endpoint.headers_env, env)
        )

    if http_client is None:
        http_client = DefaultAsyncHttpxClient()

    http_client.event_hooks = {
        **http_client.event_hooks,
        "request": [*http_client.event_hooks["request"], unless_halted],
    }
    # Under OPENAI_LOG the SDK's logger writes each response's headers, a route's request id among them.
    logging.getLogger(SDK_LOGGER).setLevel(logging.CRITICAL + 1)
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=endpoint.base_url,
        default_headers=headers,
        timeout=timeout,
        max_retries=0,
        http_client=http_client,
    )
    # The constructor fills these from OPENAI_ORG_ID, OPENAI_PROJECT_ID, OPENAI_ADMIN_KEY and OPENAI_WEBHOOK_SECRET when given None.
    client.organization = None
    client.project = None
    client.admin_api_key = None
    client.webhook_secret = None
    # The constructor merges OPENAI_CUSTOM_HEADERS under the flags' headers and keeps an Authorization among them to let it stand over the bearer; both are undone here, so the flags are the whole boundary, as the bun client had it.
    client._custom_headers = dict(headers)
    client._ambient_authorizations = frozenset()

    return client

"""The endpoint groups as the Python tests name them: the group example on a loopback port nothing listens on, a second group, other, on another loopback base under a variable of its own, and the flags as a command line takes them.

The stand-ins take the flags and read nothing through them, and conftest sets both variables for
every test.
"""

from thirdviewbench.workers import Endpoint, GroupedModel

GROUP = "example"
KEY_VARIABLE = "EXAMPLE_API_KEY"
TOKEN = "example-token"
BASE_URL = "http://127.0.0.1:9/v1"

ENDPOINT = Endpoint(base_url=BASE_URL, api_key_env=KEY_VARIABLE)
ENDPOINTS = {GROUP: ENDPOINT}
ENDPOINT_ARGV = [
    "--endpoint",
    GROUP,
    "--base-url",
    BASE_URL,
    "--api-key-env",
    KEY_VARIABLE,
]

# A value that must appear nowhere on stderr or stdout: a key typed where a flag's value goes, or planted where an endpoint's text would echo it.
PLANTED = "planted-raw-key"

# How the parser refuses a base URL the WHATWG parser would write otherwise than given: the worker posts under the text as given, so a rewritten one is another URL.
REWRITTEN = (
    "is rewritten by the URL parser: whitespace or a control character, an empty userinfo, "
    "an extra slash, a default port, an upper-case scheme or host, a non-ASCII host or a dot "
    "segment"
)

# Base URLs the parser refuses, each with its fault, the WHATWG parser's reading.
BASE_FAULTS = [
    (f"http://user:{PLANTED}@127.0.0.1:9/v1", "carries credentials"),
    ("http://@127.0.0.1:9/v1", REWRITTEN),
    (f"http://127.0.0.1:9/v1?api_key={PLANTED}", "carries a query"),
    (f"http://127.0.0.1:9/v1#{PLANTED}", "carries a fragment"),
    (f"ftp://{PLANTED}.example/v1", "is not an http or https URL"),
    (PLANTED, "is not a URL"),
    ("http://", "is not a URL"),
    ("http:///127.0.0.1:9/v1", REWRITTEN),
    ("http://127.0.0.1:99999/v1", "is not a URL"),
    ("http://localhost:abc/v1", "is not a URL"),
    ("http://127.0.0.1:9/v\t1", REWRITTEN),
    ("http://127.0.0.1:9/v1 ", REWRITTEN),
    ("http://[::1/v1", "is not a URL"),
]

# Base URLs both sides take as given.
BASES_TAKEN = [
    "http://127.0.0.1:9/v1",
    "http://127.0.0.1:9/api/v1/",
    "https://example.com",
    "http://[::1]:9/v1",
    "http://localhost:8000/v1",
]

# The second group of the two-group runs: another loopback base, its own key variable and token.
OTHER = "other"
OTHER_KEY_VARIABLE = "OTHER_API_KEY"
OTHER_TOKEN = "other-token"
OTHER_BASE_URL = "http://127.0.0.1:9/other/v1"
OTHER_ENDPOINT = Endpoint(base_url=OTHER_BASE_URL, api_key_env=OTHER_KEY_VARIABLE)

# Both groups, as a two-group run names them.
BOTH = {**ENDPOINTS, OTHER: OTHER_ENDPOINT}
OTHER_ARGV = [
    "--endpoint",
    OTHER,
    "--base-url",
    OTHER_BASE_URL,
    "--api-key-env",
    OTHER_KEY_VARIABLE,
]

# The audit's model on the one group, its flags and the log format, as every audit run line in the tests gives them.
MODEL = GroupedModel(GROUP, "stand-in-model")
AUDIT_ARGV = ["--model", str(MODEL), *ENDPOINT_ARGV, "--log-format", "claude-code"]


def grouped(model_id: str, group: str = GROUP) -> GroupedModel:
    """A model id on a group, the tests' one group by default."""

    return GroupedModel(group, model_id)

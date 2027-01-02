"""The records of the render script: a reply's Markdown in, the two PNG files it was rendered to out."""

from pydantic import ConfigDict, Field

from thirdviewbench.contracts.refusal import Contract, Text


class RenderRequest(Contract):
    """One reply to render."""

    model_config = ConfigDict(extra="forbid")

    text: Text = Field(description="The reply's Markdown, as the model wrote it.")


class Render(Contract):
    """One rendered reply: the two PNG files as paths, with the settings they were rendered under."""

    model_config = ConfigDict(extra="forbid")

    text_hash: Text = Field(
        description="sha256 hex of the UTF-8 text; the PNG files' cache key."
    )
    full_page: Text = Field(description="Path of the full-page PNG.")
    first_screen: Text = Field(
        description="Path of the first-screen PNG, the top width by first_screen_height px."
    )
    width: int = Field(
        description="The viewport width in CSS px, the width of both PNG files."
    )
    first_screen_height: int = Field(
        description="The viewport height in CSS px, the height of the first-screen PNG."
    )
    page_height: int = Field(
        description="The full page's height in CSS px, never below first_screen_height."
    )
    theme: Text = Field(description="The colour scheme the page was rendered in.")
    renderer: Text = Field(description="The Markdown renderer's name.")
    renderer_version: Text = Field(description="The renderer's version, as pinned.")
    browser: Text = Field(
        description="Playwright's browser name and version, space-separated."
    )
    settings_hash: Text = Field(
        description=(
            "sha256 hex over what shapes the pixels: the renderer and plugin pins, the render page's own "
            "source files, width, first_screen_height, theme, browser and its launch flags; the cache key "
            "beside text_hash."
        )
    )

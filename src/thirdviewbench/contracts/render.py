"""The records of the render script: a reply's Markdown in, the two PNG files it was rendered to out."""

from pydantic import BaseModel, ConfigDict, Field


class RenderRequest(BaseModel):
    """One reply to render."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(description="The reply's Markdown, as the model wrote it.")


class Render(BaseModel):
    """One rendered reply: the two PNG files as paths, with the settings they were rendered under."""

    model_config = ConfigDict(extra="forbid")

    text_hash: str = Field(
        description="sha256 hex of the UTF-8 text; the PNG files' cache key."
    )
    full_page: str = Field(description="Path of the full-page PNG.")
    first_screen: str = Field(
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
    theme: str = Field(description="The colour scheme the page was rendered in.")
    renderer: str = Field(description="The Markdown renderer's name.")
    renderer_version: str = Field(description="The renderer's version, as pinned.")
    browser: str = Field(
        description="Playwright's browser name and version, space-separated."
    )
    settings_hash: str = Field(
        description=(
            "sha256 hex over what shapes the pixels: the renderer and plugin pins, the render page's own "
            "source files, width, first_screen_height, theme, browser and its launch flags; the cache key "
            "beside text_hash."
        )
    )

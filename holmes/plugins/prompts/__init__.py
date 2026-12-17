import os
import os.path
from datetime import datetime, timezone
from typing import Optional

from jinja2 import (
    ChoiceLoader,
    DictLoader,
    Environment,
    FileSystemLoader,
    select_autoescape,
)

THIS_DIR = os.path.abspath(os.path.dirname(__file__))


def load_prompt(prompt: str) -> str:
    """
    prompt is either in the format 'builtin://' or 'file://' or a regular string
    builtins are loaded as a file from this directory
    files are loaded from the file system normally
    regular strings are returned as is (as literal strings)
    """
    if prompt.startswith("builtin://"):
        path = os.path.join(THIS_DIR, prompt[len("builtin://") :])
    elif prompt.startswith("file://"):
        path = prompt[len("file://") :]
    else:
        return prompt

    return open(path, encoding="utf-8").read()


def load_and_render_prompt(prompt: str, context: Optional[dict] = None) -> str:
    """
    prompt is in the format 'builtin://' or 'file://' or a regular string
    see load_prompt() for details

    context is a dictionary of variables to be passed to the jinja2 template
    """
    prompt_as_str = load_prompt(prompt)

    template_name = (
        os.path.basename(prompt)
        if prompt.startswith(("builtin://", "file://"))
        else "_inline_prompt.jinja2"
    )

    # Prompts are plain-text/Markdown for LLMs; select_autoescape() disables
    # HTML escaping for .jinja2/inline templates while keeping it enabled for HTML/XML.
    env = Environment(
        loader=ChoiceLoader(
            [DictLoader({template_name: prompt_as_str}), FileSystemLoader(THIS_DIR)]
        ),
        autoescape=select_autoescape(),
    )

    template = env.get_template(template_name)

    if context is None:
        context = {}

    now = datetime.now(timezone.utc)
    context.update(
        {
            "now": f"{now}",
            "now_timestamp_seconds": int(now.timestamp()),
            "current_year": now.year,
        }
    )

    return template.render(**context)

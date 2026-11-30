"""A sphinx-gallery image scraper that saves figures as SVG with embedded fonts."""

from pathlib import Path
from typing import Any


def svg_scraper(block: Any, block_vars: dict[str, Any], gallery_conf: Any) -> str:
    """Save each open figure with ``prolearn.plotting.save_svg``, then close it.

    Parameters
    ----------
    block : Any
        The code block that ran. Unused.
    block_vars : dict
        Sphinx-gallery's variables for the block, with ``image_path_iterator``.
    gallery_conf : Any
        Sphinx-gallery's configuration, with ``src_dir``.

    Returns
    -------
    str
        The reST that shows the saved images.
    """
    import matplotlib.pyplot as plt
    from sphinx_gallery.scrapers import figure_rst

    from prolearn.plotting import save_svg

    paths = [
        save_svg(plt.figure(number), Path(path).with_suffix(".svg"))
        for number, path in zip(
            plt.get_fignums(), block_vars["image_path_iterator"], strict=False
        )
    ]
    plt.close("all")
    return figure_rst(paths, gallery_conf["src_dir"])

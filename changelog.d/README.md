# Changelog entries

Each pull request adds its user-facing changes here, one file per kind of
change, and does not edit `CHANGELOG.md`. Name the file after the branch, with
each `/` turned to `-`, and the kind: `<branch>.added.md`, `<branch>.changed.md`, `<branch>.removed.md`
or `<branch>.fixed.md`. Each file holds one entry as plain prose, with no
leading dash, ending with the issue it refers to, such as `(#196)`. Put a
second entry of the same kind in `<branch>-2.added.md`.

`uv run towncrier build --draft --version X` shows the next release's notes.
At a release, `uv run towncrier build --version X` adds them to
`CHANGELOG.md` and deletes these files.

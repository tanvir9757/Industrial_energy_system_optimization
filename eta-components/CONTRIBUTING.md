# Contributing to eta-components

Thank you for contributing to eta-components.

## Prerequisites

- Python `>=3.11,<3.14`
- [Poetry](https://python-poetry.org/) 2.x
- [pre-commit](https://pre-commit.com/) (installed via Poetry dev dependencies)

## Setup

```bash
poetry install
poetry run pre-commit install
```

## Tests

```bash
poetry run pytest
poetry run pre-commit run --all-files
```

## Merge requests

Open merge requests against the default branch. Use the templates in
[`.gitlab/merge_request_templates/`](.gitlab/merge_request_templates/) when available.

## Authorship

- [AUTHORS.rst](AUTHORS.rst) lists institutional and named contributors for the repository.
- [CITATION.cff](CITATION.cff) defines the academic citation metadata (including ORCID where available).

## Security

Report sensitive security issues privately; see [SECURITY.md](SECURITY.md).

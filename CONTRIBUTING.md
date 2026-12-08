# Contributing

For bug reports, include the command, package versions, and a small synthetic example that reproduces the behavior. For training issues, include the method, seed and relevant configuration overrides. Share aggregate metrics and remove credentials and private records from logs.

For code changes, describe the expected behavior and how you tested it. From the repository root, install the CPU check dependencies and run the tests.

```bash
python -m pip install -e '.[check]'
python -m pytest -q
```

Preserve upstream notices when adapting third-party material and document its source and license in [third-party notices](THIRD_PARTY_NOTICES.md).

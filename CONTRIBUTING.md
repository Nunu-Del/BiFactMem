# Contributing

Report software issues with the Python/library versions, the command, and a small source-only reproduction when possible. Do not upload private model weights, account credentials, manuscript drafts, or entire raw experiment archives.

Run the public CPU tests and source-integrity verification before submitting a change:

```bash
python -m bifactmem verify
python -m unittest discover -s tests -v
python scripts/check_site.py
```

The registered selector is frozen. A change to a scientific selection rule must be explicitly versioned and evaluated as a new method/configuration; it should not silently replace the reported implementation. Documentation, integration, and website improvements can be developed without editing the registered files.

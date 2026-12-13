# Cleanup scope

Removed at the owner's request:

- Retired `AI-engine/` environment and old generated website screenshots/logs.
- All loose old source snapshots and the consolidated rollback ZIP.
- Historical benchmark/production reports and obsolete migration, baseline,
  changelog, progress, audit, and UI-comparison documents.
- Unused portable Ollama runtime, Phi-3 model files, and the downloaded installer.
- Old generated test/cleanup output and project caches.

The second removal pass deleted **81 files totaling 3,718,094,491 bytes
(3.46 GiB)** before removing smaller redundant generated reports. This is logical
file size, not a measured Windows free-space change.

Kept because they are needed or private:

- Current app, tests, setup/verification source, active Python environment,
  required illustrations/fonts and their licenses.
- Active local Piper voice and MediaPipe assets. These are not Ollama models.
- Credentials, OAuth/keyring material, private databases, messages, journals,
  settings, original damaged data and recovery backups.
- Git history/refs and editor configuration. No Git reset, staging or commit.

The additional cleanup changed no runtime application code or consent settings.
Downloaded Ollama assets are gone; optional provider compatibility source is not
an installed runtime and remains available in the codebase.

No old source ZIP or historical report was secretly moved elsewhere. Deleted
uncommitted source snapshots are no longer available for rollback. Personal-data
recovery backups were deliberately not treated as website waste.

Normal use can create new ignored caches and runtime logs. Fresh verification
output is written to `artifacts/` rather than mixed into documentation.

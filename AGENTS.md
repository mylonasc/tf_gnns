<!-- BEGIN torch-perfopt investigation -->
# Torch performance investigation (temporary)

- Commit investigation work to `torch-perfopt`, not `main`. If a separate task
  branch is needed, branch from `torch-perfopt` and land its commits back there.
- Keep the root `EPIC_TORCH_PERFOPT_12-26.md` current throughout the investigation.
  Record baseline commands, results, open questions, and next steps; post
  reproducible findings to the relevant sub-issue of
  [the parent issue](https://github.com/mylonasc/tf_gnns/issues/13).
- When the investigation is complete and ready to merge into `main`, archive the
  conclusions in the parent issue, delete `EPIC_TORCH_PERFOPT_12-26.md`, and remove
  this entire delimited block in a cleanup commit on `torch-perfopt`. If this
  leaves `AGENTS.md` empty, delete it too; preserve any unrelated instructions.
<!-- END torch-perfopt investigation -->

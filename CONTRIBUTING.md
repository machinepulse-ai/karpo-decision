# Contributing to karpo-decision

Bug reports, documentation fixes, and code changes are welcome.

## Reporting a bug

[Open a bug report](https://github.com/machinepulse-ai/karpo-decision/issues/new?template=1-bug.yml) with a minimal example,
the expected result, and what happened. For inference issues, include the checkpoint, device, backend,
and versions of Python, PyTorch or MLX, and Transformers. Use synthetic inputs and remove credentials
and private data from logs.

## Submitting a change

1. Create a branch from `main` in your fork. Keep the pull request focused on one change.
2. Add a regression test for a bug fix or an example for a new feature. Update the documentation
   if users need to change how they install or run the library.
3. Run the [relevant tests and lint checks](README.md#tests). For documentation changes, check the
   rendered text and links.
4. Open a pull request against `main`. Explain the change, link any related issue, and describe what
   you tested. Mention any devices or checkpoints you could not test.

For changes to inference, compare the same inputs and checkpoint before and after the change.
Include any differences in the decisions. For performance claims, report the device, precision,
batch size, input lengths, and how you measured latency or throughput.

## Authorship and licensing

Please submit only work you have the right to contribute. Unless you explicitly state otherwise
or a separate agreement applies, you submit your contributions under the
[Apache License 2.0](LICENSE). You retain copyright in your original work.

Preserve the original commit authors when possible. When combining work from multiple authors,
include a `Co-authored-by` trailer for each additional author using an email address they agree
to publish.

If you copy or adapt third-party code, link to the source in your pull request, identify its
license, and describe your changes. Preserve applicable notices and update [ATTRIBUTION](ATTRIBUTION)
when adding a third-party credit.

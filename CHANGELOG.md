# Changelog

Every change that affects what `tieback` joins, corrects, reports or ties is listed here, newest first. Versions follow [semantic versioning](https://semver.org): before 1.0, a minor version may change the API, and the entry says how.

## 0.2.1 (unreleased)

### Fixed

- **Claim counts now add up when a claim's rows go to different places.** A claim with one row
  attached and another with no matching key was counted in both, so the counts in the tie-out
  added up to more than the file (the amounts always tied, row by row). Each claim is now counted
  once, where it first attached, and the report says how many claims were split. Found by the
  launch tests: blanking 5% of claim keys broke the tie-out.
- **A file that cannot be joined says why.** An empty file ("has column names but no rows") and a
  file read as a single column ("its separator was probably not recognised") no longer get the
  generic "No column shares values" reason.
- **Two columns with the same name are refused** with a message naming them. They were read
  silently, the second renamed and ignored.

### Changed

- **Reads the text formats systems export:** comma, semicolon (with decimal commas), tab or pipe
  separated, in UTF-8 (with or without a byte-order mark) or Windows-1252 / Latin-1. Semicolon and
  Latin-1 files used to fail to read or to join.
- Supports Python 3.9, the Python that ships with macOS. CI runs on 3.9 to 3.13.
- README figures re-measured by the launch tests (30 random books, the 60,000-policy book,
  freMTPL2, and speed at 377,000 exposure rows).

No change to how keys are matched or corrected.

## 0.2.0 (2026-11-20)

The first release on PyPI.

### Added

- **Any number of files.** `tieback` starts from the file that carries exposure and attaches each other file in the order the data allows.
- **Compound identifiers.** Two-part ids such as `0482113/1` are split into policy and term, and each part is matched.
- **Files at a coarser grain than the exposure** (convictions per policy term, premium per term) attach to the whole group. Counts become a group attribute. Money is split across the group by exposure, so file totals still tie.
- **Mistyped keys.** Case and spacing errors and swapped neighbouring characters are corrected when the row's other keys and dates fit exactly one real key. Single changed characters are reported as likely corrections and applied only with `--repair all`.
- **The chance check.** Real rows are given keys that exist nowhere, and `tieback` counts how often they would still be corrected. That rate, measured on your book, gives the expected number of wrong corrections. If it is too high, no correction is applied.
- A key found in another of your files is treated as a real policy missing from this one, not a typo.
- **Findings**, each with the amounts it affects: repeated rows, overlapping periods, exposure longer than its period, periods that end before they start, negative amounts, paid above incurred, reported before the loss, one category spelt several ways, fields that disagree between files, events with no exposure, and control totals.
- `tieback demo` writes five extracts with every problem above planted. The tests check `tieback` against what was planted, not against its own report.
- CLI options `--repair`, `--control` and `--findings`.

### Changed

- The report reads `TIES` for a control total that ties, instead of `FIXED`.

## 0.1.0 (2026-11-19)

Tagged in this repository and not published to PyPI.

### Added

- Joins insurance extracts on keys matched by their values, not their column names, with date windows that place each event in one term.
- A report showing that exposure, counts and amounts tie back to each file.
- Plans saved as JSON and replayed on the next extract.
- Control-total checks.
- A CLI and a generated three-file sample book.

---
name: format-simulator-code
description: Format and lint the simulator's Kotlin code with ktlint. Use before finishing a code change or when ktlintCheck fails.
---

Run from `simulator/`:

- Format: `./gradlew ktlintFormat`
- Check only: `./gradlew ktlintCheck`

Rules come from `.editorconfig` at the repository root: Kotlin official style, 4-space indent, 140-column lines.

`ktlintFormat` cannot fix every violation (e.g. long lines). Fix what remains by hand, then run `ktlintCheck`
again until it passes. Reports are in `simulator/build/reports/ktlint/`.

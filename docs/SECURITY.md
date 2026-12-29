# Security policy

Gatherelay is a research benchmark. It does not read input it did not produce, apart from the files and agent processes
you point it at. The optional arena client calls the model API you choose with your own key, read from your environment.
No key is stored or sent anywhere else.

## What counts as a vulnerability

| | |
|---|---|
| A dependency carrying a known advisory | yes, checked by `cargo deny` in CI |
| Code execution from a malformed file this workspace reads | yes |
| A workflow that could run untrusted code with secrets in scope | yes |
| A submitted learner misbehaving in CI | yes |
| A wrong number | no: it is a measurement defect. Please open an issue, it is the most valuable report we receive |

## Reporting

Use **Report a vulnerability** on the repository's Security tab, or write to contact@dieidos.io. Do not post the detail
in a public issue.

We aim to acknowledge a report within a week.

## Running contributed code

A pull request that adds a learner is code we run in CI:

- workflows triggered by a fork carry no repository secrets;
- `pull_request_target` is not used;
- the fork judge uses the `fork-submissions` environment, whose approval policy is configured on GitHub.
  The judge builds online and isolates the scored commands from the network. Other CI jobs run separately.
- the long campaigns run on demand only.

If you find a way around any of these, please report it privately.

## Supported versions

Only the latest release. Published measurements stay attributable through their `Gatherelay-vN` version.

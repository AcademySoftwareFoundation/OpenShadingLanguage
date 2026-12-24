# Security Policy

## Supported Versions

This gives guidance about which branches are supported with patches to
security vulnerabilities, and which accept vulnerability reports.

| Version / branch | Support Level             | Explanation                                          |
| ---------------- | ------------------------- | ---------------------------------------------------- |
| main             | :construction: Unreleased | ALL fixes immediately, but this is a branch under development with a frequently unstable ABI and occasionally unstable API. Because main is unreleased, we don't accept confidential security reports or file CVEs for issues that can only be reproduced in main. File a regular GitHub Issue instead. |
| 1.16.x           | :white_check_mark: Full   | All fixes that can be backported without breaking ABI compatibility. New tagged releases monthly. We accept vulnerability reports and will file CVEs upon request for problems in this release branch. |
| 1.15.x           | :warning: Partial         | Only the most critical fixes, only if they can be easily backported, irregular release schedule.  We accept vulnerability reports and will file CVEs upon request for problems in this obsolete branch, but may only fix the problems in fully supported branches. |
| <= 1.14.x        | :x: NONE                  | No longer planning patches of any kind, and no longer accepting vulnerability reports that can only be reproduced in these old versions. |


## Reporting a Vulnerability

If you think you've found a potential vulnerability in this project, please
report it to the maintainers. Include detailed steps to reproduce the issue,
and any other information that could aid an investigation.

The best way to report a vulnerability is to file a GitHub [security
advisory](https://github.com/AcademySoftwareFoundation/OpenShadingLanguage/security/advisories/new).
If that is not possible, it is also fine to email your report to
security@openshadinglanguage.org. Only the project administrators have access
to these reports.

Our policy is to respond to vulnerability reports within 14 days, and to
address critical security vulnerabilities rapidly and post patches quickly,
usually at the next scheduled patch release at the beginning of every month.
For especially severe vulnerabilities, or when a flaw is believed to be
exploited in the wild, we will try to make a special patch release as soon as
possible.


## What do we consider a vulnerability?

A true vulnerability, by our definition, requires the following:
- It allows arbitrary code execution, privilege escalation, exfiltration of
  secrets beyond network boundaries, destruction of data or equipment, or
  similarly serious outcome.
- It can be plausibly exploited by an untrusted party through normal product
  inputs (for example, a maliciously crafted input image).
- It is in a currently supported release branch.

We would like to hear about these through the confidential GitHub
vulnerability reporting mechanism described above.

The following are examples of problems that we DO NOT consider
vulnerabilities:
- A crash or program termination that does not directly present the
  opportunity for further exploits. This includes hardening assertions that
  terminate the program rather than allow undefined behavior.
- Out-of-memory errors, as long as the program terminates in a reasonable
  amount of time. (But if a tiny crafted input can make it loop infinitely or
  spin for minutes, then it might qualify as a DOS vulnerability. Use your
  best judgment.)
- Misuse or incorrect use of the APIs. We consider all programs directly using
  OSL's APIs to be trusted.
- Flaws whose root cause lies in a dependency. These should be reported and
  fixed upstream; the upstream project owns the CVE when one is warranted.

Please do not use the GitHub vulnerability reporting mechanism for these, and
instead file ordinary Issues and PRs. We do not support requesting a CVE for
these kinds of problems.

The OSL project adopts the same security stance as many other language
compilers: we believe that shaders that will be JITed and executed are by
definition *trusted inputs*, and should not be accepted from untrusted
sources.  A shader that causes damage when it faithfully executes is not a
vulnerability per se.  In rare circumstances, we might consider it a
vulnerability if a maliciously crafted shader can cause the renderer or OSL
library to do something damaging that is different from what the shader text
implies.

Users operating in an environment in which it might encounter untrusted inputs
that could be malicious, and are be running in a situation where real damage
could occur are expected to:
- Enable all the build-time options for safety checks, hardening, etc. A
  problem that only occurs when these are disabled is not considered a
  vulnerability.
- Ensure that all the dependencies OSL builds against are on their latest
  patched versions, and not rely on the OS distribution default, or even
  OSL's own "dependency auto-build" scripts. A problem that depends on
  having anything but the lastest dependencies is not an OSL vulnerbility.

**Versions vs. vulnerabilities**

- Problems that can be reproduced in any tagged release of a branch marked as
  "supported" in the table above will accept confidential security reports,
  publish advisories, and request/issue CVE's.
- Problems that can only be reproduced in unreleased main should just be filed
  as an ordinary GitHub Issue, not a vulnerability report.
- Problems that can only be reproduced in obsolete branches that are no longer
  marked as "supported," and which never existed in any released version of a
  currently supported branch, should not be reported as security
  vulnerabilities. We will close them without investigation. This is a
  limitation of maintainer resources.


## Other security features

### Signed tags

Starting with OSL 1.14.3.0, we cryptographically sign release tags.
To verify a tag, you can use the `git tag -v` command, which will check
the signature against the public key that is included in the repository.
For example,

```bash
git tag -v v1.14.3.0
```


## Outstanding Security Issues

None known


## History of CVE Fixes

Most recent fixes listed first, more or less:

- CVE pending: Out-of-bounds write while loading excess .oso default values [advisory](https://github.com/AcademySoftwareFoundation/OpenShadingLanguage/security/advisories/GHSA-xv29-77cj-m37v) / [Fix: PR #2220](https://github.com/AcademySoftwareFoundation/OpenShadingLanguage/pull/2220) (fixed in 1.16.1.0, 1.15.9.0)

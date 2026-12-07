# Worked examples

Three questions with their full trace: question, role, passages retrieved, version used, answer and
citations. To capture a trace: ask the question in the app, then open **Audit log** (as auditor or
admin) and copy the row (retrieved IDs with scores, cited IDs, answer, reference date, raw model output).

## 1. Directly answerable

* **Question** (employee): *Within how many days must a customer grievance be resolved?*
* **Reference date**: TODO (today)
* **Retrieved** (top 3 with re-ranker scores): TODO
* **Version used**: Policy for Protection of Policyholders' Interests, version 1.13 (status approved; flagged because
  the registry lists the effective date as unknown)
* **Answer**: TODO
* **Citations**: TODO `[1] Policy for Protection of Policyholders' Interests · <section> · page <n>: "<quote>"`
* **Checks passed**: quote found word for word; every number appears in the cited passage; source visible to employee.

## 2. Cross-document comparison

* **Where**: Compare view → *Compare on a topic*
* **Document A**: Secure Mind – Policy Wording · **Document B**: Group Secure Mind – Policy Wording
* **Topic**: *free look period*
* **Expected**: Secure Mind gives 15 days (page 11); Group Secure Mind gives 30 days for new health
  policies of a year or more (page 14).
* **Retrieved in A / B**: TODO
* **Summary**: TODO
* **Differences, each cited on both sides**: TODO
* **Checks passed**: each difference cites one passage of A and one of B; both quotes found word for word.

## 3. Unanswerable

* **Question** (employee): *How much work-from-home allowance do employees get per month?*
* **Retrieved**: TODO (best re-ranker score TODO, threshold −2.0)
* **Outcome**: declined. *"The policies available to you do not cover this. Please contact the policy owner or the
  Compliance team."*, plus what is missing.
* **Why**: no passage addresses a work-from-home allowance; the assistant does not guess.
* Same reply as for a restricted topic: compare with *"Who approves a new insurance product under the
  Product Approval Policy?"* asked as employee (declined) and as auditor (answered).

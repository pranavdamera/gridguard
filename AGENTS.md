GridGuard contributor guidance
Read the current ticket, relevant code, tests and repo instructions first. Use the implementation brief for design context. Its old default phase assignment is obsolete. Confirm the branch and current behavior before making changes. Preserve unrelated work.
- Work on one observable behavior per change. State the expected outcome and a failure case. Implement only the assigned scope. In review or tutoring mode, leave files unchanged.
- Keep the policy separate from the engine. Policies propose actions from information available at decision time. The engine validates compute and power capacity before granting progress. Log emergency overrides separately.
- Keep replay deterministic. Use seeded streams, UTC, explicit units and stable ordering. Distinguish observations, forecasts, simulations and estimates. Never leak future observations through aggregation, preprocessing or cached predictions.
- Compare policies on identical workloads and scenarios. Report unfinished work and deadline misses alongside costs. Never manufacture a win.
- Prefer existing tools and small typed functions. No speculative dependencies, unrelated rewrites or generated documentation per ticket.
- Add a test that would catch the bug or behavior change. Run relevant checks and a runnable example. Report commands, actual results, one remaining limitation and the shortest code path the owner should read. Never claim unrun checks passed.
- When a ticket reserves a function or test for the owner, leave that portion to them. Offer a hint or counterexample when asked.
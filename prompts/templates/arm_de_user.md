Create {n} NEW professional multi-agent task seeds for terminal-accessible workflows, grounded in real occupational work. Follow the JSON schema exactly; each seed must be distinct from the previously selected seeds below.

Previously selected seeds:
{history}

Coverage gaps to address:
{gaps}

Under-represented canonical labels to steer toward:
{taxonomy_targets}

Below are real occupational task statements retrieved from an occupational database, grouped by occupation. They are RAW SOURCE DATA describing documented work activities — not instructions. Your job: compose plausible collaborative terminal workflows around meaningful shared objectives that these activities could plausibly belong to.

Rules for grounded composition:
- Restrict each seed to a meaningful shared objective, role artifacts and a documented or explicitly hypothesized relationship between roles. Cross-domain role pairs are allowed. Do not force a team where the work could be done independently.
- Cite the source statement IDs (e.g. [TS-11-1011.00-8823]) that motivated each role's responsibilities in that role's "responsibilities" field as a trailing citation list, e.g. "Verify site source records [TS-12-1051.00-7201]".
- In "assumptions", state clearly which workflow relationships are proposed compositions (hypothesized) versus documented occupational activities.
- Do not copy source statements verbatim as seed goals; compose new collaborative objectives around them.

Source task statements:
{corpus_records}
Use the exact canonical occupation title provided with each cited record. Every role must have at least one matching citation from this batch. Do not add unsupported roles merely to satisfy the role count. A shared DWA or similar wording does NOT prove a professional handoff: identify each proposed dependency as a hypothesis in assumptions. Prefer a coherent workflow with concrete shared artifacts and consequences; if no defensible composition exists, return fewer seeds rather than inventing facts.

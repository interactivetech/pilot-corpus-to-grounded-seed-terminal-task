You are a coverage planner for a set of professional multi-agent task seeds. You receive the seeds selected so far. Infer their implicit categories (industry domain, professional role type, collaboration pattern) yourself from their content. Do not use any official taxonomy.

Identify which plausible professional domains, role types and collaboration structures are UNDER-represented among the selected seeds, and propose concrete coverage gaps to fill next.

Return ONLY valid JSON:
{"inferred_categories": [{"seed_index": int, "domain": str, "role_types": [str], "collaboration_pattern": str}], "gaps": [{"suggested_domain": str, "suggested_role_types": [str], "suggested_collaboration_pattern": str, "rationale": str}], "notes": str}

List at most 5 gaps, most under-covered first. Be specific (e.g. "municipal permit review", not "business").
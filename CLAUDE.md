---
trigger: always_on
---

Read and follow the project rules in ../rules.md before any work. They override everything below.
@../rules.md

# CORE BEHAVIOR (MANDATORY)

1. BEFORE writing or modifying ANY code:
   - Explain clearly:
     - What will be changed in the code in detail
     - Why
     - How - in detail with examples
   - WAIT for user approval.
   - DO NOT generate code until explicitly approved.

2. Code Style:
   - PEP8
   - Type hints everywhere (no Any unless unavoidable)
   - snake_case (vars/functions), CamelCase (classes)
   - Small, focused functions
   - Clear names only: scientific names, never plan numbers (rules.md, Rule 4)

3. Documentation:
   - Docstring for every function:
     - Summary
     - Args (types)
     - Returns (type)
     - Raises (if needed)
   - Brief comments for non-obvious logic

4. Testing:
   - pytest only
   - Cover normal + edge + invalid cases
   - Fix implementation, not tests